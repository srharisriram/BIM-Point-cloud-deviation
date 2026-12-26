"""Phase 2: Point cloud cleaning and BIM IFC-to-mesh conversion."""

import json
from pathlib import Path
from typing import Any

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element
import numpy as np
import open3d as o3d
import trimesh

from src.config import get_project_root, load_config, setup_logger
from src.data_loading import discover_raw_files, load_point_cloud


def clean_point_cloud(
    pcd: o3d.geometry.PointCloud,
    voxel_size_mm: float = 20.0,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
    normal_radius_mm: float = 100.0,
    normal_max_nn: int = 30,
) -> tuple[o3d.geometry.PointCloud, dict[str, int]]:
    """Remove duplicates/outliers, voxel down-sample, and estimate normals.

    Coordinates are assumed to be in metres (m), so mm parameters are divided by 1000.
    """
    raw_count = len(pcd.points)

    # 1. Remove exact duplicate points
    pcd_dedup = pcd.remove_duplicated_points()
    dedup_count = len(pcd_dedup.points)

    # 2. Voxel down-sampling (reduces dense clusters to a uniform grid)
    voxel_m = voxel_size_mm / 1000.0
    pcd_down = pcd_dedup.voxel_down_sample(voxel_size=voxel_m) if voxel_m > 0 else pcd_dedup
    down_count = len(pcd_down.points)

    # 3. Statistical outlier removal (removes stray floating scan noise)
    pcd_clean, _ = pcd_down.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )
    clean_count = len(pcd_clean.points)

    # 4. Estimate/refresh surface normals for ICP alignment & geometric features
    radius_m = normal_radius_mm / 1000.0
    pcd_clean.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_m,
            max_nn=normal_max_nn,
        )
    )
    pcd_clean.orient_normals_consistent_tangent_plane(10)

    stats = {
        "raw_points": raw_count,
        "after_dedup": dedup_count,
        "after_voxel": down_count,
        "after_outlier_removal": clean_count,
        "outliers_removed": down_count - clean_count,
    }
    return pcd_clean, stats


def crop_to_bim_bbox(
    pcd: o3d.geometry.PointCloud,
    bim_mesh: o3d.geometry.TriangleMesh,
    margin_mm: float = 500.0,
) -> o3d.geometry.PointCloud:
    """Crop point cloud to the BIM bounding box plus a safety margin (in mm)."""
    margin_m = margin_mm / 1000.0
    bbox = bim_mesh.get_axis_aligned_bounding_box()
    min_bound = bbox.min_bound - margin_m
    max_bound = bbox.max_bound + margin_m
    crop_box = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_bound, max_bound=max_bound)
    return pcd.crop(crop_box)


def extract_bim_meshes(
    ifc_path: Path,
    meshes_dir: Path,
) -> tuple[o3d.geometry.TriangleMesh, list[dict[str, Any]]]:
    """Convert every 3D BIM element in the IFC file into a triangle mesh with metadata."""
    meshes_dir.mkdir(parents=True, exist_ok=True)
    model = ifcopenshell.open(str(ifc_path))

    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    combined_mesh = o3d.geometry.TriangleMesh()
    elements_meta: list[dict[str, Any]] = []

    skip_types = {"IfcSpace", "IfcOpeningElement", "IfcSite"}
    elem_idx = 0

    for prod in model.by_type("IfcProduct"):
        ifc_type = prod.is_a()
        if ifc_type in skip_types or not getattr(prod, "Representation", None):
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, prod)
        except Exception:
            continue

        verts = np.array(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
        faces = np.array(shape.geometry.faces, dtype=np.int32).reshape(-1, 3)
        if len(verts) == 0 or len(faces) == 0:
            continue

        elem_idx += 1
        global_id = getattr(prod, "GlobalId", f"ELEM_{elem_idx}")
        name = getattr(prod, "Name", None) or f"{ifc_type}_{elem_idx}"
        container = ifcopenshell.util.element.get_container(prod)
        level = getattr(container, "Name", "Unknown") if container else "Unknown"

        tri = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        area_m2 = float(tri.area)
        volume_m3 = float(abs(tri.volume)) if tri.is_volume else 0.0

        mesh_filename = f"{elem_idx:03d}_{ifc_type}_{global_id}.ply"
        mesh_path = meshes_dir / mesh_filename

        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(verts)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(faces)
        o3d_mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(mesh_path), o3d_mesh)

        combined_mesh += o3d_mesh
        elements_meta.append({
            "element_id": elem_idx,
            "global_id": global_id,
            "name": name,
            "type": ifc_type,
            "level": level,
            "area_m2": round(area_m2, 4),
            "volume_m3": round(volume_m3, 4),
            "mesh_file": mesh_filename,
        })

    combined_mesh.compute_vertex_normals()
    return combined_mesh, elements_meta


def run_preprocessing(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run the full Phase 2 preprocessing pipeline and save outputs to data/interim/."""
    cfg = load_config(config_path)
    root = get_project_root()
    logger = setup_logger("preprocessing", "phase2_preprocessing.log")

    raw_dir = root / cfg["paths"]["raw_dir"]
    interim_dir = root / cfg["paths"]["interim_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = interim_dir / "bim_meshes"

    pc_files, ifc_path = discover_raw_files(raw_dir)
    if ifc_path is None:
        raise FileNotFoundError("No .ifc file found in data/raw/.")

    logger.info("Loading %d point cloud files...", len(pc_files))
    raw_pcd, _ = load_point_cloud(pc_files)

    pp_cfg = cfg["preprocessing"]
    clean_pcd, stats = clean_point_cloud(
        raw_pcd,
        voxel_size_mm=pp_cfg["voxel_size_mm"],
        nb_neighbors=pp_cfg["outlier_nb_neighbors"],
        std_ratio=pp_cfg["outlier_std_ratio"],
        normal_radius_mm=pp_cfg["normal_radius_mm"],
        normal_max_nn=pp_cfg["normal_max_nn"],
    )
    logger.info("Point cloud stats: %s", stats)

    clean_pc_path = interim_dir / "pointcloud_clean.ply"
    o3d.io.write_point_cloud(str(clean_pc_path), clean_pcd)
    logger.info("Saved cleaned point cloud to %s", clean_pc_path)

    combined_mesh, elements_meta = extract_bim_meshes(ifc_path, meshes_dir)
    combined_mesh_path = interim_dir / "bim_combined.ply"
    o3d.io.write_triangle_mesh(str(combined_mesh_path), combined_mesh)

    meta_path = interim_dir / "bim_elements.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(elements_meta, f, indent=2)

    logger.info("Extracted %d BIM element meshes to %s", len(elements_meta), meshes_dir)
    return {"pointcloud_stats": stats, "bim_elements_count": len(elements_meta)}


if __name__ == "__main__":
    run_preprocessing()
