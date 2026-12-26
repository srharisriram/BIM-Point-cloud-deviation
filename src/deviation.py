"""Phase 4: Cloud-to-mesh signed deviation calculation and element aggregation."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

from src.config import get_project_root, load_config, setup_logger


def classify_deviation(abs_dev_mm: float, within_mm: float = 10.0, minor_mm: float = 25.0) -> str:
    """Assign tolerance class from absolute deviation in millimetres."""
    if abs_dev_mm <= within_mm:
        return "Within tolerance"
    if abs_dev_mm <= minor_mm:
        return "Minor deviation"
    return "Major deviation"


def compute_signed_cloud_to_mesh_distance(
    points_m: np.ndarray,
    meshes_dir: Path,
    elements_meta: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed distance (mm) and nearest BIM element_id for every scan point.

    Positive distance = outside BIM surface normal; negative = inside.
    """
    scene = o3d.t.geometry.RaycastingScene()
    geom_id_to_elem_id: dict[int, int] = {}

    for elem in elements_meta:
        mesh_path = meshes_dir / elem["mesh_file"]
        legacy_mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if len(legacy_mesh.triangles) == 0:
            continue
        t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(legacy_mesh)
        geom_id = scene.add_triangles(t_mesh)
        geom_id_to_elem_id[int(geom_id)] = int(elem["element_id"])

    query_pts = o3d.core.Tensor(points_m.astype(np.float32), dtype=o3d.core.Dtype.Float32)
    ans = scene.compute_closest_points(query_pts)

    closest_pts = ans["points"].numpy()
    prim_normals = ans["primitive_normals"].numpy()
    geom_ids = ans["geometry_ids"].numpy()

    diff = points_m - closest_pts
    unsigned_dist_m = np.linalg.norm(diff, axis=1)
    dot = np.sum(diff * prim_normals, axis=1)
    sign = np.where(dot >= 0.0, 1.0, -1.0)
    signed_dist_mm = sign * unsigned_dist_m * 1000.0

    nearest_elem_ids = np.array(
        [geom_id_to_elem_id.get(int(gid), -1) for gid in geom_ids],
        dtype=np.int32,
    )
    return signed_dist_mm, nearest_elem_ids


def compute_element_coverage(
    points_m: np.ndarray,
    meshes_dir: Path,
    elements_meta: list[dict[str, Any]],
    radius_m: float = 0.10,
    seed: int = 42,
) -> dict[int, float]:
    """Estimate % of each BIM element's surface covered by scan points within radius_m."""
    o3d.utility.random.seed(seed)
    tree = cKDTree(points_m)
    coverage_map: dict[int, float] = {}

    for elem in elements_meta:
        mesh_path = meshes_dir / elem["mesh_file"]
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if len(mesh.triangles) == 0:
            coverage_map[elem["element_id"]] = 0.0
            continue
        n_samples = max(100, min(2000, int(elem["area_m2"] * 100)))
        sampled = mesh.sample_points_uniformly(number_of_points=n_samples)
        s_pts = np.asarray(sampled.points)
        dists, _ = tree.query(s_pts, k=1)
        cov_pct = float(np.mean(dists <= radius_m) * 100.0)
        coverage_map[elem["element_id"]] = round(cov_pct, 2)

    return coverage_map


def deviation_to_rgb(abs_dev_mm: np.ndarray, within_mm: float = 10.0, minor_mm: float = 25.0) -> np.ndarray:
    """Map absolute deviation (mm) to Green -> Yellow -> Red RGB colours in [0, 1]."""
    rgb = np.zeros((len(abs_dev_mm), 3), dtype=np.float64)
    # Within tolerance: Green (0.1, 0.8, 0.2) -> Yellow-Green
    mask_within = abs_dev_mm <= within_mm
    t1 = np.clip(abs_dev_mm[mask_within] / max(within_mm, 1e-6), 0.0, 1.0)
    rgb[mask_within, 0] = 0.1 + 0.7 * t1
    rgb[mask_within, 1] = 0.85
    rgb[mask_within, 2] = 0.2 * (1.0 - t1)

    # Minor deviation: Yellow (1.0, 0.85, 0.0) -> Orange
    mask_minor = (abs_dev_mm > within_mm) & (abs_dev_mm <= minor_mm)
    t2 = np.clip((abs_dev_mm[mask_minor] - within_mm) / max(minor_mm - within_mm, 1e-6), 0.0, 1.0)
    rgb[mask_minor, 0] = 1.0
    rgb[mask_minor, 1] = 0.85 - 0.45 * t2
    rgb[mask_minor, 2] = 0.0

    # Major deviation: Red (0.95, 0.1, 0.1)
    mask_major = abs_dev_mm > minor_mm
    rgb[mask_major, 0] = 0.95
    rgb[mask_major, 1] = 0.1
    rgb[mask_major, 2] = 0.1
    return rgb


def run_deviation_analysis(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run Phase 4 deviation calculation, export tables, and save 3D heatmap."""
    cfg = load_config(config_path)
    root = get_project_root()
    logger = setup_logger("deviation", "phase4_deviation.log")

    interim_dir = root / cfg["paths"]["interim_dir"]
    processed_dir = root / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    aligned_path = interim_dir / "pointcloud_aligned.ply"
    meta_path = interim_dir / "bim_elements.json"
    meshes_dir = interim_dir / "bim_meshes"

    pcd = o3d.io.read_point_cloud(str(aligned_path))
    points_m = np.asarray(pcd.points)
    with open(meta_path, "r", encoding="utf-8") as f:
        elements_meta = json.load(f)

    within_mm = float(cfg["tolerances"]["within_mm"])
    minor_mm = float(cfg["tolerances"]["minor_mm"])

    logger.info("Computing signed cloud-to-mesh distances for %d points...", len(points_m))
    signed_mm, elem_ids = compute_signed_cloud_to_mesh_distance(points_m, meshes_dir, elements_meta)
    abs_mm = np.abs(signed_mm)

    point_classes = [classify_deviation(v, within_mm, minor_mm) for v in abs_mm]
    elem_lookup = {e["element_id"]: e for e in elements_meta}

    pt_df = pd.DataFrame({
        "x": points_m[:, 0],
        "y": points_m[:, 1],
        "z": points_m[:, 2],
        "nx": np.asarray(pcd.normals)[:, 0] if pcd.has_normals() else 0.0,
        "ny": np.asarray(pcd.normals)[:, 1] if pcd.has_normals() else 0.0,
        "nz": np.asarray(pcd.normals)[:, 2] if pcd.has_normals() else 0.0,
        "element_id": elem_ids,
        "element_type": [elem_lookup.get(eid, {}).get("type", "Unknown") for eid in elem_ids],
        "signed_dev_mm": np.round(signed_mm, 3),
        "abs_dev_mm": np.round(abs_mm, 3),
        "deviation_class": point_classes,
    })

    pt_out = interim_dir / "point_deviations.parquet"
    pt_df.to_parquet(pt_out, index=False)
    logger.info("Saved point-level deviations to %s", pt_out)

    # Save coloured heatmap PLY
    heatmap_pcd = o3d.geometry.PointCloud(pcd)
    heatmap_pcd.colors = o3d.utility.Vector3dVector(deviation_to_rgb(abs_mm, within_mm, minor_mm))
    heatmap_ply = interim_dir / "pointcloud_deviation_heatmap.ply"
    o3d.io.write_point_cloud(str(heatmap_ply), heatmap_pcd)

    # Element-level aggregation + coverage
    coverage_map = compute_element_coverage(
        points_m, meshes_dir, elements_meta, seed=cfg["project"]["random_seed"]
    )
    min_pts = int(cfg["deviation"]["min_points_per_element"])
    min_cov = float(cfg["deviation"]["min_coverage_pct"])

    elem_rows = []
    for elem in elements_meta:
        eid = elem["element_id"]
        sub = pt_df[pt_df["element_id"] == eid]
        cov = coverage_map.get(eid, 0.0)
        n_pts = len(sub)

        if n_pts < min_pts or cov < min_cov:
            elem_rows.append({
                "element_id": eid,
                "global_id": elem["global_id"],
                "name": elem["name"],
                "type": elem["type"],
                "level": elem["level"],
                "area_m2": elem["area_m2"],
                "volume_m3": elem["volume_m3"],
                "point_count": n_pts,
                "coverage_pct": cov,
                "mean_abs_dev_mm": np.nan,
                "mean_signed_dev_mm": np.nan,
                "median_abs_dev_mm": np.nan,
                "max_abs_dev_mm": np.nan,
                "std_dev_mm": np.nan,
                "pct_out_of_tolerance": np.nan,
                "deviation_class": "Insufficient data",
            })
        else:
            mean_abs = float(sub["abs_dev_mm"].mean())
            elem_rows.append({
                "element_id": eid,
                "global_id": elem["global_id"],
                "name": elem["name"],
                "type": elem["type"],
                "level": elem["level"],
                "area_m2": elem["area_m2"],
                "volume_m3": elem["volume_m3"],
                "point_count": n_pts,
                "coverage_pct": cov,
                "mean_abs_dev_mm": round(mean_abs, 2),
                "mean_signed_dev_mm": round(float(sub["signed_dev_mm"].mean()), 2),
                "median_abs_dev_mm": round(float(sub["abs_dev_mm"].median()), 2),
                "max_abs_dev_mm": round(float(sub["abs_dev_mm"].max()), 2),
                "std_dev_mm": round(float(sub["abs_dev_mm"].std()), 2),
                "pct_out_of_tolerance": round(float((sub["abs_dev_mm"] > within_mm).mean() * 100.0), 2),
                "deviation_class": classify_deviation(mean_abs, within_mm, minor_mm),
            })

    elem_df = pd.DataFrame(elem_rows)
    elem_csv = processed_dir / "element_deviations.csv"
    elem_df.to_csv(elem_csv, index=False)
    logger.info("Saved element deviation table to %s", elem_csv)

    pt_dist = pt_df["deviation_class"].value_counts().to_dict()
    el_dist = elem_df["deviation_class"].value_counts().to_dict()
    logger.info("Point classes: %s", pt_dist)
    logger.info("Element classes: %s", el_dist)
    return {"point_classes": pt_dist, "element_classes": el_dist, "total_points": len(pt_df)}


if __name__ == "__main__":
    run_deviation_analysis()
