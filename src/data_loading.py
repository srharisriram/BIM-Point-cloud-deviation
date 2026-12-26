"""Data loading utilities for point clouds (.ply, .las, .laz, .xyz, .pts) and BIM (.ifc)."""

from pathlib import Path
from typing import Any

import ifcopenshell
import ifcopenshell.util.unit
import numpy as np
import open3d as o3d

SUPPORTED_PC_EXTS = {".ply", ".las", ".laz", ".xyz", ".pts"}


def discover_raw_files(raw_dir: Path) -> tuple[list[Path], Path | None]:
    """Find all point cloud files and the IFC file inside data/raw/."""
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data folder not found at {raw_dir}. "
            "Please place your .ply and .ifc files inside data/raw/."
        )

    pc_files = sorted(
        p for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_PC_EXTS
    )
    ifc_files = sorted(
        p for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".ifc"
    )
    ifc_path = ifc_files[0] if ifc_files else None
    return pc_files, ifc_path


def detect_coordinate_units(bbox_extent: np.ndarray) -> str:
    """Guess whether coordinates are in metres ('m') or millimetres ('mm') from bounding box size.

    A typical room/building is 2 to 200 m across (or 2,000 to 200,000 mm across).
    """
    max_dim = float(np.max(bbox_extent))
    if max_dim == 0:
        return "unknown"
    return "mm" if max_dim > 500.0 else "m"


def load_point_cloud(
    pc_paths: Path | list[Path],
) -> tuple[o3d.geometry.PointCloud, dict[str, Any]]:
    """Load one or more point cloud files and combine them into a single Open3D PointCloud."""
    if isinstance(pc_paths, Path):
        pc_paths = [pc_paths]

    if not pc_paths:
        raise FileNotFoundError(
            "No point cloud files found. Supported formats: .ply, .las, .laz, .xyz, .pts"
        )

    combined = o3d.geometry.PointCloud()
    per_file_info = []

    for path in pc_paths:
        if not path.exists():
            raise FileNotFoundError(f"Point cloud file missing: {path}")

        ext = path.suffix.lower()
        if ext in {".ply", ".xyz", ".pts"}:
            pcd = o3d.io.read_point_cloud(str(path))
        elif ext in {".las", ".laz"}:
            import laspy
            las = laspy.read(str(path))
            pts = np.vstack((las.x, las.y, las.z)).T
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)
            if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
                rgb = np.vstack((las.red, las.green, las.blue)).T / 65535.0
                pcd.colors = o3d.utility.Vector3dVector(rgb)
        else:
            raise ValueError(f"Unsupported point cloud format: {ext}")

        n_pts = len(pcd.points)
        if n_pts == 0:
            raise ValueError(f"Point cloud file '{path.name}' contains 0 readable points.")

        per_file_info.append({
            "file": path.name,
            "points": n_pts,
            "has_colors": pcd.has_colors(),
            "has_normals": pcd.has_normals(),
        })
        combined += pcd

    pts = np.asarray(combined.points)
    bbox_min = pts.min(axis=0)
    bbox_max = pts.max(axis=0)
    extent = bbox_max - bbox_min
    inferred_unit = detect_coordinate_units(extent)

    metadata = {
        "total_points": len(pts),
        "files": per_file_info,
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "extent": extent.tolist(),
        "inferred_unit": inferred_unit,
        "has_colors": combined.has_colors(),
        "has_normals": combined.has_normals(),
    }
    return combined, metadata


def load_ifc_summary(ifc_path: Path) -> tuple[ifcopenshell.file, dict[str, Any]]:
    """Load an IFC file and extract schema, units, storeys, and element counts."""
    if not ifc_path.exists():
        raise FileNotFoundError(
            f"IFC file not found at {ifc_path}. Please export your Revit model to IFC first."
        )

    model = ifcopenshell.open(str(ifc_path))
    unit_scale_to_m = ifcopenshell.util.unit.calculate_unit_scale(model)
    length_unit = "mm" if abs(unit_scale_to_m - 0.001) < 1e-6 else "m"

    storeys = [s.Name or "Unnamed Storey" for s in model.by_type("IfcBuildingStorey")]

    target_types = [
        "IfcWall",
        "IfcWallStandardCase",
        "IfcSlab",
        "IfcColumn",
        "IfcBeam",
        "IfcDoor",
        "IfcWindow",
        "IfcRoof",
        "IfcStair",
        "IfcRailing",
        "IfcFurnishingElement",
    ]
    element_counts = {}
    for etype in target_types:
        elems = model.by_type(etype)
        if elems:
            element_counts[etype] = len(elems)

    summary = {
        "file": ifc_path.name,
        "schema": model.schema,
        "unit_scale_to_m": float(unit_scale_to_m),
        "length_unit": length_unit,
        "storeys": storeys,
        "element_counts": element_counts,
        "total_products": len(model.by_type("IfcProduct")),
    }
    return model, summary
