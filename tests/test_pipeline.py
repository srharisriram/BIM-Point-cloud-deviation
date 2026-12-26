"""Phase 9: Unit and synthetic integration tests for the Scan-vs-BIM pipeline."""

import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd

from src.config import get_project_root, load_config
from src.data_loading import detect_coordinate_units, load_point_cloud
from src.deviation import classify_deviation, compute_signed_cloud_to_mesh_distance
from src.predict import load_models, predict_elements, predict_points


def test_unit_detection():
    """Verify coordinate unit auto-detection for metres vs millimetres."""
    assert detect_coordinate_units(np.array([10.5, 11.5, 2.8])) == "m"
    assert detect_coordinate_units(np.array([10500.0, 11500.0, 2800.0])) == "mm"


def test_tolerance_thresholds():
    """Verify tolerance classification boundaries (<=10 mm, 10-25 mm, >25 mm)."""
    assert classify_deviation(0.0, 10.0, 25.0) == "Within tolerance"
    assert classify_deviation(10.0, 10.0, 25.0) == "Within tolerance"
    assert classify_deviation(15.0, 10.0, 25.0) == "Minor deviation"
    assert classify_deviation(25.0, 10.0, 25.0) == "Minor deviation"
    assert classify_deviation(25.1, 10.0, 25.0) == "Major deviation"


def test_sample_data_loading():
    """Verify sample point cloud loads cleanly with expected points."""
    root = get_project_root()
    sample_ply = root / "data" / "sample" / "sample_scan_aligned.ply"
    pcd, meta = load_point_cloud(sample_ply)
    assert meta["total_points"] == len(pcd.points)
    assert meta["total_points"] > 1000
    assert meta["inferred_unit"] == "m"


def test_synthetic_shifted_wall_15mm():
    """Synthetic test: a flat wall shifted by exactly 15 mm must report ~15 mm and Minor deviation."""
    # Create a 4m x 3m vertical wall at y = 0 (mesh in X-Z plane)
    wall_mesh = o3d.geometry.TriangleMesh.create_box(width=4.0, height=0.2, depth=3.0)
    # Front face is at y = 0.200 m; sample points shifted by +15 mm (+0.015 m) along +Y
    xs = np.linspace(0.5, 3.5, 20)
    zs = np.linspace(0.5, 2.5, 20)
    grid_x, grid_z = np.meshgrid(xs, zs)
    scan_pts = np.column_stack([
        grid_x.ravel(),
        np.full(grid_x.size, 0.215),  # 15 mm outside y = 0.200
        grid_z.ravel(),
    ])

    with tempfile.TemporaryDirectory() as tmpdir:
        meshes_dir = Path(tmpdir)
        mesh_file = "001_IfcWall_SYNTH.ply"
        o3d.io.write_triangle_mesh(str(meshes_dir / mesh_file), wall_mesh)
        elements_meta = [{"element_id": 1, "type": "IfcWall", "mesh_file": mesh_file}]

        signed_mm, elem_ids = compute_signed_cloud_to_mesh_distance(
            scan_pts, meshes_dir, elements_meta
        )

    mean_abs_mm = float(np.mean(np.abs(signed_mm)))
    assert np.all(elem_ids == 1)
    assert abs(mean_abs_mm - 15.0) < 0.5, f"Expected ~15.0 mm, got {mean_abs_mm:.2f} mm"
    assert classify_deviation(mean_abs_mm, 10.0, 25.0) == "Minor deviation"


def test_model_prediction_shapes():
    """Verify saved classifier and regressor bundles produce valid prediction shapes."""
    root = get_project_root()
    cfg = load_config()
    clf_bundle, reg_bundle = load_models(root / cfg["paths"]["models_dir"])

    pt_df = pd.read_parquet(root / cfg["paths"]["processed_dir"] / "point_features.parquet").head(50)
    pt_preds = predict_points(pt_df, clf_bundle)
    assert len(pt_preds) == 50
    assert "predicted_class" in pt_preds.columns

    el_df = pd.read_csv(root / cfg["paths"]["processed_dir"] / "element_features.csv").head(10)
    el_preds = predict_elements(el_df, reg_bundle)
    assert len(el_preds) == 10
    assert not el_preds.isna().any()
