"""Phase 5: Geometric feature engineering (point-level and element-level, zero leakage)."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.config import get_project_root, load_config, setup_logger

LEAKAGE_COLUMNS = {"signed_dev_mm", "abs_dev_mm", "deviation_class"}


def compute_local_geometry_features(
    points_m: np.ndarray,
    k_neighbors: int = 20,
    batch_size: int = 50000,
) -> pd.DataFrame:
    """Compute local 3D geometric features using k-NN covariance eigenvalues.

    Features: linearity, planarity, sphericity, curvature, local_roughness_mm,
    local_density, and height_above_floor_m.
    """
    n_pts = len(points_m)
    tree = cKDTree(points_m)

    linearity = np.zeros(n_pts, dtype=np.float32)
    planarity = np.zeros(n_pts, dtype=np.float32)
    sphericity = np.zeros(n_pts, dtype=np.float32)
    curvature = np.zeros(n_pts, dtype=np.float32)
    roughness_mm = np.zeros(n_pts, dtype=np.float32)
    local_density = np.zeros(n_pts, dtype=np.float32)

    for start in range(0, n_pts, batch_size):
        end = min(start + batch_size, n_pts)
        dists, idxs = tree.query(points_m[start:end], k=k_neighbors, workers=-1)
        nbrs = points_m[idxs]  # (B, k, 3)
        centered = nbrs - nbrs.mean(axis=1, keepdims=True)
        cov = np.einsum("bki,bkj->bij", centered, centered) / max(k_neighbors - 1, 1)

        # eigh returns eigenvalues in ascending order: l3 <= l2 <= l1
        evals = np.linalg.eigh(cov)[0]
        evals = np.maximum(evals, 1e-12)
        l3, l2, l1 = evals[:, 0], evals[:, 1], evals[:, 2]
        lsum = l1 + l2 + l3

        linearity[start:end] = (l1 - l2) / l1
        planarity[start:end] = (l2 - l3) / l1
        sphericity[start:end] = l3 / l1
        curvature[start:end] = l3 / lsum
        roughness_mm[start:end] = np.sqrt(l3) * 1000.0

        r_max = np.maximum(dists[:, -1], 1e-4)
        vol = (4.0 / 3.0) * np.pi * (r_max ** 3)
        local_density[start:end] = np.clip(k_neighbors / vol, 0.0, 1e7)

    z_floor = float(np.percentile(points_m[:, 2], 1.0))
    height_above_floor_m = points_m[:, 2] - z_floor

    return pd.DataFrame({
        "linearity": linearity,
        "planarity": planarity,
        "sphericity": sphericity,
        "curvature": curvature,
        "local_roughness_mm": roughness_mm,
        "local_density": local_density,
        "height_above_floor_m": height_above_floor_m.astype(np.float32),
    })


def drop_highly_correlated_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    threshold: float = 0.90,
) -> tuple[list[str], list[str]]:
    """Remove redundant features whose pairwise absolute correlation exceeds threshold."""
    corr = df[feature_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    dropped = [col for col in upper.columns if any(upper[col] > threshold)]
    kept = [col for col in feature_cols if col not in dropped]
    return kept, dropped


def run_feature_engineering(config_path: str | Path | None = None) -> dict[str, Any]:
    """Build point-level and element-level feature tables in data/processed/."""
    cfg = load_config(config_path)
    root = get_project_root()
    logger = setup_logger("features", "phase5_features.log")

    interim_dir = root / cfg["paths"]["interim_dir"]
    processed_dir = root / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    pt_dev_path = interim_dir / "point_deviations.parquet"
    elem_dev_path = processed_dir / "element_deviations.csv"
    if not pt_dev_path.exists() or not elem_dev_path.exists():
        raise FileNotFoundError("Phase 4 outputs missing. Run src/deviation.py first.")

    pt_df = pd.read_parquet(pt_dev_path)
    elem_df = pd.read_csv(elem_dev_path)

    logger.info("Computing local 3D geometric features for %d points...", len(pt_df))
    pts = pt_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    geom_feats = compute_local_geometry_features(pts, k_neighbors=20)

    # Combine coordinates, normals, geometric features, and element_type encoding
    pt_full = pd.concat([pt_df.reset_index(drop=True), geom_feats], axis=1)
    pt_full["abs_nz"] = pt_full["nz"].abs()

    # One-hot encode element_type (Wall, Slab, Door, etc.)
    type_dummies = pd.get_dummies(pt_full["element_type"], prefix="type", dtype=int)
    pt_full = pd.concat([pt_full, type_dummies], axis=1)

    raw_feature_cols = [
        "x", "y", "z", "nx", "ny", "nz", "abs_nz",
        "linearity", "planarity", "sphericity", "curvature",
        "local_roughness_mm", "local_density", "height_above_floor_m",
        *type_dummies.columns.tolist(),
    ]
    assert not (set(raw_feature_cols) & LEAKAGE_COLUMNS), "Data leakage detected!"

    kept_cols, dropped_cols = drop_highly_correlated_features(
        pt_full, raw_feature_cols, threshold=0.90
    )
    logger.info("Dropped %d highly correlated features: %s", len(dropped_cols), dropped_cols)
    logger.info("Kept %d point-level features: %s", len(kept_cols), kept_cols)

    # Save point-level table (IDs + kept features + targets)
    save_cols = ["element_id", "element_type"] + kept_cols + [
        "signed_dev_mm", "abs_dev_mm", "deviation_class"
    ]
    pt_out = processed_dir / "point_features.parquet"
    pt_full[save_cols].to_parquet(pt_out, index=False)

    # Aggregate geometric features per BIM element for Task 2 (element-level regression)
    agg_stats = (
        pt_full.groupby("element_id")
        .agg(
            mean_roughness_mm=("local_roughness_mm", "mean"),
            max_roughness_mm=("local_roughness_mm", "max"),
            std_roughness_mm=("local_roughness_mm", "std"),
            mean_planarity=("planarity", "mean"),
            mean_linearity=("linearity", "mean"),
            mean_curvature=("curvature", "mean"),
            mean_abs_nz=("abs_nz", "mean"),
            mean_height_m=("height_above_floor_m", "mean"),
            mean_density=("local_density", "mean"),
        )
        .reset_index()
    )
    elem_full = elem_df.merge(agg_stats, on="element_id", how="left")
    elem_out = processed_dir / "element_features.csv"
    elem_full.to_csv(elem_out, index=False)

    logger.info("Saved %s and %s", pt_out, elem_out)
    return {
        "n_points": len(pt_full),
        "kept_features": kept_cols,
        "dropped_features": dropped_cols,
        "n_elements": len(elem_full),
    }


if __name__ == "__main__":
    run_feature_engineering()
