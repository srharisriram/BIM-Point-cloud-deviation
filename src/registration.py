"""Phase 3: Coarse (Centroid + FPFH/RANSAC) and Fine (Point-to-Plane ICP) Registration."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from src.config import get_project_root, load_config, setup_logger
from src.preprocessing import crop_to_bim_bbox


def _compute_fpfh(
    pcd: o3d.geometry.PointCloud,
    voxel_size_m: float,
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    """Down-sample a point cloud and compute FPFH geometric descriptors."""
    pcd_down = pcd.voxel_down_sample(voxel_size_m)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size_m * 2.0, max_nn=30)
    )
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size_m * 5.0, max_nn=100),
    )
    return pcd_down, fpfh


def coarse_alignment(
    source_pcd: o3d.geometry.PointCloud,
    target_pcd: o3d.geometry.PointCloud,
    voxel_size_mm: float = 100.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Find an initial 4x4 transformation using centroid shift and FPFH + RANSAC.

    We compare centroid-only alignment against FPFH+RANSAC and keep the better start.
    """
    o3d.utility.random.seed(seed)
    voxel_m = voxel_size_mm / 1000.0

    # Candidate 1: Simple centroid translation (no rotation)
    src_center = np.asarray(source_pcd.points).mean(axis=0)
    tgt_center = np.asarray(target_pcd.points).mean(axis=0)
    t_centroid = np.eye(4)
    t_centroid[:3, 3] = tgt_center - src_center

    eval_centroid = o3d.pipelines.registration.evaluate_registration(
        source_pcd, target_pcd, max_correspondence_distance=voxel_m * 2.0, transformation=t_centroid
    )

    # Candidate 2: FPFH + RANSAC global registration (handles arbitrary rotation)
    src_down, src_fpfh = _compute_fpfh(source_pcd, voxel_m)
    tgt_down, tgt_fpfh = _compute_fpfh(target_pcd, voxel_m)

    distance_threshold = voxel_m * 1.5
    ransac_res = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_down,
        tgt_down,
        src_fpfh,
        tgt_fpfh,
        mutual_filter=True,
        max_correspondence_distance=distance_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
    )

    eval_ransac = o3d.pipelines.registration.evaluate_registration(
        source_pcd, target_pcd, max_correspondence_distance=voxel_m * 2.0,
        transformation=ransac_res.transformation
    )

    if eval_centroid.fitness >= eval_ransac.fitness:
        best_init = t_centroid
        method = "centroid_translation"
        best_eval = eval_centroid
    else:
        best_init = ransac_res.transformation
        method = "fpfh_ransac"
        best_eval = eval_ransac

    info = {
        "coarse_method": method,
        "coarse_fitness": round(float(best_eval.fitness), 4),
        "coarse_rmse_mm": round(float(best_eval.inlier_rmse) * 1000.0, 2),
    }
    return best_init, info


def fine_icp_alignment(
    source_pcd: o3d.geometry.PointCloud,
    target_pcd: o3d.geometry.PointCloud,
    init_transform: np.ndarray,
    max_correspondence_mm: float = 50.0,
    max_iteration: int = 100,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine alignment using Point-to-Plane ICP (snaps scan points onto BIM planes)."""
    max_corr_m = max_correspondence_mm / 1000.0
    if not target_pcd.has_normals():
        target_pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )

    icp_res = o3d.pipelines.registration.registration_icp(
        source_pcd,
        target_pcd,
        max_correspondence_distance=max_corr_m,
        init=init_transform,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iteration),
    )

    metrics = {
        "icp_fitness": round(float(icp_res.fitness), 4),
        "icp_rmse_mm": round(float(icp_res.inlier_rmse) * 1000.0, 2),
        "transformation_matrix": np.round(icp_res.transformation, 6).tolist(),
    }
    return icp_res.transformation, metrics


def run_registration(config_path: str | Path | None = None) -> dict[str, Any]:
    """Align cleaned point cloud to the BIM mesh and save aligned outputs."""
    cfg = load_config(config_path)
    root = get_project_root()
    logger = setup_logger("registration", "phase3_registration.log")

    interim_dir = root / cfg["paths"]["interim_dir"]
    clean_pc_path = interim_dir / "pointcloud_clean.ply"
    bim_mesh_path = interim_dir / "bim_combined.ply"

    if not clean_pc_path.exists() or not bim_mesh_path.exists():
        raise FileNotFoundError(
            "Interim files missing. Please run Phase 2 (src/preprocessing.py) first."
        )

    source_pcd = o3d.io.read_point_cloud(str(clean_pc_path))
    bim_mesh = o3d.io.read_triangle_mesh(str(bim_mesh_path))

    # Sample dense points from BIM mesh surfaces to act as the ICP target
    target_pcd = bim_mesh.sample_points_uniformly(number_of_points=250000)
    target_pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )

    reg_cfg = cfg["registration"]
    seed = cfg["project"]["random_seed"]

    init_T, coarse_info = coarse_alignment(
        source_pcd, target_pcd,
        voxel_size_mm=reg_cfg["voxel_size_coarse_mm"],
        seed=seed,
    )
    logger.info("Coarse alignment: %s", coarse_info)

    final_T, icp_info = fine_icp_alignment(
        source_pcd, target_pcd,
        init_transform=init_T,
        max_correspondence_mm=reg_cfg["icp_max_correspondence_mm"],
        max_iteration=reg_cfg["icp_max_iteration"],
    )
    logger.info("Fine ICP alignment: %s", icp_info)

    if icp_info["icp_fitness"] < 0.5:
        logger.warning(
            "Low ICP fitness (%.2f). Consider picking 3-4 common corner points manually.",
            icp_info["icp_fitness"],
        )

    aligned_pcd = o3d.geometry.PointCloud(source_pcd)
    aligned_pcd.transform(final_T)

    # Crop to BIM bounding box + margin now that coordinates are aligned
    before_crop = len(aligned_pcd.points)
    aligned_pcd = crop_to_bim_bbox(
        aligned_pcd, bim_mesh, margin_mm=cfg["preprocessing"]["bbox_margin_mm"]
    )
    after_crop = len(aligned_pcd.points)
    logger.info("Post-alignment BIM bbox crop: %d -> %d points", before_crop, after_crop)

    aligned_path = interim_dir / "pointcloud_aligned.ply"
    o3d.io.write_point_cloud(str(aligned_path), aligned_pcd)

    result = {
        **coarse_info,
        **icp_info,
        "points_before_crop": before_crop,
        "points_after_crop": after_crop,
    }
    transform_path = interim_dir / "registration_transform.json"
    with open(transform_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    logger.info("Saved aligned cloud to %s and transform to %s", aligned_path, transform_path)
    return result


if __name__ == "__main__":
    run_registration()
