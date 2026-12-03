from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import open3d as o3d

ALGORITHMS_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ALGORITHMS_ROOT.parent
if str(ALGORITHMS_ROOT) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_ROOT))

from utilities.pointcloud_to_global import load_poses, quaternion_to_rotation_matrix

DATASET_ROOT = PROJECT_ROOT / "01_dataset"
IMAGE_ROOT = DATASET_ROOT / "01_images"
GT_TRANSFORM_ROOT = DATASET_ROOT / "02_transformations_to_ground_truth"
GT_DEPTH_ROOT = DATASET_ROOT / "03_students_room08_ground_truth_depth_maps"
CAMERA_PATH = DATASET_ROOT / "03_camera_data_for_stereorectified_images.yaml"
RESULTS_ROOT = PROJECT_ROOT / "04_results"
MAX_MERGE_FRAMES = 20
SGBM_MAX_DISPARITY = 192.0


def load_camera(path: Path) -> dict[str, float | int]:
    values = {}
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if ":" not in line:
                continue
            key, raw_value = line.split(":", 1)
            try:
                values[key.strip()] = float(raw_value.strip())
            except ValueError:
                continue

    required = ("Camera.width", "Camera.height", "Camera1.fx", "Camera1.fy", "Camera1.cx", "Camera1.cy", "Base")
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"Camera calibration is missing {missing}: {path}")
    return {
        "width": int(values["Camera.width"]),
        "height": int(values["Camera.height"]),
        "fx": values["Camera1.fx"],
        "fy": values["Camera1.fy"],
        "cx": values["Camera1.cx"],
        "cy": values["Camera1.cy"],
        "baseline": values["Base"],
    }


def load_depth(path: Path, label: str) -> np.ndarray:
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None or array.ndim != 2 or array.dtype != np.float32:
        raise ValueError(f"{label} must be a readable float32 single-channel TIFF: {path}")
    return array


def load_ground_truth_transform(path: Path) -> np.ndarray:
    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        row = next(csv.DictReader(file), None)
    if row is None:
        raise ValueError(f"Ground-truth transform has no row: {path}")
    rotation = quaternion_to_rotation_matrix(
        float(row["qw"]), float(row["qx"]), float(row["qy"]), float(row["qz"])
    )
    translation = np.asarray([float(row[key]) for key in ("x", "y", "z")], dtype=np.float64)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def image_timestamp(image_path: Path) -> tuple[int, int]:
    parts = image_path.stem.removeprefix("left_").split("_")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Unexpected image timestamp: {image_path.name}")
    return int(parts[0]), int(parts[1])


def select_frames(
    sequence: str,
    model: str,
    start_frame: int,
    frame_count: int,
    include_raw: bool = True,
) -> list[dict]:
    image_dir = IMAGE_ROOT / sequence
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image sequence not found: {image_dir}")
    poses = load_poses(image_dir / "poses.txt")
    candidates = []
    for image_path in sorted(image_dir.glob("left_*")):
        if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            continue
        stem = image_path.stem.removeprefix("left_")
        timestamp = image_timestamp(image_path)
        gt_depth = GT_DEPTH_ROOT / sequence / f"{stem}.tif"
        gt_transform = GT_TRANSFORM_ROOT / sequence / f"{stem}.txt"
        source_paths = {
            "unidepth_raw": RESULTS_ROOT / "nde" / model / sequence / f"{stem}_depth.tif",
            "unidepth_corrected": RESULTS_ROOT / "correction" / model / sequence / f"{stem}_corrected_depth.tif",
            "sgbm": RESULTS_ROOT / "sgbm" / sequence / f"{stem}_disparity.tif",
        }
        cloud_paths = {
            "unidepth_raw": RESULTS_ROOT / "pointclouds" / "nde" / model / sequence / f"{stem}.ply",
            "unidepth_corrected": RESULTS_ROOT / "pointclouds" / "correction" / model / sequence / f"{stem}.ply",
            "sgbm": RESULTS_ROOT / "pointclouds" / "sgbm" / sequence / f"{stem}.ply",
        }
        selected_sources = (
            tuple(source_paths)
            if include_raw
            else ("unidepth_corrected", "sgbm")
        )
        needed = [
            gt_depth,
            gt_transform,
            *(source_paths[name] for name in selected_sources),
            *(cloud_paths[name] for name in selected_sources),
        ]
        if timestamp in poses and all(path.is_file() for path in needed):
            candidates.append({
                "stem": stem,
                "image": image_path,
                "gt_depth": gt_depth,
                "gt_transform_path": gt_transform,
                "pose": poses[timestamp],
                "source_paths": source_paths,
                "cloud_paths": cloud_paths,
            })

    start_index = start_frame - 1
    selected = candidates[start_index : start_index + frame_count]
    if len(selected) != frame_count:
        raise ValueError(
            f"Requested {frame_count} frame(s) from index {start_frame}, but only "
            f"{len(selected)} complete image/GT/result set(s) are available."
        )
    return selected


def disparity_to_depth(disparity: np.ndarray, camera: dict) -> np.ndarray:
    valid = np.isfinite(disparity) & (disparity > 0) & (disparity < SGBM_MAX_DISPARITY)
    filtered = np.where(valid, disparity, 0).astype(np.float32)
    local_median = cv2.medianBlur(filtered, 5)
    tolerance = np.maximum(2.0, local_median * 0.1)
    valid &= (local_median > 0) & (np.abs(filtered - local_median) <= tolerance)
    depth = np.zeros(disparity.shape, dtype=np.float32)
    depth[valid] = (camera["fx"] * camera["baseline"] / disparity[valid]).astype(np.float32)
    return depth


def depth_metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float | int]:
    valid = np.isfinite(prediction) & (prediction > 0) & np.isfinite(ground_truth) & (ground_truth > 0)
    count = int(np.count_nonzero(valid))
    gt_valid_count = int(np.count_nonzero(np.isfinite(ground_truth) & (ground_truth > 0)))
    if count == 0:
        raise ValueError("Prediction and GT have no common valid pixels.")
    error = prediction[valid].astype(np.float64) - ground_truth[valid].astype(np.float64)
    absolute = np.abs(error)
    return {
        "valid_pixels": count,
        "gt_coverage": count / gt_valid_count if gt_valid_count else 0.0,
        "mae_m": float(np.mean(absolute)),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "median_abs_error_m": float(np.median(absolute)),
        "p95_abs_error_m": float(np.percentile(absolute, 95)),
        "abs_rel": float(np.mean(absolute / ground_truth[valid])),
    }


def pointcloud_metrics(
    cloud: o3d.geometry.PointCloud,
    ground_truth: np.ndarray,
    camera: dict,
    predicted_pose: np.ndarray,
    gt_pose: np.ndarray,
    world_alignment: np.ndarray,
) -> dict[str, float | int]:
    points = np.asarray(cloud.points)
    z = points[:, 2]
    valid_z = np.isfinite(points).all(axis=1) & (z > 0)
    safe_z = np.where(valid_z, z, 1.0)
    cols = np.rint(points[:, 0] * camera["fx"] / safe_z + camera["cx"]).astype(np.int64)
    rows = np.rint(points[:, 1] * camera["fy"] / safe_z + camera["cy"]).astype(np.int64)
    inside = valid_z & (rows >= 0) & (rows < ground_truth.shape[0]) & (cols >= 0) & (cols < ground_truth.shape[1])
    point_indices = np.flatnonzero(inside)
    rows = rows[inside]
    cols = cols[inside]
    gt_z = ground_truth[rows, cols]
    gt_valid = np.isfinite(gt_z) & (gt_z > 0)
    point_indices = point_indices[gt_valid]
    rows = rows[gt_valid]
    cols = cols[gt_valid]
    gt_z = gt_z[gt_valid].astype(np.float64)
    predicted_points = points[point_indices].astype(np.float64)
    if not len(predicted_points):
        raise ValueError("Point cloud has no points mapping to valid GT pixels.")

    gt_points = np.column_stack((
        (cols - camera["cx"]) * gt_z / camera["fx"],
        (rows - camera["cy"]) * gt_z / camera["fy"],
        gt_z,
    ))
    z_error = predicted_points[:, 2] - gt_z
    local_distance = np.linalg.norm(predicted_points - gt_points, axis=1)
    aligned_pose = world_alignment @ predicted_pose
    predicted_global = predicted_points @ aligned_pose[:3, :3].T + aligned_pose[:3, 3]
    gt_global = gt_points @ gt_pose[:3, :3].T + gt_pose[:3, 3]
    global_distance = np.linalg.norm(predicted_global - gt_global, axis=1)
    absolute_z_error = np.abs(z_error)
    gt_valid_count = int(np.count_nonzero(np.isfinite(ground_truth) & (ground_truth > 0)))

    def summarize(values: np.ndarray, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}_mae_m": float(np.mean(values)),
            f"{prefix}_rmse_m": float(np.sqrt(np.mean(values**2))),
            f"{prefix}_median_m": float(np.median(values)),
            f"{prefix}_p95_m": float(np.percentile(values, 95)),
        }

    result: dict[str, float | int] = {
        "pointcloud_valid_points": int(len(predicted_points)),
        "pointcloud_gt_coverage": len(predicted_points) / gt_valid_count if gt_valid_count else 0.0,
        "pointcloud_depth_mae_m": float(np.mean(absolute_z_error)),
        "pointcloud_depth_rmse_m": float(np.sqrt(np.mean(z_error**2))),
        "pointcloud_depth_median_abs_error_m": float(np.median(absolute_z_error)),
        "pointcloud_depth_abs_rel": float(np.mean(absolute_z_error / gt_z)),
    }
    result.update(summarize(local_distance, "pointcloud_local_3d"))
    result.update(summarize(global_distance, "pointcloud_global_3d"))
    return result


def rotation_error_degrees(first: np.ndarray, second: np.ndarray) -> float:
    relative = first[:3, :3].T @ second[:3, :3]
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(
        description="Evaluate local depth and global point-cloud transforms against the dataset ground truth."
    )
    parser.add_argument("--sequence", default="2026_04_07-14_05_46", help="Dataset sequence folder name.")
    parser.add_argument("--model", default="unidepth", help="NDE model folder used for raw/corrected depth.")
    parser.add_argument("--start-frame", type=int, default=1, help="1-based start among complete matched frames.")
    parser.add_argument(
        "--frames", type=int, default=20,
        help=f"Number of matched frames to evaluate (maximum {MAX_MERGE_FRAMES}).",
    )
    parser.add_argument(
        "--exclude-raw",
        action="store_true",
        help="Skip raw NDE maps and clouds for models with relative depth scale.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional output folder for this evaluation run.",
    )
    args = parser.parse_args(argv)
    if args.frames < 1 or args.frames > MAX_MERGE_FRAMES:
        parser.error(f"--frames must be between 1 and {MAX_MERGE_FRAMES}.")
    if args.start_frame < 1:
        parser.error("--start-frame must be at least 1")

    camera = load_camera(CAMERA_PATH)
    frames = select_frames(
        args.sequence,
        args.model,
        args.start_frame,
        args.frames,
        include_raw=not args.exclude_raw,
    )
    if len(frames) > MAX_MERGE_FRAMES:
        raise RuntimeError("Safety limit exceeded: refusing to merge more than 20 images.")
    gt_poses = [load_ground_truth_transform(frame["gt_transform_path"]) for frame in frames]
    estimated_poses = [frame["pose"] for frame in frames]
    world_alignment = gt_poses[0] @ np.linalg.inv(estimated_poses[0])

    output_root = args.output_dir or RESULTS_ROOT / "comparison" / args.sequence
    rows = []
    pose_translations = []
    pose_rotations = []
    for frame_index, (frame, gt_pose) in enumerate(zip(frames, gt_poses), start=args.start_frame):
        stem = frame["stem"]
        gt_depth = load_depth(frame["gt_depth"], "Ground-truth depth")

        aligned_pose = world_alignment @ frame["pose"]
        pose_translations.append(float(np.linalg.norm(aligned_pose[:3, 3] - gt_pose[:3, 3])))
        pose_rotations.append(rotation_error_degrees(gt_pose, aligned_pose))

        corrected_depth = load_depth(frame["source_paths"]["unidepth_corrected"], "Corrected UniDepth")
        disparity = load_depth(frame["source_paths"]["sgbm"], "SGBM disparity")
        sgbm_depth = disparity_to_depth(disparity, camera)
        predictions = {
            f"{args.model}_corrected": (corrected_depth, "unidepth_corrected"),
            "sgbm": (sgbm_depth, "sgbm"),
        }
        if not args.exclude_raw:
            predictions[f"{args.model}_raw"] = (
                load_depth(frame["source_paths"]["unidepth_raw"], "Raw NDE"),
                "unidepth_raw",
            )

        for source_name, (prediction, cloud_source_name) in predictions.items():
            map_stats = depth_metrics(prediction, gt_depth)
            local_cloud = o3d.io.read_point_cloud(str(frame["cloud_paths"][cloud_source_name]))
            if local_cloud.is_empty():
                raise ValueError(f"Local point cloud is empty: {frame['cloud_paths'][cloud_source_name]}")
            cloud_stats = pointcloud_metrics(
                local_cloud, gt_depth, camera, frame["pose"], gt_pose, world_alignment
            )
            rows.append({
                "frame": frame_index,
                "timestamp": stem,
                "source": source_name,
                **{f"map_{key}": value for key, value in map_stats.items()},
                **cloud_stats,
            })

    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / f"{args.model}_pointcloud_metrics_per_frame.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summaries = {}
    source_names = [f"{args.model}_corrected", "sgbm"]
    if not args.exclude_raw:
        source_names.insert(0, f"{args.model}_raw")
    for source_name in source_names:
        source_rows = [row for row in rows if row["source"] == source_name]
        summaries[source_name] = {
            key: float(np.mean([row[key] for row in source_rows]))
            for key in (
                "map_gt_coverage", "map_mae_m", "map_rmse_m", "map_median_abs_error_m", "map_abs_rel",
                "pointcloud_gt_coverage", "pointcloud_depth_mae_m", "pointcloud_depth_rmse_m",
                "pointcloud_depth_median_abs_error_m", "pointcloud_depth_abs_rel",
                "pointcloud_local_3d_mae_m", "pointcloud_local_3d_rmse_m",
                "pointcloud_global_3d_mae_m", "pointcloud_global_3d_rmse_m",
            )
        }

    metadata = {
        "sequence": args.sequence,
        "model": args.model,
        "frames_evaluated": len(frames),
        "maximum_allowed_frames": MAX_MERGE_FRAMES,
        "first_timestamp": frames[0]["stem"],
        "last_timestamp": frames[-1]["stem"],
        "pose_alignment_translation_median_m": float(np.median(pose_translations)),
        "pose_alignment_translation_max_m": float(np.max(pose_translations)),
        "pose_alignment_rotation_median_deg": float(np.median(pose_rotations)),
        "pose_alignment_rotation_max_deg": float(np.max(pose_rotations)),
        "mean_per_frame_metrics": summaries,
        "results_root": str(output_root),
    }
    json_path = output_root / f"{args.model}_pointcloud_summary.json"
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Frames evaluated: {len(frames)} (maximum: {MAX_MERGE_FRAMES})")
    print(
        "Pose alignment against GT: "
        f"translation median/max={metadata['pose_alignment_translation_median_m']:.8f}/"
        f"{metadata['pose_alignment_translation_max_m']:.8f} m, "
        f"rotation median/max={metadata['pose_alignment_rotation_median_deg']:.6f}/"
        f"{metadata['pose_alignment_rotation_max_deg']:.6f} deg"
    )
    for source_name, values in summaries.items():
        print(
            f"{source_name}: PLY depth MAE={values['pointcloud_depth_mae_m']:.4f} m, "
            f"RMSE={values['pointcloud_depth_rmse_m']:.4f} m, "
            f"median AE={values['pointcloud_depth_median_abs_error_m']:.4f} m, "
            f"coverage={values['pointcloud_gt_coverage']:.1%}; "
            f"local/global 3D RMSE={values['pointcloud_local_3d_rmse_m']:.4f}/"
            f"{values['pointcloud_global_3d_rmse_m']:.4f} m "
            f"(raw map RMSE={values['map_rmse_m']:.4f} m)"
        )
    print(f"Metrics: {csv_path}")
    print(f"Summary: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
