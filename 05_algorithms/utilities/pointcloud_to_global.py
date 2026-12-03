from argparse import ArgumentParser
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import open3d as o3d

## python Project\05_algorithms\utilities\pointcloud_to_global.py --image 1775563548_891492685 --workers 8

## python Project\05_algorithms\utilities\pointcloud_to_global.py --workers 8
## python Project\05_algorithms\utilities\pointcloud_to_global.py --merge unidepth --source correction --workers 8

def find_project_root(script_path: Path) -> Path:
    for candidate in script_path.resolve().parents:
        if (candidate / "01_dataset").is_dir() and (candidate / "04_results").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate project root above: {script_path}")


PROJECT_ROOT = find_project_root(Path(__file__))
IMAGE_ROOT = PROJECT_ROOT / "01_dataset" / "01_images"
POINTCLOUD_ROOT = PROJECT_ROOT / "04_results" / "pointclouds"
GLOBAL_POINTCLOUD_ROOT = PROJECT_ROOT / "04_results" / "pointclouds_global"
DEFAULT_VOXEL_SIZE = 0.02
MAX_ACCUMULATED_POINTS = 1_000_000


def discover_pointclouds() -> list[Path]:
    if not POINTCLOUD_ROOT.is_dir():
        raise FileNotFoundError(f"Point cloud folder not found: {POINTCLOUD_ROOT}")
    return sorted(path for path in POINTCLOUD_ROOT.rglob("*.ply") if path.is_file())


def sequence_for_pointcloud(pointcloud_path: Path) -> Path:
    relative = pointcloud_path.relative_to(POINTCLOUD_ROOT)
    if len(relative.parts) < 3:
        raise ValueError(f"Unexpected point cloud path layout: {relative}")

    source_group = relative.parts[0]
    if source_group in {"nde", "correction"}:
        sequence_parts = relative.parts[2:-1]
    elif source_group == "sgbm":
        sequence_parts = relative.parts[1:-1]
    else:
        raise ValueError(f"Unknown point cloud source group '{source_group}': {relative}")

    if not sequence_parts:
        raise ValueError(f"Point cloud path has no sequence folder: {relative}")
    return Path(*sequence_parts)


def timestamp_for_pointcloud(pointcloud_path: Path) -> tuple[int, int]:
    parts = pointcloud_path.stem.removeprefix("left_").split("_")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Expected '<seconds>_<nanoseconds>' point cloud name: {pointcloud_path.name}")
    return int(parts[0]), int(parts[1])


def quaternion_to_rotation_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    quaternion = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    if not np.all(np.isfinite(quaternion)):
        raise ValueError("Pose quaternion contains non-finite values.")
    norm = float(np.linalg.norm(quaternion))
    if norm == 0:
        raise ValueError("Pose quaternion has zero length.")
    w, x, y, z = quaternion / norm

    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def camera_to_world_matrix(pose_row: dict[str, str]) -> np.ndarray:
    rotation = quaternion_to_rotation_matrix(
        float(pose_row["qw"]),
        float(pose_row["qx"]),
        float(pose_row["qy"]),
        float(pose_row["qz"]),
    )
    translation = np.asarray(
        [float(pose_row["x"]), float(pose_row["y"]), float(pose_row["z"])],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(translation)):
        raise ValueError("Pose translation contains non-finite values.")

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def load_poses(path: Path) -> dict[tuple[int, int], np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Pose file not found: {path}")

    poses = {}
    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "timestamp_sec", "timestamp_nanosec", "x", "y", "z", "qw", "qx", "qy", "qz",
        }
        headers = {name.strip() for name in (reader.fieldnames or [])}
        missing = required - headers
        if missing:
            raise ValueError(f"Pose file is missing columns {sorted(missing)}: {path}")

        for raw_row in reader:
            row = {key.strip(): value.strip() for key, value in raw_row.items() if key is not None}
            timestamp = (int(row["timestamp_sec"]), int(row["timestamp_nanosec"]))
            if timestamp in poses:
                raise ValueError(f"Duplicate timestamp {timestamp} in pose file: {path}")
            poses[timestamp] = camera_to_world_matrix(row)
    return poses


def output_path_for(pointcloud_path: Path) -> Path:
    relative = pointcloud_path.relative_to(POINTCLOUD_ROOT)
    return GLOBAL_POINTCLOUD_ROOT / relative.parent / f"{pointcloud_path.stem}_global.ply"


def merge_pointclouds(
    pointcloud_paths: list[Path],
    output_path: Path,
    voxel_size: float,
) -> int:
    merged = None
    for pointcloud_path in pointcloud_paths:
        cloud = o3d.io.read_point_cloud(str(pointcloud_path))
        if cloud.is_empty():
            raise ValueError(f"Point cloud is empty or unreadable: {pointcloud_path}")
        cloud = cloud.voxel_down_sample(voxel_size)
        if merged is None:
            merged = cloud
        else:
            merged += cloud

        if len(merged.points) > MAX_ACCUMULATED_POINTS:
            merged = merged.voxel_down_sample(voxel_size)

    if merged is None or merged.is_empty():
        raise ValueError("No valid points to merge.")
    merged = merged.voxel_down_sample(voxel_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output_path), merged, write_ascii=False):
        raise RuntimeError(f"Could not write merged point cloud: {output_path}")
    return len(merged.points)


def transform_pointcloud(
    pointcloud_path: Path,
    output_path: Path,
    transform: np.ndarray,
    save_mask: bool,
) -> tuple[int, bool]:
    cloud = o3d.io.read_point_cloud(str(pointcloud_path))
    if cloud.is_empty():
        raise ValueError(f"Point cloud is empty or unreadable: {pointcloud_path}")

    # Poses describe T_w_c. Applying it converts camera-frame points to world coordinates.
    cloud.transform(transform)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output_path), cloud, write_ascii=False):
        raise RuntimeError(f"Could not write transformed point cloud: {output_path}")

    mask_written = False
    if save_mask:
        source_mask = pointcloud_path.with_name(f"{pointcloud_path.stem}_valid_mask.png")
        if source_mask.is_file():
            output_mask = output_path.with_name(f"{output_path.stem}_valid_mask.png")
            shutil.copyfile(source_mask, output_mask)
            mask_written = True
    return len(cloud.points), mask_written


def process_pointcloud(
    pointcloud_path: Path,
    transform: np.ndarray,
    save_mask: bool,
) -> tuple[Path | None, int | None, bool, float, Exception | None]:
    started = perf_counter()
    try:
        output_path = output_path_for(pointcloud_path)
        count, mask_written = transform_pointcloud(
            pointcloud_path,
            output_path,
            transform,
            save_mask,
        )
        return output_path, count, mask_written, perf_counter() - started, None
    except Exception as exc:
        return None, None, False, perf_counter() - started, exc


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(
        description="Transform per-frame point clouds from camera coordinates to world coordinates using poses.txt."
    )
    parser.add_argument("--workers", type=int, default=1, help="Number of point clouds processed concurrently.")
    parser.add_argument(
        "--image",
        "--image-name",
        dest="image_name",
        help="Optionally process one timestamp, e.g. 1775563548_891492685.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Also copy each available black-and-white source validity mask.",
    )
    parser.add_argument(
        "--merge",
        nargs="?",
        const="all",
        default=None,
        metavar="MODEL",
        help="Merge all groups, or only one model such as depth_pro, unidepth, or sgbm.",
    )
    parser.add_argument(
        "--source",
        choices=("nde", "correction", "sgbm"),
        help="Restrict merging to raw NDE, corrected, or SGBM point clouds.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=DEFAULT_VOXEL_SIZE,
        help=f"Voxel size in meters for merging (default: {DEFAULT_VOXEL_SIZE:.2f}).",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.voxel_size <= 0:
        parser.error("--voxel-size must be positive")

    pointclouds = discover_pointclouds()
    if args.source is not None:
        pointclouds = [
            path for path in pointclouds
            if path.relative_to(POINTCLOUD_ROOT).parts[0].casefold() == args.source.casefold()
        ]
    selected_model = (args.merge or "all").casefold()
    if selected_model != "all":
        pointclouds = [
            path for path in pointclouds
            if (
                path.relative_to(POINTCLOUD_ROOT).parts[1].casefold() == selected_model
                if path.relative_to(POINTCLOUD_ROOT).parts[0] in {"nde", "correction"}
                and len(path.relative_to(POINTCLOUD_ROOT).parts) > 1
                else path.relative_to(POINTCLOUD_ROOT).parts[0].casefold() == selected_model
            )
        ]
    if (args.merge is not None or args.source is not None) and not pointclouds:
        raise FileNotFoundError(
            f"No point clouds match --merge {args.merge!r} and --source {args.source!r}."
        )
    if args.image_name:
        requested = Path(args.image_name).stem.removeprefix("left_").removesuffix("_global")
        pointclouds = [
            path for path in pointclouds
            if path.stem.removeprefix("left_") == requested
        ]
        if not pointclouds:
            raise FileNotFoundError(f"No point clouds match --image {args.image_name!r}.")

    pose_cache: dict[Path, dict[tuple[int, int], np.ndarray]] = {}
    jobs = []
    skipped = 0
    failures = []
    for pointcloud_path in pointclouds:
        try:
            sequence = sequence_for_pointcloud(pointcloud_path)
            pose_path = IMAGE_ROOT / sequence / "poses.txt"
            if pose_path not in pose_cache:
                pose_cache[pose_path] = load_poses(pose_path)
            timestamp = timestamp_for_pointcloud(pointcloud_path)
            transform = pose_cache[pose_path].get(timestamp)
            if transform is None:
                skipped += 1
                print(f"SKIP no pose for {pointcloud_path.relative_to(POINTCLOUD_ROOT)}")
                continue
            jobs.append((pointcloud_path, transform))
        except Exception as exc:
            failures.append((pointcloud_path, exc))

    if not jobs and not failures:
        raise FileNotFoundError("No point clouds have a matching pose in poses.txt.")

    print(
        f"Transforming {len(jobs)} point cloud(s); skipped without pose: {skipped}.",
        flush=True,
    )
    succeeded = 0
    transformed_paths = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_path = {
            executor.submit(process_pointcloud, pointcloud_path, transform, args.preview): pointcloud_path
            for pointcloud_path, transform in jobs
        }
        masks_written = 0
        masks_missing = 0
        for future in as_completed(future_to_path):
            pointcloud_path = future_to_path[future]
            output_path, count, mask_written, elapsed, error = future.result()
            if error is not None:
                failures.append((pointcloud_path, error))
                print(
                    f"ERROR {pointcloud_path.relative_to(POINTCLOUD_ROOT)}: "
                    f"{type(error).__name__}: {error} | {elapsed:.3f} s",
                    flush=True,
                )
                continue
            succeeded += 1
            transformed_paths.append(output_path)
            if args.preview:
                if mask_written:
                    masks_written += 1
                else:
                    masks_missing += 1
            print(
                f"OK {pointcloud_path.relative_to(POINTCLOUD_ROOT)}: "
                f"{count} points"
                f" | mask={'copied' if mask_written else 'missing' if args.preview else 'off'}"
                f" | {elapsed:.3f} s",
                flush=True,
            )

    merge_succeeded = 0
    merge_failed = 0
    merge_requested = args.merge is not None or args.source is not None
    if merge_requested and transformed_paths:
        groups: dict[Path, list[Path]] = {}
        for path in transformed_paths:
            relative = path.relative_to(GLOBAL_POINTCLOUD_ROOT)
            groups.setdefault(relative.parent, []).append(path)

        if args.source is not None:
            groups = {
                group: paths
                for group, paths in groups.items()
                if group.parts[0].casefold() == args.source.casefold()
            }

        selected_model = (args.merge or "all").casefold()
        if selected_model != "all":
            groups = {
                group: paths
                for group, paths in groups.items()
                if (
                    group.parts[1].casefold() == selected_model
                    if group.parts[0] in {"nde", "correction"} and len(group.parts) > 1
                    else group.parts[0].casefold() == selected_model
                )
            }
            if not groups:
                available = sorted({
                    group.parts[1] if group.parts[0] in {"nde", "correction"} else group.parts[0]
                    for path in transformed_paths
                    for group in [path.relative_to(GLOBAL_POINTCLOUD_ROOT).parent]
                })
                print(
                    f"No clouds matched merge selection "
                    f"(--merge {args.merge!r}, --source {args.source!r}). "
                    f"Available models: {', '.join(available)}",
                    flush=True,
                )
                merge_failed = 1

        for group, paths in sorted(groups.items(), key=lambda item: str(item[0])):
            merged_path = GLOBAL_POINTCLOUD_ROOT / group.parent / f"{group.name}.ply"
            try:
                point_count = merge_pointclouds(paths, merged_path, args.voxel_size)
                merge_succeeded += 1
                print(
                    f"MERGED {group}: {len(paths)} cloud(s), "
                    f"{point_count} points | voxel={args.voxel_size:.3f} m",
                    flush=True,
                )
            except Exception as exc:
                merge_failed += 1
                print(
                    f"MERGE ERROR {group}: {type(exc).__name__}: {exc}",
                    flush=True,
                )

    print("\nGlobal point cloud conversion finished")
    print(f"Processed successfully: {succeeded}")
    print(f"Failed: {len(failures)}")
    print(f"Skipped without pose: {skipped}")
    if args.preview:
        print(f"Validity masks copied: {masks_written}")
        print(f"Source masks missing: {masks_missing}")
    print(f"Results root: {GLOBAL_POINTCLOUD_ROOT}")
    if merge_requested:
        print(f"Merged groups: {merge_succeeded}")
        print(f"Merge failures: {merge_failed}")
        print(f"Merged results root: {GLOBAL_POINTCLOUD_ROOT}")
    return 1 if failures or merge_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
