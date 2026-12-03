from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import open3d as o3d

## python Project\05_algorithms\utilities\depth_to_pointcloud.py --image 1775563548_891492685 --workers 4

def find_project_root(script_path: Path) -> Path:
    for candidate in script_path.resolve().parents:
        if (candidate / "01_dataset").is_dir() and (candidate / "04_results").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not locate project root above the utility script: {script_path}"
    )


PROJECT_ROOT = find_project_root(Path(__file__))
IMAGE_ROOT = PROJECT_ROOT / "01_dataset" / "01_images"
CAMERA_PATH = PROJECT_ROOT / "01_dataset" / "03_camera_data_for_stereorectified_images.yaml"
RESULTS_ROOT = PROJECT_ROOT / "04_results"
NDE_ROOT = RESULTS_ROOT / "nde"
SGBM_ROOT = RESULTS_ROOT / "sgbm"
CORRECTION_ROOT = RESULTS_ROOT / "correction"
POINTCLOUD_ROOT = RESULTS_ROOT / "pointclouds"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SGBM_MAX_DISPARITY = 192
DISPARITY_MEDIAN_KERNEL = 5
DISPARITY_MEDIAN_TOLERANCE_PX = 2.0
OUTLIER_NEIGHBORS = 50
OUTLIER_STD_RATIO = 2.0


def discover_left_images() -> list[Path]:
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_ROOT}")
    return sorted(
        path for path in IMAGE_ROOT.rglob("left_*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def discover_models_with_maps(
    root: Path,
    images: list[Path],
    suffix: str,
) -> list[str]:
    if not root.is_dir():
        return []

    models = []
    for model_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        has_selected_map = False
        for image_path in images:
            sequence = image_path.parent.relative_to(IMAGE_ROOT)
            stem = image_path.stem.removeprefix("left_")
            if (model_dir / sequence / f"{stem}{suffix}").is_file():
                has_selected_map = True
                break
        if has_selected_map:
            models.append(model_dir.name)
    return models


def select_image(images: list[Path], query: str) -> Path:
    requested = Path(query).name.lower()
    requested_stem = Path(requested).stem
    requested_timestamp = requested_stem.removeprefix("left_")
    matches = [
        path for path in images
        if path.name.lower() == requested
        or path.stem.lower() == requested_stem
        or path.stem.lower().removeprefix("left_") == requested_timestamp
    ]
    if not matches:
        raise FileNotFoundError(f"No source image matches --image {query!r}.")
    if len(matches) > 1:
        match_list = ", ".join(str(path.relative_to(IMAGE_ROOT)) for path in matches)
        raise ValueError(f"Image name {query!r} is ambiguous; matches: {match_list}")
    return matches[0]


def load_camera_parameters(path: Path) -> dict[str, float | int]:
    if not path.is_file():
        raise FileNotFoundError(f"Camera file not found: {path}")

    values = {}
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            try:
                values[key.strip()] = float(value.strip())
            except ValueError:
                continue

    required = (
        "Camera.width", "Camera.height", "Camera1.fx", "Camera1.fy",
        "Camera1.cx", "Camera1.cy", "Base",
    )
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"Camera file is missing parameters {missing}: {path}")
    if any(values[key] <= 0 for key in ("Camera1.fx", "Camera1.fy", "Base")):
        raise ValueError("Focal lengths and stereo baseline must be positive.")

    return {
        "width": int(values["Camera.width"]),
        "height": int(values["Camera.height"]),
        "fx": values["Camera1.fx"],
        "fy": values["Camera1.fy"],
        "cx": values["Camera1.cx"],
        "cy": values["Camera1.cy"],
        "baseline": values["Base"],
    }


def load_float_map(path: Path, label: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    depth_map = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth_map is None or depth_map.ndim != 2:
        raise ValueError(f"{label} must be a readable single-channel TIFF: {path}")
    if depth_map.dtype != np.float32:
        raise TypeError(f"{label} must be float32, got {depth_map.dtype}: {path}")
    return depth_map


def disparity_to_depth(disparity: np.ndarray, camera: dict) -> np.ndarray:
    valid = np.isfinite(disparity) & (disparity > 0)
    depth = np.zeros(disparity.shape, dtype=np.float32)
    depth[valid] = (
        camera["fx"] * camera["baseline"] / disparity[valid]
    ).astype(np.float32)
    return depth


def filter_sgbm_disparity(disparity: np.ndarray) -> tuple[np.ndarray, int]:
    valid = (
        np.isfinite(disparity)
        & (disparity > 0)
        & (disparity < SGBM_MAX_DISPARITY)
    )
    filtered = np.where(valid, disparity, 0.0).astype(np.float32)
    local_median = cv2.medianBlur(filtered, DISPARITY_MEDIAN_KERNEL)
    tolerance = np.maximum(
        DISPARITY_MEDIAN_TOLERANCE_PX,
        local_median * 0.1,
    )
    consistent = valid & (local_median > 0) & (np.abs(filtered - local_median) <= tolerance)
    removed = int(np.count_nonzero(valid & ~consistent))
    filtered[~consistent] = 0.0
    return filtered, removed


def create_valid_mask(depth: np.ndarray, max_depth: float | None) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if max_depth is not None:
        valid &= depth <= max_depth
    return valid


def depth_to_pointcloud(
    depth: np.ndarray,
    image_rgb: np.ndarray,
    camera: dict,
    valid: np.ndarray,
) -> o3d.geometry.PointCloud:
    height, width = depth.shape
    if image_rgb.shape[:2] != (height, width):
        raise ValueError("Source image and depth map dimensions do not match.")

    u, v = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    z = depth[valid].astype(np.float64)
    x = (u[valid] - camera["cx"]) * z / camera["fx"]
    y = (v[valid] - camera["cy"]) * z / camera["fy"]
    points = np.column_stack((x, y, z))
    colors = image_rgb[valid].astype(np.float64) / 255.0

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


def remove_statistical_outliers(
    cloud: o3d.geometry.PointCloud,
    valid: np.ndarray,
) -> tuple[o3d.geometry.PointCloud, np.ndarray, int]:
    point_count = len(cloud.points)
    if point_count <= 2:
        return cloud, valid, 0

    neighbors = min(OUTLIER_NEIGHBORS, point_count - 1)
    filtered_cloud, inlier_indices = cloud.remove_statistical_outlier(
        nb_neighbors=neighbors,
        std_ratio=OUTLIER_STD_RATIO,
    )
    inlier_mask = np.zeros(point_count, dtype=bool)
    inlier_mask[np.asarray(inlier_indices, dtype=np.int64)] = True

    valid_flat = valid.ravel()
    valid_pixel_indices = np.flatnonzero(valid_flat)
    valid_flat[valid_pixel_indices[~inlier_mask]] = False
    return filtered_cloud, valid, point_count - int(np.count_nonzero(inlier_mask))


def output_directory_for(source_type: str, source_name: str, image_path: Path) -> Path:
    sequence = image_path.parent.relative_to(IMAGE_ROOT)
    if source_type == "sgbm":
        return POINTCLOUD_ROOT / "sgbm" / sequence
    return POINTCLOUD_ROOT / source_type / source_name / sequence


def process_map(
    image_path: Path,
    source_type: str,
    source_name: str,
    map_path: Path,
    is_disparity: bool,
    camera: dict,
    max_depth: float | None,
    save_mask: bool,
) -> dict:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Could not read source image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = image_bgr.shape[:2]
    expected_shape = (camera["height"], camera["width"])
    if (height, width) != expected_shape:
        raise ValueError(f"Source image size {(width, height)} does not match camera calibration {expected_shape[::-1]}.")

    depth = load_float_map(map_path, f"{source_type}/{source_name} map")
    if depth.shape != (height, width):
        raise ValueError(f"Depth map size {depth.shape[::-1]} does not match source image {(width, height)}.")
    disparity_outliers = 0
    if is_disparity:
        depth, disparity_outliers = filter_sgbm_disparity(depth)
        depth = disparity_to_depth(depth, camera)

    valid = create_valid_mask(depth, max_depth)
    initial_point_count = int(np.count_nonzero(valid))
    if initial_point_count == 0:
        raise ValueError("Map contains no valid depth pixels.")

    cloud = depth_to_pointcloud(depth, image_rgb, camera, valid)
    spatial_outliers = 0
    if is_disparity:
        cloud, valid, spatial_outliers = remove_statistical_outliers(cloud, valid)
    point_count = int(np.count_nonzero(valid))
    if point_count == 0:
        raise ValueError("Filtering removed all valid depth points.")
    sequence = image_path.parent.relative_to(IMAGE_ROOT)
    stem = image_path.stem.removeprefix("left_")
    output_dir = output_directory_for(source_type, source_name, image_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    cloud_path = output_dir / f"{stem}.ply"
    if not o3d.io.write_point_cloud(str(cloud_path), cloud, write_ascii=False):
        raise RuntimeError("Could not write point cloud.")

    if save_mask:
        mask_path = output_dir / f"{stem}_valid_mask.png"
        if not cv2.imwrite(str(mask_path), valid.astype(np.uint8) * 255):
            raise RuntimeError("Could not save validity mask.")
    points = np.asarray(cloud.points)
    values = depth[valid]
    return {
        "source": f"{source_type}/{source_name}",
        "sequence": str(sequence),
        "point_count": point_count,
        "disparity_outliers": disparity_outliers,
        "spatial_outliers": spatial_outliers,
        "removed_points": disparity_outliers + spatial_outliers,
        "coverage": point_count / (height * width),
        "depth_min": float(values.min()),
        "depth_max": float(values.max()),
        "depth_mean": float(values.mean()),
        "x_min": float(points[:, 0].min()),
        "x_max": float(points[:, 0].max()),
        "y_min": float(points[:, 1].min()),
        "y_max": float(points[:, 1].max()),
    }


def process_map_timed(*args) -> tuple[dict | None, float, Exception | None]:
    started = perf_counter()
    try:
        return process_map(*args), perf_counter() - started, None
    except Exception as exc:
        return None, perf_counter() - started, exc


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Convert project depth and disparity maps to colored point clouds.")
    parser.add_argument("--workers", type=int, default=1, help="Number of maps processed concurrently.")
    parser.add_argument("--start-frame", type=int, default=1, help="1-based first sorted source frame.")
    parser.add_argument("--frames", type=int, default=None, help="Maximum number of source frames to process.")
    parser.add_argument(
        "--image",
        "--image-name",
        dest="image_name",
        help="Process one image by filename or timestamp, e.g. left_1775563548_891492685.png or 1775563548_891492685.",
    )
    parser.add_argument("--max-depth", type=float, default=None, help="Optional maximum depth in meters.")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Also save a black-and-white validity mask for each point cloud.",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.start_frame < 1:
        parser.error("--start-frame must be at least 1")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be at least 1")
    if args.max_depth is not None and args.max_depth <= 0:
        parser.error("--max-depth must be positive")

    images = discover_left_images()
    if not images:
        raise FileNotFoundError(f"No left images found under: {IMAGE_ROOT}")
    total_images = len(images)
    if args.image_name:
        if args.start_frame != 1 or args.frames is not None:
            parser.error("--image cannot be combined with --start-frame or --frames")
        selected_image = select_image(images, args.image_name)
        frame_start = images.index(selected_image) + 1
        images = [selected_image]
    else:
        start_index = args.start_frame - 1
        if start_index >= total_images:
            raise ValueError(f"Start frame {args.start_frame} exceeds {total_images} source images.")
        end_index = None if args.frames is None else start_index + args.frames
        images = images[start_index:end_index]
        frame_start = start_index + 1
    camera = load_camera_parameters(CAMERA_PATH)

    nde_models = discover_models_with_maps(NDE_ROOT, images, "_depth.tif")
    correction_models = discover_models_with_maps(
        CORRECTION_ROOT,
        images,
        "_corrected_depth.tif",
    )
    jobs = []
    expected_maps = 0
    for frame_number, image_path in enumerate(images, start=frame_start):
        sequence = image_path.parent.relative_to(IMAGE_ROOT)
        stem = image_path.stem.removeprefix("left_")
        for model_name in nde_models:
            expected_maps += 1
            map_path = NDE_ROOT / model_name / sequence / f"{stem}_depth.tif"
            if map_path.is_file():
                jobs.append((frame_number, image_path, "nde", model_name, map_path, False))
        for model_name in correction_models:
            expected_maps += 1
            map_path = CORRECTION_ROOT / model_name / sequence / f"{stem}_corrected_depth.tif"
            if map_path.is_file():
                jobs.append((frame_number, image_path, "correction", model_name, map_path, False))
        expected_maps += 1
        disparity_path = SGBM_ROOT / sequence / f"{stem}_disparity.tif"
        if disparity_path.is_file():
            jobs.append((frame_number, image_path, "sgbm", "sgbm", disparity_path, True))

    if not jobs:
        raise FileNotFoundError("No matching NDE, correction, or SGBM maps found for the selected frames.")
    skipped = expected_maps - len(jobs)

    if args.workers > 1:
        cv2.setNumThreads(1)
    print(
        f"Processing {len(jobs)} map(s) from {len(images)} frame(s); "
        f"skipped maps: {skipped}.",
        flush=True,
    )

    succeeded = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_job = {
            executor.submit(
                process_map_timed,
                image_path,
                source_type,
                source_name,
                map_path,
                is_disparity,
                camera,
                args.max_depth,
                args.preview,
            ): (index, frame_number, image_path, source_type, source_name)
            for index, (frame_number, image_path, source_type, source_name, map_path, is_disparity)
            in enumerate(jobs, start=1)
        }
        for future in as_completed(future_to_job):
            index, frame_number, image_path, source_type, source_name = future_to_job[future]
            print(
                f"[{index}/{len(jobs)}] {source_type}/{source_name}, "
                f"frame {frame_number}/{total_images}: {image_path.relative_to(IMAGE_ROOT)}",
                flush=True,
            )
            elapsed = float("nan")
            try:
                result, elapsed, error = future.result()
                if error is not None:
                    raise error
                succeeded += 1
                print(
                    f"  points={result['point_count']} ({result['coverage']:.1%})"
                    f" | depth={result['depth_min']:.3f}..{result['depth_max']:.3f} m"
                    f" | removed={result['removed_points']}"
                    f" | time={elapsed:.3f} s/map",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                print(
                    f"  ERROR | {type(exc).__name__}: {exc}"
                    f" | time={elapsed:.3f} s/map",
                    flush=True,
                )

    print("\nPoint cloud generation finished")
    print(f"Processed successfully: {succeeded}")
    print(f"Failed: {failed}")
    print(f"Skipped missing map files: {skipped}")
    print(f"Results root: {POINTCLOUD_ROOT}")
    print(f"NDE clouds: {POINTCLOUD_ROOT / 'nde'}")
    print(f"Correction clouds: {POINTCLOUD_ROOT / 'correction'}")
    print(f"SGBM clouds: {POINTCLOUD_ROOT / 'sgbm'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
