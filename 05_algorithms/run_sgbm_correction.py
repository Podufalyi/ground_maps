from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ALGORITHMS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ALGORITHMS_ROOT.parent
if str(ALGORITHMS_ROOT) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_ROOT))
from utilities.image_roi import largest_nonblack_roi

## python Project\05_algorithms\run_sgbm_correction.py --workers 8 --preview --frames 10 --start-frame 1 --model depth_pro
IMAGE_ROOT = PROJECT_ROOT / "01_dataset" / "01_images"
CAMERA_PATH = PROJECT_ROOT / "01_dataset" / "03_camera_data_for_stereorectified_images.yaml"
RESULTS_ROOT = PROJECT_ROOT / "04_results"
NDE_ROOT = RESULTS_ROOT / "nde"
SGBM_ROOT = RESULTS_ROOT / "sgbm"
CORRECTION_ROOT = RESULTS_ROOT / "correction"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def discover_left_images() -> list[Path]:
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_ROOT}")
    return sorted(
        path for path in IMAGE_ROOT.rglob("left_*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_camera_parameters(path: Path) -> dict[str, float]:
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

    if "Camera1.fx" not in values or "Base" not in values:
        raise ValueError(f"Camera file must define Camera1.fx and Base: {path}")
    if values["Camera1.fx"] <= 0 or values["Base"] <= 0:
        raise ValueError("Camera focal length and stereo baseline must be positive.")
    return {"fx": values["Camera1.fx"], "baseline": values["Base"]}


def load_float_map(path: Path, label: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None or array.ndim != 2:
        raise ValueError(f"Could not read {label} as a single-channel map: {path}")
    if array.dtype != np.float32:
        raise TypeError(f"{label} must be float32, got {array.dtype}: {path}")
    return array


def disparity_to_depth(disparity: np.ndarray, camera: dict[str, float]) -> np.ndarray:
    valid = np.isfinite(disparity) & (disparity > 0)
    depth = np.zeros_like(disparity, dtype=np.float32)
    depth[valid] = (
        camera["fx"] * camera["baseline"] / disparity[valid]
    ).astype(np.float32)
    return depth


def valid_depth(depth: np.ndarray) -> np.ndarray:
    return np.isfinite(depth) & (depth > 0)


def fit_linear_reference(
    nde: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | int]:
    source = nde[mask].astype(np.float64)
    target = reference[mask].astype(np.float64)
    if source.size < 2:
        raise ValueError("Not enough common valid pixels for linear correction.")

    slope, intercept = np.polyfit(source, target, 1)
    residual = slope * source + intercept - target
    total_variance = np.sum((target - np.mean(target)) ** 2)
    r_squared = (
        1.0 - np.sum(residual**2) / total_variance
        if total_variance > 0
        else float("nan")
    )
    absolute_error = np.abs(residual)
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "calibration_mae_vs_sgbm_m": float(np.mean(absolute_error)),
        "calibration_rmse_vs_sgbm_m": float(np.sqrt(np.mean(residual**2))),
        "calibration_median_ae_vs_sgbm_m": float(np.median(absolute_error)),
        "samples": int(source.size),
    }


def create_depth_preview(depth: np.ndarray) -> np.ndarray:
    valid = valid_depth(depth)
    if not np.any(valid):
        raise ValueError("Corrected depth map contains no valid values.")

    low, high = np.percentile(depth[valid], [2, 98])
    if high <= low:
        high = low + 1e-6
    normalized = np.zeros(depth.shape, dtype=np.uint8)
    normalized[valid] = (
        np.clip((depth[valid] - low) / (high - low), 0.0, 1.0) * 255
    ).astype(np.uint8)
    preview = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    preview[~valid] = 0
    return preview


def output_directory_for(image_path: Path, model_name: str) -> Path:
    sequence = image_path.parent.relative_to(IMAGE_ROOT)
    return CORRECTION_ROOT / model_name / sequence


def process_image(
    image_path: Path,
    model_name: str,
    camera: dict[str, float],
    save_preview: bool,
) -> dict:
    sequence = image_path.parent.relative_to(IMAGE_ROOT)
    stem = image_path.stem.removeprefix("left_")
    nde_path = NDE_ROOT / model_name / sequence / f"{stem}_depth.tif"
    disparity_path = SGBM_ROOT / sequence / f"{stem}_disparity.tif"

    nde = load_float_map(nde_path, f"{model_name} depth")
    disparity = load_float_map(disparity_path, "SGBM disparity")
    if nde.shape != disparity.shape:
        raise ValueError("NDE depth and SGBM disparity maps have different dimensions.")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read source image: {image_path}")
    if image.shape[:2] != nde.shape:
        raise ValueError("Source image and depth maps have different dimensions.")

    roi_rows, roi_cols = largest_nonblack_roi(image)
    row_start, row_end = roi_rows
    col_start, col_end = roi_cols
    roi_mask = np.zeros(nde.shape, dtype=bool)
    roi_mask[row_start:row_end, col_start:col_end] = True

    sgbm_depth = disparity_to_depth(disparity, camera)
    nde_valid = valid_depth(nde) & roi_mask
    sgbm_valid = valid_depth(sgbm_depth) & roi_mask
    calibration_mask = nde_valid & sgbm_valid
    fit = fit_linear_reference(nde, sgbm_depth, calibration_mask)

    corrected = np.zeros_like(nde, dtype=np.float32)
    corrected[nde_valid] = (
        fit["slope"] * nde[nde_valid].astype(np.float64) + fit["intercept"]
    ).astype(np.float32)
    corrected[~np.isfinite(corrected) | (corrected <= 0)] = 0.0
    corrected_valid = valid_depth(corrected)
    if not np.any(corrected_valid):
        raise RuntimeError("Correction produced no positive finite depth values.")

    output_dir = output_directory_for(image_path, model_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    corrected_path = output_dir / f"{stem}_corrected_depth.tif"
    if not cv2.imwrite(str(corrected_path), corrected):
        raise RuntimeError("Could not save corrected depth map.")

    if save_preview:
        preview_path = output_dir / f"{stem}_corrected_depth_preview.png"
        if not cv2.imwrite(str(preview_path), create_depth_preview(corrected)):
            raise RuntimeError("Could not save corrected depth preview.")

    parameters = {
        "image_stem": stem,
        "sequence": str(sequence),
        "source_nde": model_name,
        "reference": "SGBM",
        "depth_unit": "meters",
        "calibration_mask": (
            "NDE valid AND positive SGBM disparity AND shared largest non-black ROI"
        ),
        "roi": {
            "method": "largest_nonblack_roi",
            "row_start": row_start,
            "row_end_exclusive": row_end,
            "col_start": col_start,
            "col_end_exclusive": col_end,
        },
        "fit": {
            "method": "ordinary_least_squares",
            "equation": "D_corrected = slope * D_NDE + intercept",
            **fit,
        },
        "pixel_counts": {
            "nde_valid": int(np.count_nonzero(nde_valid)),
            "sgbm_valid": int(np.count_nonzero(sgbm_valid)),
            "calibration_pixels": int(np.count_nonzero(calibration_mask)),
            "corrected_valid": int(np.count_nonzero(corrected_valid)),
        },
        "corrected_depth_range_m": [
            float(corrected[corrected_valid].min()),
            float(corrected[corrected_valid].max()),
        ],
    }
    parameters_path = output_dir / f"{stem}_correction_parameters.json"
    with open(parameters_path, "w", encoding="utf-8") as file:
        json.dump(parameters, file, indent=2, ensure_ascii=False)

    return {
        "slope": fit["slope"],
        "intercept": fit["intercept"],
        "calibration_pixels": fit["samples"],
        "calibration_mae_m": fit["calibration_mae_vs_sgbm_m"],
        "corrected_mean_m": float(corrected[corrected_valid].mean()),
    }


def process_image_timed(
    image_path: Path,
    model_name: str,
    camera: dict[str, float],
    save_preview: bool,
) -> tuple[dict | None, float, Exception | None]:
    started = perf_counter()
    try:
        result = process_image(image_path, model_name, camera, save_preview)
        return result, perf_counter() - started, None
    except Exception as exc:
        return None, perf_counter() - started, exc


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Correct available NDE depth maps using SGBM stereo depth.")
    parser.add_argument(
        "--model",
        default=None,
        help="Optionally limit processing to one detected model; default: all model folders under NDE.",
    )
    parser.add_argument("--preview", action="store_true", help="Also save corrected depth previews.")
    parser.add_argument("--workers", type=int, default=1, help="Images processed concurrently.")
    parser.add_argument("--start-frame", type=int, default=1, help="1-based first sorted frame.")
    parser.add_argument("--frames", type=int, default=None, help="Maximum number of frames to process.")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.start_frame < 1:
        parser.error("--start-frame must be at least 1")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be at least 1")

    if not NDE_ROOT.is_dir():
        raise FileNotFoundError(f"NDE results folder not found: {NDE_ROOT}")
    model_names = sorted(path.name for path in NDE_ROOT.iterdir() if path.is_dir())
    if args.model is not None:
        if args.model not in model_names:
            raise FileNotFoundError(f"NDE model folder not found: {NDE_ROOT / args.model}")
        model_names = [args.model]
    if not model_names:
        raise FileNotFoundError(f"No model folders found under: {NDE_ROOT}")

    images = discover_left_images()
    if not images:
        raise FileNotFoundError(f"No left images found under: {IMAGE_ROOT}")
    total_images = len(images)
    start_index = args.start_frame - 1
    if start_index >= total_images:
        raise ValueError(
            f"Start frame {args.start_frame} exceeds the number of images ({total_images})."
        )
    end_index = None if args.frames is None else start_index + args.frames
    images = images[start_index:end_index]
    camera = load_camera_parameters(CAMERA_PATH)

    jobs = []
    skipped_by_model = {name: 0 for name in model_names}
    for model_name in model_names:
        for frame_number, image_path in enumerate(images, start=start_index + 1):
            sequence = image_path.parent.relative_to(IMAGE_ROOT)
            stem = image_path.stem.removeprefix("left_")
            nde_path = NDE_ROOT / model_name / sequence / f"{stem}_depth.tif"
            disparity_path = SGBM_ROOT / sequence / f"{stem}_disparity.tif"
            if nde_path.is_file() and disparity_path.is_file():
                jobs.append((model_name, image_path, frame_number))
            else:
                skipped_by_model[model_name] += 1

    if not jobs:
        raise FileNotFoundError(
            "No matching NDE depth and SGBM disparity maps found for the selected frames."
        )

    if args.workers > 1:
        cv2.setNumThreads(1)
    print(
        f"Correcting {len(jobs)} model/frame pair(s) across {len(model_names)} model(s), "
        f"starting at frame {args.start_frame} of {total_images}.",
        flush=True,
    )

    succeeded_by_model = {name: 0 for name in model_names}
    failed_by_model = {name: 0 for name in model_names}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_image = {
            executor.submit(
                process_image_timed,
                image_path,
                model_name,
                camera,
                args.preview,
            ): (index, model_name, image_path, frame_number)
            for index, (model_name, image_path, frame_number) in enumerate(jobs, start=1)
        }
        for future in as_completed(future_to_image):
            index, model_name, image_path, frame_number = future_to_image[future]
            print(
                f"[{index}/{len(jobs)}] Correction {model_name}, frame "
                f"{frame_number}/{total_images}: {image_path.relative_to(IMAGE_ROOT)}",
                flush=True,
            )
            elapsed_seconds = float("nan")
            try:
                result, elapsed_seconds, error = future.result()
                if error is not None:
                    raise error
                succeeded_by_model[model_name] += 1
                print(
                    f"  fit={result['slope']:.6f} * D_NDE + ({result['intercept']:.6f})"
                    f" | samples={result['calibration_pixels']}"
                    f" | MAE={result['calibration_mae_m']:.4f} m"
                    f" | corrected mean={result['corrected_mean_m']:.4f} m"
                    f" | time={elapsed_seconds:.3f} s/frame"
                )
            except Exception as exc:
                failed_by_model[model_name] += 1
                print(
                    f"  ERROR | {type(exc).__name__}: {exc}"
                    f" | time={elapsed_seconds:.3f} s/frame"
                )

    print("\nSGBM correction finished")
    for model_name in model_names:
        print(
            f"{model_name}: succeeded={succeeded_by_model[model_name]}, "
            f"failed={failed_by_model[model_name]}, "
            f"skipped={skipped_by_model[model_name]}"
        )
    succeeded = sum(succeeded_by_model.values())
    failed = sum(failed_by_model.values())
    skipped = sum(skipped_by_model.values())
    print(f"Total: succeeded={succeeded}, failed={failed}, skipped={skipped}")
    print(f"Results root: {CORRECTION_ROOT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
