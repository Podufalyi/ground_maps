from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

## python Project\05_algorithms\run_sgbm.py --workers 8 --preview

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = PROJECT_ROOT / "01_dataset" / "01_images"
RESULTS_ROOT = PROJECT_ROOT / "04_results" / "sgbm"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

MIN_DISPARITY = 0
NUM_DISPARITIES = 192
BLOCK_SIZE = 5
P1 = 8 * BLOCK_SIZE**2
P2 = 32 * BLOCK_SIZE**2
DISP12_MAX_DIFF = 1
UNIQUENESS_RATIO = 10
SPECKLE_WINDOW_SIZE = 100
SPECKLE_RANGE = 2
PRE_FILTER_CAP = 31
MODE = cv2.STEREO_SGBM_MODE_SGBM_3WAY
BLACK_THRESHOLD = 5
ROI_MIN_VALID_FRACTION = 0.5


def discover_stereo_pairs() -> list[tuple[Path, Path]]:
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_ROOT}")

    left_images = sorted(
        path for path in IMAGE_ROOT.rglob("left_*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    pairs = []
    missing_right = []

    for left_path in left_images:
        right_path = left_path.with_name("right_" + left_path.name[len("left_"):])
        if right_path.is_file():
            pairs.append((left_path, right_path))
        else:
            missing_right.append(left_path)

    print(f"Found {len(left_images)} left images and {len(pairs)} complete stereo pairs.")
    if missing_right:
        print(f"Skipped {len(missing_right)} left images without matching right images.")
    return pairs


def output_directory_for(left_path: Path) -> Path:
    sequence_relative = left_path.parent.relative_to(IMAGE_ROOT)
    return RESULTS_ROOT / sequence_relative


def detect_roi(left_gray: np.ndarray, right_gray: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    left_valid = left_gray > BLACK_THRESHOLD
    right_valid = right_gray > BLACK_THRESHOLD

    rows_valid = (
        (left_valid.mean(axis=1) >= ROI_MIN_VALID_FRACTION)
        & (right_valid.mean(axis=1) >= ROI_MIN_VALID_FRACTION)
    )
    cols_valid = (
        (left_valid.mean(axis=0) >= ROI_MIN_VALID_FRACTION)
        & (right_valid.mean(axis=0) >= ROI_MIN_VALID_FRACTION)
    )

    valid_rows = np.flatnonzero(rows_valid)
    valid_cols = np.flatnonzero(cols_valid)
    if valid_rows.size == 0 or valid_cols.size == 0:
        raise ValueError("Could not detect a shared non-black ROI in the stereo pair.")

    return (
        (int(valid_rows[0]), int(valid_rows[-1]) + 1),
        (int(valid_cols[0]), int(valid_cols[-1]) + 1),
    )


def make_matcher():
    return cv2.StereoSGBM_create(
        minDisparity=MIN_DISPARITY,
        numDisparities=NUM_DISPARITIES,
        blockSize=BLOCK_SIZE,
        P1=P1,
        P2=P2,
        disp12MaxDiff=DISP12_MAX_DIFF,
        uniquenessRatio=UNIQUENESS_RATIO,
        speckleWindowSize=SPECKLE_WINDOW_SIZE,
        speckleRange=SPECKLE_RANGE,
        preFilterCap=PRE_FILTER_CAP,
        mode=MODE,
    )


def calculate_disparity(left_gray: np.ndarray, right_gray: np.ndarray) -> np.ndarray:
    raw_disparity = make_matcher().compute(left_gray, right_gray)
    return raw_disparity.astype(np.float32) / 16.0


def create_roi_mask(
    shape: tuple[int, int],
    roi_rows: tuple[int, int],
    roi_cols: tuple[int, int],
) -> np.ndarray:
    height, width = shape
    row_start, row_end = roi_rows
    col_start, col_end = roi_cols
    roi_mask = np.zeros((height, width), dtype=bool)
    roi_mask[row_start:row_end, col_start:col_end] = True
    return roi_mask


def create_valid_mask(
    disparity: np.ndarray,
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    roi_mask: np.ndarray,
) -> np.ndarray:
    height, width = disparity.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    right_x = xx - disparity
    right_sample = cv2.remap(
        right_gray,
        right_x,
        yy,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return (
        np.isfinite(disparity)
        & (disparity > MIN_DISPARITY)
        & (disparity < MIN_DISPARITY + NUM_DISPARITIES)
        & (left_gray > BLACK_THRESHOLD)
        & (right_x >= 0)
        & (right_x < width)
        & (right_sample > BLACK_THRESHOLD)
        & roi_mask
    )


def create_disparity_preview(disparity: np.ndarray) -> np.ndarray:
    valid = np.isfinite(disparity) & (disparity > 0)
    if not np.any(valid):
        raise ValueError("Disparity map contains no valid values.")

    low, high = np.percentile(disparity[valid], [2, 98])
    if high <= low:
        high = low + 1e-6

    normalized = np.zeros(disparity.shape, dtype=np.uint8)
    normalized[valid] = (
        np.clip((disparity[valid] - low) / (high - low), 0.0, 1.0) * 255
    ).astype(np.uint8)
    preview_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    preview_bgr[~valid] = 0
    return preview_bgr


def process_pair(
    left_path: Path,
    right_path: Path,
    save_preview: bool,
) -> dict:
    left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise RuntimeError(f"Could not load stereo pair: {left_path.name}, {right_path.name}")
    if left.shape != right.shape:
        raise ValueError(f"Stereo image dimensions differ for {left_path}")

    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    roi_rows, roi_cols = detect_roi(left_gray, right_gray)
    roi_mask = create_roi_mask(left_gray.shape, roi_rows, roi_cols)

    disparity = calculate_disparity(left_gray, right_gray)
    valid = create_valid_mask(disparity, left_gray, right_gray, roi_mask)
    disparity[~valid] = 0.0

    output_dir = output_directory_for(left_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_stem = left_path.stem.removeprefix("left_")

    disparity_path = output_dir / f"{image_stem}_disparity.tif"
    if not cv2.imwrite(str(disparity_path), disparity):
        raise RuntimeError(f"Failed to save disparity map: {disparity_path}")

    preview_path = None
    if save_preview:
        preview_path = output_dir / f"{image_stem}_disparity_preview.png"
        if not cv2.imwrite(str(preview_path), create_disparity_preview(disparity)):
            raise RuntimeError(f"Failed to save disparity preview: {preview_path}")

    valid_disparity = disparity[valid]
    return {
        "roi_rows": roi_rows,
        "roi_cols": roi_cols,
        "valid_pixels": int(valid_disparity.size),
        "valid_fraction_roi": float(valid_disparity.size / np.count_nonzero(roi_mask)),
        "disparity_min_px": float(valid_disparity.min()),
        "disparity_max_px": float(valid_disparity.max()),
        "disparity_path": disparity_path,
        "preview_path": preview_path,
    }


def process_pair_timed(
    left_path: Path,
    right_path: Path,
    save_preview: bool,
) -> tuple[dict | None, float, Exception | None]:
    started = perf_counter()
    try:
        result = process_pair(left_path, right_path, save_preview)
        return result, perf_counter() - started, None
    except Exception as exc:
        return None, perf_counter() - started, exc


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Generate disparity maps from stereo image pairs using SGBM.")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Also save a color PNG preview next to each disparity TIFF.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of stereo pairs to process concurrently (default: 1).",
    )
    parser.add_argument("--start-frame", type=int, default=1, help="1-based first sorted stereo pair.")
    parser.add_argument("--frames", type=int, default=None, help="Maximum number of stereo pairs to process.")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.start_frame < 1:
        parser.error("--start-frame must be at least 1")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be at least 1")

    pairs = discover_stereo_pairs()
    if not pairs:
        raise FileNotFoundError(f"No complete stereo pairs found under: {IMAGE_ROOT}")
    total_pairs = len(pairs)
    start_index = args.start_frame - 1
    if start_index >= total_pairs:
        raise ValueError(f"Start frame {args.start_frame} exceeds {total_pairs} stereo pairs.")
    end_index = None if args.frames is None else start_index + args.frames
    pairs = pairs[start_index:end_index]
    print(f"Selected {len(pairs)} of {total_pairs} stereo pairs starting at frame {args.start_frame}.")

    if args.workers > 1:
        cv2.setNumThreads(1)

    succeeded = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_pair = {
            executor.submit(process_pair_timed, left, right, args.preview): (index, left)
            for index, (left, right) in enumerate(pairs, start=1)
        }
        for future in as_completed(future_to_pair):
            index, left_path = future_to_pair[future]
            relative_path = left_path.relative_to(IMAGE_ROOT)
            print(f"[{index}/{len(pairs)}] SGBM: {relative_path}")
            elapsed_seconds = float("nan")
            try:
                result, elapsed_seconds, error = future.result()
                if error is not None:
                    raise error
                succeeded += 1
                print(
                    f"  ROI rows={result['roi_rows']}, cols={result['roi_cols']}"
                    f" | valid={result['valid_pixels']} ({result['valid_fraction_roi']:.1%} ROI)"
                    f" | disparity={result['disparity_min_px']:.2f}.."
                    f"{result['disparity_max_px']:.2f} px"
                    f" | time={elapsed_seconds:.3f} s/frame"
                )
            except Exception as exc:
                failed += 1
                print(
                    f"  ERROR | {type(exc).__name__}: {exc}"
                    f" | time={elapsed_seconds:.3f} s/frame"
                )

    print("\nSGBM batch finished")
    print(f"Processed successfully: {succeeded}")
    print(f"Failed: {failed}")
    print(f"Results root: {RESULTS_ROOT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
