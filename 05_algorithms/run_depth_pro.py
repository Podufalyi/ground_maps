from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

## python Project\05_algorithms\run_depth_pro.py --workers 1 --preview --frames 10 --start-frame 1

ALGORITHMS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ALGORITHMS_ROOT.parent
if str(ALGORITHMS_ROOT) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_ROOT))
from utilities.image_roi import largest_nonblack_roi

IMAGE_ROOT = PROJECT_ROOT / "01_dataset" / "01_images"
MODEL_PATH = PROJECT_ROOT / "02_neural_models" / "depth_pro" / "model_fp16.onnx"
RESULTS_ROOT = PROJECT_ROOT / "04_results" / "nde" / "depth_pro"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
INPUT_SIZE = 1536


def discover_left_images() -> list[Path]:
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_ROOT}")

    return sorted(
        path for path in IMAGE_ROOT.rglob("left_*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def output_directory_for(image_path: Path) -> Path:
    sequence_relative = image_path.parent.relative_to(IMAGE_ROOT)
    return RESULTS_ROOT / sequence_relative


def preprocess_depth_pro(image_rgb: np.ndarray) -> np.ndarray:
    resized = cv2.resize(
        image_rgb,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )
    image = resized.astype(np.float32) / 255.0
    image = (image - 0.5) / 0.5
    image = np.transpose(image, (2, 0, 1))[None, ...]
    return image.astype(np.float32)


def extract_depth_output(outputs: list[np.ndarray], output_names: list[str]) -> np.ndarray:
    candidates = [
        (index, name.lower())
        for index, name in enumerate(output_names)
        if "depth" in name.lower() and "inverse" not in name.lower()
    ]
    if not candidates:
        candidates = [
            (index, name.lower())
            for index, name in enumerate(output_names)
            if "focal" not in name.lower() and "fov" not in name.lower()
            and np.asarray(outputs[index]).ndim >= 2
        ]
    if not candidates:
        raise RuntimeError(f"Could not identify a depth output among: {output_names}")

    output_index = max(candidates, key=lambda item: np.asarray(outputs[item[0]]).size)[0]
    depth = np.asarray(outputs[output_index], dtype=np.float32)
    while depth.ndim > 2:
        if depth.shape[0] == 1:
            depth = depth[0]
        elif depth.shape[-1] == 1:
            depth = depth[..., 0]
        else:
            raise RuntimeError(f"Unexpected Depth Pro output shape: {depth.shape}")
    if depth.ndim != 2:
        raise RuntimeError(f"Expected a 2D depth output, got shape {depth.shape}.")
    return depth


def create_depth_preview(depth_map: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth_map) & (depth_map > 0)
    if not np.any(valid):
        raise ValueError("Depth map contains no valid values.")

    low, high = np.percentile(depth_map[valid], [2, 98])
    if high <= low:
        high = low + 1e-6

    normalized = np.zeros(depth_map.shape, dtype=np.uint8)
    normalized[valid] = (
        np.clip((depth_map[valid] - low) / (high - low), 0.0, 1.0) * 255
    ).astype(np.uint8)
    preview = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    preview[~valid] = 0
    return preview


def process_image(
    image_path: Path,
    session: ort.InferenceSession,
    save_preview: bool,
) -> dict:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    roi_rows, roi_cols = largest_nonblack_roi(image_bgr)
    row_start, row_end = roi_rows
    col_start, col_end = roi_cols

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_roi = image_rgb[row_start:row_end, col_start:col_end]
    onnx_input = preprocess_depth_pro(image_roi)

    input_meta = session.get_inputs()[0]
    if input_meta.type == "tensor(float16)":
        onnx_input = onnx_input.astype(np.float16)
    elif input_meta.type != "tensor(float)":
        raise TypeError(f"Unsupported Depth Pro input type: {input_meta.type}")
    outputs = session.run(None, {input_meta.name: onnx_input})
    output_names = [output.name for output in session.get_outputs()]
    depth_result = extract_depth_output(outputs, output_names)

    depth_roi = cv2.resize(
        depth_result,
        (col_end - col_start, row_end - row_start),
        interpolation=cv2.INTER_LINEAR,
    )
    depth_map = np.zeros(image_bgr.shape[:2], dtype=np.float32)
    depth_map[row_start:row_end, col_start:col_end] = depth_roi
    depth_map[~np.isfinite(depth_map) | (depth_map <= 0)] = 0.0

    output_dir = output_directory_for(image_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_stem = image_path.stem.removeprefix("left_")

    depth_path = output_dir / f"{image_stem}_depth.tif"
    if not cv2.imwrite(str(depth_path), depth_map):
        raise RuntimeError(f"Failed to save depth map: {depth_path}")

    preview_path = None
    if save_preview:
        preview_path = output_dir / f"{image_stem}_depth_preview.png"
        if not cv2.imwrite(str(preview_path), create_depth_preview(depth_map)):
            raise RuntimeError(f"Failed to save preview: {preview_path}")

    valid_depth = depth_map[depth_map > 0]
    roi_area = (row_end - row_start) * (col_end - col_start)
    return {
        "roi_rows": roi_rows,
        "roi_cols": roi_cols,
        "valid_pixels": int(valid_depth.size),
        "valid_fraction_roi": float(valid_depth.size / roi_area),
        "depth_min_m": float(valid_depth.min()),
        "depth_max_m": float(valid_depth.max()),
        "depth_mean_m": float(valid_depth.mean()),
    }


def process_image_timed(
    image_path: Path,
    session: ort.InferenceSession,
    save_preview: bool,
) -> tuple[dict | None, float, Exception | None]:
    started = perf_counter()
    try:
        print(f"Starting Depth Pro inference: {image_path.name}", flush=True)
        result = process_image(image_path, session, save_preview)
        return result, perf_counter() - started, None
    except Exception as exc:
        return None, perf_counter() - started, exc


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Generate metric depth maps with Depth Pro.")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Also save a color PNG preview next to each depth TIFF.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of images to process concurrently (default: 1).",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=1,
        help="1-based index of the first sorted image to process (default: 1).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Maximum number of images to process from the start frame (default: all remaining).",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.start_frame < 1:
        parser.error("--start-frame must be at least 1")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be at least 1")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Depth Pro ONNX model not found: {MODEL_PATH}")

    images = discover_left_images()
    if not images:
        raise FileNotFoundError(f"No left images found under: {IMAGE_ROOT}")

    total_images = len(images)
    start_index = args.start_frame - 1
    if start_index >= total_images:
        raise ValueError(
            f"Start frame {args.start_frame} exceeds the number of discovered images ({total_images})."
        )
    end_index = None if args.frames is None else start_index + args.frames
    images = images[start_index:end_index]

    session_options = ort.SessionOptions()
    providers = ort.get_available_providers()
    execution_providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in providers
        else ["CPUExecutionProvider"]
    )
    if args.workers > 1:
        cv2.setNumThreads(1)
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1

    print(
        f"Processing {len(images)} image(s), starting at frame {args.start_frame} "
        f"from {total_images} discovered image(s).",
        flush=True,
    )
    print(f"Loading Depth Pro ONNX model: {MODEL_PATH}", flush=True)
    session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=session_options,
        providers=execution_providers,
    )
    print(f"ONNX providers: {session.get_providers()}", flush=True)
    print(f"ONNX input: {session.get_inputs()[0].name} {session.get_inputs()[0].shape}", flush=True)
    print(
        f"ONNX outputs: {[(item.name, item.shape) for item in session.get_outputs()]}",
        flush=True,
    )

    succeeded = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_image = {
            executor.submit(process_image_timed, image_path, session, args.preview): (index, image_path)
            for index, image_path in enumerate(images, start=1)
        }
        for future in as_completed(future_to_image):
            index, image_path = future_to_image[future]
            relative_path = image_path.relative_to(IMAGE_ROOT)
            frame_number = start_index + index
            print(
                f"[{index}/{len(images)}] Depth Pro frame "
                f"{frame_number}/{total_images}: {relative_path}",
                flush=True,
            )
            elapsed_seconds = float("nan")
            try:
                result, elapsed_seconds, error = future.result()
                if error is not None:
                    raise error
                succeeded += 1
                print(
                    f"  ROI rows={result['roi_rows']}, cols={result['roi_cols']}"
                    f" | valid={result['valid_pixels']} "
                    f"({result['valid_fraction_roi']:.1%} ROI)"
                    f" | mean depth={result['depth_mean_m']:.4f} m"
                    f" | time={elapsed_seconds:.3f} s/frame",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                print(
                    f"  ERROR | {type(exc).__name__}: {exc}"
                    f" | time={elapsed_seconds:.3f} s/frame",
                    flush=True,
                )

    print("\nDepth Pro batch finished")
    print(f"Processed successfully: {succeeded}")
    print(f"Failed: {failed}")
    print(f"Results root: {RESULTS_ROOT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
