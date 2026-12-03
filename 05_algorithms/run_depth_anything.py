from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

## python Project\05_algorithms\run_depth_anything.py --model vits --workers 2 --preview --frames 10 --start-frame 1

ALGORITHMS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ALGORITHMS_ROOT.parent
if str(ALGORITHMS_ROOT) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_ROOT))
from utilities.image_roi import largest_nonblack_roi

IMAGE_ROOT = PROJECT_ROOT / "01_dataset" / "01_images"
MODEL_ROOT = PROJECT_ROOT / "02_neural_models" / "depth_anything"
RESULTS_ROOT = PROJECT_ROOT / "04_results" / "nde"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
INPUT_SIZE = 518
MODEL_FILES = {
    "vits": "depth_anything_v2_vits_dynamic.onnx",
    "vitb": "depth_anything_v2_vitb_dynamic.onnx",
    "vitl": "depth_anything_v2_vitl_dynamic.onnx",
    "vits_indoor": "depth_anything_v2_vits_indoor_dynamic.onnx",
    "vitb_indoor": "depth_anything_v2_vitb_indoor_dynamic.onnx",
    "vitl_indoor": "depth_anything_v2_vitl_indoor_dynamic.onnx",
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def discover_left_images() -> list[Path]:
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_ROOT}")
    return sorted(
        path for path in IMAGE_ROOT.rglob("left_*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def preprocess_image(image_rgb: np.ndarray) -> np.ndarray:
    resized = cv2.resize(
        image_rgb,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_CUBIC,
    )
    image = resized.astype(np.float32) / 255.0
    image = (image - MEAN) / STD
    return np.transpose(image, (2, 0, 1))[None, ...].astype(np.float32)


def extract_depth_output(outputs: list[np.ndarray], output_names: list[str]) -> np.ndarray:
    candidates = [
        index for index, name in enumerate(output_names)
        if "depth" in name.lower() and "confidence" not in name.lower()
    ]
    if not candidates:
        candidates = [
            index for index, output in enumerate(outputs)
            if np.asarray(output).ndim >= 2
        ]
    if not candidates:
        raise RuntimeError(f"Could not identify a depth output among: {output_names}")

    depth = np.asarray(
        outputs[max(candidates, key=lambda index: np.asarray(outputs[index]).size)],
        dtype=np.float32,
    )
    while depth.ndim > 2:
        if depth.shape[0] == 1:
            depth = depth[0]
        elif depth.shape[-1] == 1:
            depth = depth[..., 0]
        else:
            raise RuntimeError(f"Unexpected Depth Anything output shape: {depth.shape}")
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


def output_directory_for(image_path: Path, model_name: str) -> Path:
    sequence = image_path.parent.relative_to(IMAGE_ROOT)
    return RESULTS_ROOT / f"depth_anything_v2_{model_name}" / sequence


def process_image(
    image_path: Path,
    session: ort.InferenceSession,
    model_name: str,
    save_preview: bool,
) -> dict:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Could not read source image: {image_path}")

    roi_rows, roi_cols = largest_nonblack_roi(image_bgr)
    row_start, row_end = roi_rows
    col_start, col_end = roi_cols
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_roi = image_rgb[row_start:row_end, col_start:col_end]
    onnx_input = preprocess_image(image_roi)

    input_meta = session.get_inputs()[0]
    if input_meta.type == "tensor(float16)":
        onnx_input = onnx_input.astype(np.float16)
    elif input_meta.type != "tensor(float)":
        raise TypeError(f"Unsupported model input type: {input_meta.type}")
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
    valid_depth = depth_map > 0
    if not np.any(valid_depth):
        raise ValueError("Depth Anything produced no positive finite depth values.")

    output_dir = output_directory_for(image_path, model_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem.removeprefix("left_")
    depth_path = output_dir / f"{stem}_depth.tif"
    if not cv2.imwrite(str(depth_path), depth_map):
        raise RuntimeError(f"Could not save depth map: {depth_path}")

    if save_preview:
        preview_path = output_dir / f"{stem}_depth_preview.png"
        if not cv2.imwrite(str(preview_path), create_depth_preview(depth_map)):
            raise RuntimeError(f"Could not save depth preview: {preview_path}")

    roi_area = (row_end - row_start) * (col_end - col_start)
    return {
        "roi_rows": roi_rows,
        "roi_cols": roi_cols,
        "valid_pixels": int(np.count_nonzero(valid_depth)),
        "valid_fraction_roi": float(np.count_nonzero(valid_depth) / roi_area),
        "depth_min": float(depth_map[valid_depth].min()),
        "depth_max": float(depth_map[valid_depth].max()),
        "depth_mean": float(depth_map[valid_depth].mean()),
    }


def process_image_timed(*args) -> tuple[dict | None, float, Exception | None]:
    started = perf_counter()
    try:
        return process_image(*args), perf_counter() - started, None
    except Exception as exc:
        return None, perf_counter() - started, exc


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Generate Depth Anything V2 depth maps from left images.")
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_FILES),
        default="vits",
        help="ONNX model variant (default: vits).",
    )
    parser.add_argument("--preview", action="store_true", help="Also save a color PNG preview.")
    parser.add_argument("--workers", type=int, default=1, help="Number of images processed concurrently.")
    parser.add_argument("--start-frame", type=int, default=1, help="1-based first sorted image.")
    parser.add_argument("--frames", type=int, default=None, help="Maximum number of images to process.")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.start_frame < 1:
        parser.error("--start-frame must be at least 1")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be at least 1")

    model_path = MODEL_ROOT / MODEL_FILES[args.model]
    if not model_path.is_file():
        raise FileNotFoundError(f"Depth Anything ONNX model not found: {model_path}")
    images = discover_left_images()
    if not images:
        raise FileNotFoundError(f"No left images found under: {IMAGE_ROOT}")
    total_images = len(images)
    start_index = args.start_frame - 1
    if start_index >= total_images:
        raise ValueError(f"Start frame {args.start_frame} exceeds {total_images} discovered images.")
    end_index = None if args.frames is None else start_index + args.frames
    images = images[start_index:end_index]

    session_options = ort.SessionOptions()
    if args.workers > 1:
        cv2.setNumThreads(1)
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
    providers = ort.get_available_providers()
    execution_providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in providers
        else ["CPUExecutionProvider"]
    )

    print(
        f"Processing {len(images)} image(s), starting at frame {args.start_frame} "
        f"from {total_images} discovered image(s).",
        flush=True,
    )
    print(f"Loading Depth Anything V2 ({args.model}): {model_path}", flush=True)
    print(
        "Depth Anything V2 produces relative-scale depth; use SGBM correction before "
        "treating the values as meters.",
        flush=True,
    )
    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=execution_providers,
    )
    input_meta = session.get_inputs()[0]
    print(f"ONNX providers: {session.get_providers()}", flush=True)
    print(f"ONNX input: {input_meta.name} {input_meta.shape} ({input_meta.type})", flush=True)
    print(
        f"ONNX outputs: {[(item.name, item.shape) for item in session.get_outputs()]}",
        flush=True,
    )

    succeeded = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_image = {
            executor.submit(
                process_image_timed,
                image_path,
                session,
                args.model,
                args.preview,
            ): (index, image_path)
            for index, image_path in enumerate(images, start=1)
        }
        for future in as_completed(future_to_image):
            index, image_path = future_to_image[future]
            frame_number = start_index + index
            print(
                f"[{index}/{len(images)}] Depth Anything V2 ({args.model}) frame "
                f"{frame_number}/{total_images}: {image_path.relative_to(IMAGE_ROOT)}",
                flush=True,
            )
            elapsed = float("nan")
            try:
                result, elapsed, error = future.result()
                if error is not None:
                    raise error
                succeeded += 1
                print(
                    f"  ROI rows={result['roi_rows']}, cols={result['roi_cols']}"
                    f" | valid={result['valid_pixels']} ({result['valid_fraction_roi']:.1%} ROI)"
                    f" | depth={result['depth_min']:.4f}..{result['depth_max']:.4f}"
                    f" | mean={result['depth_mean']:.4f}"
                    f" | time={elapsed:.3f} s/frame",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                print(
                    f"  ERROR | {type(exc).__name__}: {exc} | time={elapsed:.3f} s/frame",
                    flush=True,
                )

    print("\nDepth Anything V2 batch finished")
    print(f"Processed successfully: {succeeded}")
    print(f"Failed: {failed}")
    model_results_root = RESULTS_ROOT / f"depth_anything_v2_{args.model}"
    print(f"Results root: {model_results_root}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
