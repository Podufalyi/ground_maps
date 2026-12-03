from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

## python Project\05_algorithms\run_metric3d.py --model vit_small --workers 2 --preview --frames 10 --start-frame 1

ALGORITHMS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ALGORITHMS_ROOT.parent
if str(ALGORITHMS_ROOT) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_ROOT))
from utilities.image_roi import largest_nonblack_roi

IMAGE_ROOT = PROJECT_ROOT / "01_dataset" / "01_images"
CAMERA_PATH = PROJECT_ROOT / "01_dataset" / "03_camera_data_for_stereorectified_images.yaml"
MODEL_ROOT = PROJECT_ROOT / "02_neural_models" / "metric_3d"
RESULTS_ROOT = PROJECT_ROOT / "04_results" / "nde"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MODEL_FILES = {
    "vit_small": ("metric3d_vit_small.onnx", (616, 1064)),
    "vit_large": ("metric3d_vit_large.onnx", (616, 1064)),
    "convnext_large": ("metric3d_convnext_large.onnx", (544, 1216)),
}
RGB_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
RGB_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
CANONICAL_FOCAL_LENGTH = 1000.0
MAX_DEPTH_METERS = 300.0


def discover_left_images() -> list[Path]:
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_ROOT}")
    return sorted(
        path for path in IMAGE_ROOT.rglob("left_*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_camera_focal_length(path: Path) -> float:
    if not path.is_file():
        raise FileNotFoundError(f"Camera calibration not found: {path}")
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if ":" not in line:
                continue
            key, raw_value = line.split(":", 1)
            if key.strip() == "Camera1.fx":
                try:
                    focal_length = float(raw_value.strip())
                except ValueError as exc:
                    raise ValueError(f"Invalid Camera1.fx in {path}") from exc
                if focal_length <= 0:
                    raise ValueError(f"Camera1.fx must be positive in {path}")
                return focal_length
    raise ValueError(f"Camera calibration is missing Camera1.fx: {path}")


def preprocess_image(
    image_rgb: np.ndarray,
    input_size: tuple[int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int], float]:
    target_height, target_width = input_size
    height, width = image_rgb.shape[:2]
    scale = min(target_height / height, target_width / width)
    resized_width = max(1, int(width * scale))
    resized_height = max(1, int(height * scale))
    resized = cv2.resize(
        image_rgb,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )

    pad_height = target_height - resized_height
    pad_width = target_width - resized_width
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=RGB_MEAN.tolist(),
    )

    normalized = (padded.astype(np.float32) - RGB_MEAN) / RGB_STD
    onnx_input = np.transpose(normalized, (2, 0, 1))[None, ...].astype(np.float32)
    return onnx_input, (pad_top, pad_bottom, pad_left, pad_right), scale


def extract_depth_output(outputs: list[np.ndarray], output_names: list[str]) -> np.ndarray:
    candidates = [
        index for index, name in enumerate(output_names)
        if "depth" in name.lower()
        and "normal" not in name.lower()
        and "confidence" not in name.lower()
    ]
    if not candidates:
        raise RuntimeError(f"Could not identify predicted depth among ONNX outputs: {output_names}")

    index = max(candidates, key=lambda item: np.asarray(outputs[item]).size)
    depth = np.asarray(outputs[index], dtype=np.float32)
    while depth.ndim > 2:
        if depth.shape[0] == 1:
            depth = depth[0]
        elif depth.shape[-1] == 1:
            depth = depth[..., 0]
        else:
            raise RuntimeError(f"Unexpected Metric3D depth output shape: {depth.shape}")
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
    return RESULTS_ROOT / f"metric3d_{model_name}" / sequence


def process_image(
    image_path: Path,
    session: ort.InferenceSession,
    model_name: str,
    input_size: tuple[int, int],
    camera_focal_length: float,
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
    onnx_input, padding, resize_scale = preprocess_image(image_roi, input_size)

    input_meta = session.get_inputs()[0]
    if input_meta.type != "tensor(float)":
        raise TypeError(f"Unsupported Metric3D input type: {input_meta.type}")
    outputs = session.run(None, {input_meta.name: onnx_input})
    output_names = [output.name for output in session.get_outputs()]
    depth_padded = extract_depth_output(outputs, output_names)

    pad_top, pad_bottom, pad_left, pad_right = padding
    bottom = depth_padded.shape[0] - pad_bottom if pad_bottom else depth_padded.shape[0]
    right = depth_padded.shape[1] - pad_right if pad_right else depth_padded.shape[1]
    depth_resized = depth_padded[pad_top:bottom, pad_left:right]
    if depth_resized.size == 0:
        raise RuntimeError(
            f"Padding removed all predicted depth values: output={depth_padded.shape}, padding={padding}"
        )
    roi_height = row_end - row_start
    roi_width = col_end - col_start
    depth_roi_canonical = cv2.resize(
        depth_resized,
        (roi_width, roi_height),
        interpolation=cv2.INTER_LINEAR,
    )

    # Metric3D predicts depth in canonical-camera space; restore metric scale using calibrated fx.
    metric_scale = camera_focal_length * resize_scale / CANONICAL_FOCAL_LENGTH
    depth_roi = depth_roi_canonical * metric_scale
    depth_map = np.zeros(image_bgr.shape[:2], dtype=np.float32)
    depth_map[row_start:row_end, col_start:col_end] = np.clip(
        depth_roi,
        0.0,
        MAX_DEPTH_METERS,
    )
    valid = np.isfinite(depth_map) & (depth_map > 0)
    depth_map[~valid] = 0.0
    if not np.any(valid):
        raise ValueError("Metric3D produced no valid positive depth values.")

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

    roi_area = roi_height * roi_width
    valid_depth = depth_map[valid]
    return {
        "roi_rows": roi_rows,
        "roi_cols": roi_cols,
        "valid_pixels": int(valid_depth.size),
        "valid_fraction_roi": float(valid_depth.size / roi_area),
        "depth_min": float(valid_depth.min()),
        "depth_max": float(valid_depth.max()),
        "depth_mean": float(valid_depth.mean()),
        "metric_scale": metric_scale,
    }


def process_image_timed(*args) -> tuple[dict | None, float, Exception | None]:
    started = perf_counter()
    try:
        return process_image(*args), perf_counter() - started, None
    except Exception as exc:
        return None, perf_counter() - started, exc


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Generate metric depth maps with Metric3D ONNX models.")
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_FILES),
        default="vit_small",
        help="Metric3D model variant (default: vit_small).",
    )
    parser.add_argument("--preview", action="store_true", help="Also save a color PNG preview.")
    parser.add_argument("--workers", type=int, default=1, help="Number of images processed concurrently; maximum 2.")
    parser.add_argument("--start-frame", type=int, default=1, help="1-based first sorted image.")
    parser.add_argument("--frames", type=int, default=None, help="Maximum number of images to process.")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.workers > 2:
        parser.error("--workers must be 1 or 2")
    if args.start_frame < 1:
        parser.error("--start-frame must be at least 1")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be at least 1")

    model_file, input_size = MODEL_FILES[args.model]
    model_path = MODEL_ROOT / model_file
    if not model_path.is_file():
        raise FileNotFoundError(f"Metric3D ONNX model not found: {model_path}")
    camera_focal_length = load_camera_focal_length(CAMERA_PATH)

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
    available_providers = ort.get_available_providers()
    execution_providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available_providers
        else ["CPUExecutionProvider"]
    )

    print(
        f"Processing {len(images)} image(s), starting at frame {args.start_frame} "
        f"from {total_images} discovered image(s).",
        flush=True,
    )
    print(f"Loading Metric3D ({args.model}): {model_path}", flush=True)
    print(
        f"Camera fx={camera_focal_length:.6f} px; canonical focal="
        f"{CANONICAL_FOCAL_LENGTH:.1f} px; input size={input_size[0]}x{input_size[1]}.",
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
                input_size,
                camera_focal_length,
                args.preview,
            ): (index, image_path)
            for index, image_path in enumerate(images, start=1)
        }
        for future in as_completed(future_to_image):
            index, image_path = future_to_image[future]
            frame_number = start_index + index
            print(
                f"[{index}/{len(images)}] Metric3D ({args.model}) frame "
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
                    f" | depth={result['depth_min']:.3f}..{result['depth_max']:.3f} m"
                    f" | mean={result['depth_mean']:.3f} m"
                    f" | time={elapsed:.3f} s/frame",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                print(
                    f"  ERROR | {type(exc).__name__}: {exc} | time={elapsed:.3f} s/frame",
                    flush=True,
                )

    print("\nMetric3D batch finished")
    print(f"Processed successfully: {succeeded}")
    print(f"Failed: {failed}")
    model_results_root = RESULTS_ROOT / f"metric3d_{args.model}"
    print(f"Results root: {model_results_root}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
