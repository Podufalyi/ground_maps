from argparse import ArgumentParser
import csv
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "01_dataset"
RESULTS_ROOT = PROJECT_ROOT / "04_results"
GT_ROOT = DATASET_ROOT / "03_students_room08_ground_truth_depth_maps"
CAMERA_PATH = DATASET_ROOT / "03_camera_data_for_stereorectified_images.yaml"
COMPARISON_ROOT = RESULTS_ROOT / "comparison"

SGBM_MAX_DISPARITY = 192.0
DISPARITY_MEDIAN_KERNEL = 5
DISPARITY_MEDIAN_TOLERANCE_PX = 2.0
PLOT_SAMPLE_PER_FRAME = 20_000
PLOT_BINS = 100
DISPLAY_PERCENTILE = 99.5

METHODS = ("nde_raw", "nde_corrected", "sgbm")
METRICS = (
    "common_coverage_pct",
    "mean_prediction_m",
    "mean_ground_truth_m",
    "mean_error_m",
    "mae_m",
    "rmse_m",
    "median_absolute_error_m",
    "error_std_m",
    "p95_absolute_error_m",
    "p99_absolute_error_m",
    "abs_rel",
)


def load_camera(path: Path) -> dict[str, float]:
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
    required = ("Camera1.fx", "Base")
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"Camera calibration is missing {missing}: {path}")
    if values["Camera1.fx"] <= 0 or values["Base"] <= 0:
        raise ValueError("Camera focal length and stereo baseline must be positive.")
    return {"fx": values["Camera1.fx"], "baseline": values["Base"]}


def load_depth_map(path: Path, label: str) -> np.ndarray:
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None or array.ndim != 2 or array.dtype != np.float32:
        raise ValueError(f"{label} must be a readable float32 single-channel TIFF: {path}")
    return array


def available_sequences(requested: str | None) -> list[Path]:
    if requested:
        sequence = GT_ROOT / requested
        if not sequence.is_dir():
            raise FileNotFoundError(f"Ground-truth sequence not found: {sequence}")
        return [sequence]
    if not GT_ROOT.is_dir():
        raise FileNotFoundError(f"Ground-truth folder not found: {GT_ROOT}")
    return sorted(path for path in GT_ROOT.iterdir() if path.is_dir())


def map_paths(sequence: str, stem: str, model: str) -> dict[str, Path]:
    return {
        "nde_raw": RESULTS_ROOT / "nde" / model / sequence / f"{stem}_depth.tif",
        "nde_corrected": RESULTS_ROOT / "correction" / model / sequence / f"{stem}_corrected_depth.tif",
        "sgbm": RESULTS_ROOT / "sgbm" / sequence / f"{stem}_disparity.tif",
    }


def find_complete_frames(sequence_dirs: list[Path], model: str) -> tuple[list[dict], int]:
    frames = []
    missing = 0
    for sequence_dir in sequence_dirs:
        sequence = sequence_dir.name
        for gt_path in sorted(sequence_dir.glob("*.tif")):
            paths = map_paths(sequence, gt_path.stem, model)
            if not all(path.is_file() for path in paths.values()):
                missing += 1
                continue
            frames.append({
                "sequence": sequence,
                "stem": gt_path.stem,
                "gt_path": gt_path,
                "prediction_paths": paths,
            })
    return frames, missing


def disparity_to_depth(disparity: np.ndarray, camera: dict[str, float]) -> np.ndarray:
    valid = (
        np.isfinite(disparity)
        & (disparity > 0)
        & (disparity < SGBM_MAX_DISPARITY)
    )
    filtered = np.where(valid, disparity, 0.0).astype(np.float32)
    local_median = cv2.medianBlur(filtered, DISPARITY_MEDIAN_KERNEL)
    tolerance = np.maximum(DISPARITY_MEDIAN_TOLERANCE_PX, local_median * 0.1)
    valid &= (local_median > 0) & (np.abs(filtered - local_median) <= tolerance)

    depth = np.zeros(disparity.shape, dtype=np.float32)
    depth[valid] = (camera["fx"] * camera["baseline"] / disparity[valid]).astype(np.float32)
    return depth


def calculate_statistics(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    common_mask: np.ndarray,
    gt_valid_count: int,
) -> tuple[dict[str, float | int], np.ndarray]:
    pred = prediction[common_mask].astype(np.float64)
    gt = ground_truth[common_mask].astype(np.float64)
    if not len(pred):
        raise ValueError("No common valid pixels for this frame.")

    error = pred - gt
    absolute_error = np.abs(error)
    stats = {
        "valid_pixels": int(len(pred)),
        "common_coverage_pct": float(len(pred) / gt_valid_count * 100.0),
        "mean_prediction_m": float(np.mean(pred)),
        "mean_ground_truth_m": float(np.mean(gt)),
        "mean_error_m": float(np.mean(error)),
        "mae_m": float(np.mean(absolute_error)),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "median_absolute_error_m": float(np.median(absolute_error)),
        "error_std_m": float(np.std(error)),
        "p95_absolute_error_m": float(np.percentile(absolute_error, 95)),
        "p99_absolute_error_m": float(np.percentile(absolute_error, 99)),
        "abs_rel": float(np.mean(absolute_error / gt)),
    }
    return stats, absolute_error


def select_plot_sample(values: np.ndarray) -> np.ndarray:
    if values.size <= PLOT_SAMPLE_PER_FRAME:
        return values
    ordered = np.sort(values)
    indices = np.linspace(0, ordered.size - 1, PLOT_SAMPLE_PER_FRAME, dtype=np.int64)
    return ordered[indices]


def save_error_plots(errors: dict[str, np.ndarray], output_dir: Path, model: str) -> float:
    reference_methods = [method for method in ("nde_raw", "nde_corrected") if method in errors]
    reference = np.concatenate([errors[method] for method in reference_methods])
    labels = {
        "nde_raw": f"{model} raw",
        "nde_corrected": f"{model} corrected",
        "sgbm": "SGBM",
    }
    display_max = float(np.percentile(reference, DISPLAY_PERCENTILE))
    if not np.isfinite(display_max) or display_max <= 0:
        display_max = 1e-6

    plt.figure(figsize=(10, 6))
    for method, values in errors.items():
        sorted_errors = np.sort(values)
        y = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
        plt.plot(sorted_errors, y, label=labels[method], linewidth=2)
    plt.title("Depth error ECDF (sampled; x-axis clipped to shared display range)")
    plt.xlabel("Absolute error [m]")
    plt.ylabel("Cumulative probability")
    plt.xlim(0, display_max)
    plt.ylim(0, 1.01)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "error_ecdf.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    for method, values in errors.items():
        plt.hist(values, bins=PLOT_BINS, range=(0, display_max), alpha=0.45, label=labels[method])
    plt.title("Depth error distribution (sampled; x-axis clipped to shared display range)")
    plt.xlabel("Absolute error [m]")
    plt.ylabel("Sample count")
    plt.xlim(0, display_max)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "error_histogram.png", dpi=150)
    plt.close()
    return display_max


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compare_all_models(args, camera: dict[str, float]) -> int:
    if not args.sequence:
        raise ValueError("--sequence is required with --all-models.")
    sequence_dir = GT_ROOT / args.sequence
    nde_root = RESULTS_ROOT / "nde"
    correction_root = RESULTS_ROOT / "correction"
    if not sequence_dir.is_dir():
        raise FileNotFoundError(f"Ground-truth sequence not found: {sequence_dir}")

    model_names = sorted(
        path.name
        for path in nde_root.iterdir()
        if path.is_dir()
        and (correction_root / path.name / args.sequence).is_dir()
        and (path / args.sequence).is_dir()
    )
    if not model_names:
        raise FileNotFoundError(f"No models have both raw and corrected maps for {args.sequence}.")
    metric_raw_models = [
        name for name in model_names if not name.casefold().startswith("depth_anything")
    ]
    relative_raw_models = [name for name in model_names if name not in metric_raw_models]
    if not metric_raw_models:
        raise ValueError("No raw models with metric depth scale are available for comparison.")

    frames = []
    missing_count = 0
    for gt_path in sorted(sequence_dir.glob("*.tif")):
        stem = gt_path.stem
        paths = {
            name: {
                "raw": nde_root / name / args.sequence / f"{stem}_depth.tif",
                "corrected": correction_root / name / args.sequence / f"{stem}_corrected_depth.tif",
            }
            for name in model_names
        }
        if all(path.is_file() for group in paths.values() for path in group.values()):
            frames.append({"stem": stem, "gt": gt_path, "paths": paths})
        else:
            missing_count += 1

    start_index = args.start_frame - 1
    end_index = None if args.frames is None else start_index + args.frames
    frames = frames[start_index:end_index]
    if not frames:
        raise ValueError("No complete frame is available for all selected models.")

    output_dir = args.output_dir or COMPARISON_ROOT / args.sequence
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_group = {"nde_raw": [], "nde_corrected": []}
    ecdf_errors = {
        "nde_raw": {name: [] for name in model_names},
        "nde_corrected": {name: [] for name in model_names},
    }

    for frame_index, frame in enumerate(frames, start=args.start_frame):
        gt = load_depth_map(frame["gt"], "Ground truth")
        gt_valid = np.isfinite(gt) & (gt > 0)
        gt_valid_count = int(np.count_nonzero(gt_valid))
        for group, group_models in (
            ("nde_raw", model_names),
            ("nde_corrected", model_names),
        ):
            predictions = {
                name: load_depth_map(frame["paths"][name]["raw" if group == "nde_raw" else "corrected"], name)
                for name in group_models
            }
            common_mask = gt_valid.copy()
            for prediction in predictions.values():
                if prediction.shape != gt.shape:
                    raise ValueError(
                        f"Depth shape mismatch in {frame['stem']}: {prediction.shape} vs {gt.shape}."
                    )
                common_mask &= np.isfinite(prediction) & (prediction > 0)
            if not np.any(common_mask):
                raise ValueError(f"No common valid pixels for {group} on frame {frame['stem']}.")

            for name, prediction in predictions.items():
                plot_prediction = prediction
                if group == "nde_raw" and name in relative_raw_models:
                    # Depth Anything is relative-scale; align its median depth to GT per frame
                    # so all four raw models can appear on the same error-in-metres ECDF.
                    scale = float(np.median(gt[common_mask]) / np.median(prediction[common_mask]))
                    plot_prediction = prediction * scale
                _, absolute_error = calculate_statistics(plot_prediction, gt, common_mask, gt_valid_count)
                ecdf_errors[group][name].append(select_plot_sample(absolute_error))

                if name in metric_raw_models or group == "nde_corrected":
                    stats, _ = calculate_statistics(prediction, gt, common_mask, gt_valid_count)
                    rows_by_group[group].append({
                        "frame_index": frame_index,
                        "sequence": args.sequence,
                        "timestamp": frame["stem"],
                        "model": name,
                        "common_coverage_pct": stats["common_coverage_pct"],
                        "mean_prediction_m": stats["mean_prediction_m"],
                        "mean_ground_truth_m": stats["mean_ground_truth_m"],
                        "mae_m": stats["mae_m"],
                        "rmse_m": stats["rmse_m"],
                        "abs_rel": stats["abs_rel"],
                        "metric_comparable": True,
                    })

        for name in relative_raw_models:
            rows_by_group["nde_raw"].append({
                "frame_index": frame_index,
                "sequence": args.sequence,
                "timestamp": frame["stem"],
                "model": name,
                "common_coverage_pct": "",
                "mean_prediction_m": "",
                "mean_ground_truth_m": "",
                "mae_m": "",
                "rmse_m": "",
                "abs_rel": "",
                "metric_comparable": False,
            })

    for group, rows in rows_by_group.items():
        comparable_models = metric_raw_models if group == "nde_raw" else model_names
        mean_rows = []
        for name in comparable_models:
            model_rows = [row for row in rows if row["model"] == name and row["metric_comparable"]]
            mean_rows.append({
                "model": name,
                "frames": len(model_rows),
                "metric_comparable": True,
                **{
                    metric: float(np.mean([row[metric] for row in model_rows]))
                    for metric in (
                        "common_coverage_pct", "mean_prediction_m", "mean_ground_truth_m",
                        "mae_m", "rmse_m", "abs_rel",
                    )
                },
            })
        for name in (relative_raw_models if group == "nde_raw" else ()):
            mean_rows.append({
                "model": name,
                "frames": len(frames),
                "common_coverage_pct": "",
                "mean_prediction_m": "",
                "mean_ground_truth_m": "",
                "mae_m": "",
                "rmse_m": "",
                "abs_rel": "",
                "metric_comparable": False,
            })

        names = [row["model"] for row in mean_rows if row.get("mae_m") != ""]
        means = [float(row["mae_m"]) for row in mean_rows if row.get("mae_m") != ""]
        deviations = [
            float(np.std([row["mae_m"] for row in rows if row["model"] == name]))
            for name in names
        ]
        plt.figure(figsize=(max(8, len(names) * 2), 5))
        plt.bar(names, means, yerr=deviations, capsize=4)
        plt.ylabel("Mean per-frame MAE [m]")
        plt.title(f"{group.replace('_', ' ').upper()} model errors")
        plt.xticks(rotation=20, ha="right")
        plt.grid(axis="y", alpha=0.3)
        if group == "nde_raw" and relative_raw_models:
            plt.gca().text(
                0.99,
                0.98,
                "Relative-scale raw maps excluded: " + ", ".join(relative_raw_models),
                transform=plt.gca().transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )
        plt.tight_layout()
        plt.savefig(output_dir / f"{group}_models_mae.png", dpi=150)
        plt.close()
        print(f"{group} mean-per-frame MAE:")
        for row in mean_rows:
            if row.get("mae_m") == "":
                print(f"  {row['model']}: relative scale, excluded from metric MAE")
            else:
                print(f"  {row['model']}: {float(row['mae_m']):.4f} m")

    for group, model_errors in ecdf_errors.items():
        label = "raw NDE (Depth Anything median-aligned per frame)" if group == "nde_raw" else "corrected NDE"
        merged_errors = {name: np.concatenate(samples) for name, samples in model_errors.items() if samples}
        display_max = float(np.percentile(np.concatenate(list(merged_errors.values())), DISPLAY_PERCENTILE))
        if not np.isfinite(display_max) or display_max <= 0:
            display_max = 1e-6
        plt.figure(figsize=(10, 6))
        for name, values in merged_errors.items():
            ordered = np.sort(values)
            cumulative = np.arange(1, len(ordered) + 1) / len(ordered)
            plt.plot(ordered, cumulative, label=name, linewidth=2)
        plt.title(f"Absolute depth error ECDF — {label}")
        plt.xlabel("Absolute error [m]")
        plt.ylabel("Cumulative probability")
        plt.xlim(0, display_max)
        plt.ylim(0, 1.01)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plot_path = output_dir / f"{group}_models_error_ecdf.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"{group} ECDF: {plot_path.name}")

    print(f"Frames compared: {len(frames)}; incomplete GT frames skipped: {missing_count}")
    print(f"Raw metric-scale models: {', '.join(metric_raw_models)}")
    if relative_raw_models:
        print(
            "Raw relative-scale models excluded from meter errors: "
            + ", ".join(relative_raw_models)
        )
    print(f"Corrected models compared: {', '.join(model_names)}")
    print(f"Comparison plots: {output_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(
        description="Compare processed depth maps with GT and report per-frame and mean metrics."
    )
    parser.add_argument("--sequence", help="Sequence folder name. Default: every GT sequence with complete maps.")
    parser.add_argument("--model", default="unidepth", help="NDE model folder, e.g. unidepth or depth_pro.")
    parser.add_argument("--start-frame", type=int, default=1, help="1-based start among complete matched frames.")
    parser.add_argument("--frames", type=int, default=None, help="Maximum number of complete frames to compare.")
    parser.add_argument("--output-dir", type=Path, help="Override the comparison output folder.")
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Compare all available NDE models separately from their corrected results.",
    )
    parser.add_argument(
        "--exclude-raw",
        action="store_true",
        help="Exclude raw NDE depth from metrics for relative-scale models such as Depth Anything.",
    )
    args = parser.parse_args(argv)
    if args.start_frame < 1:
        parser.error("--start-frame must be at least 1")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be at least 1")

    camera = load_camera(CAMERA_PATH)
    if args.all_models:
        return compare_all_models(args, camera)
    sequences = available_sequences(args.sequence)
    frames, missing_count = find_complete_frames(sequences, args.model)
    if not frames:
        raise FileNotFoundError(
            f"No frames have GT, raw/corrected {args.model} maps, and SGBM maps in the selected sequences."
        )
    start_index = args.start_frame - 1
    end_index = None if args.frames is None else start_index + args.frames
    frames = frames[start_index:end_index]
    if not frames:
        raise ValueError("--start-frame is beyond the available complete frames.")
    methods = tuple(method for method in METHODS if not (args.exclude_raw and method == "nde_raw"))

    if args.sequence:
        output_dir = args.output_dir or COMPARISON_ROOT / args.sequence / args.model
    else:
        output_dir = args.output_dir or COMPARISON_ROOT / f"all_sequences_{args.model}"
    output_dir.mkdir(parents=True, exist_ok=True)

    per_frame_rows = []
    mean_rows = []
    pooled_rows = []
    plot_errors = {method: [] for method in methods}
    pooled = {
        method: {"count": 0, "sum_error": 0.0, "sum_abs": 0.0, "sum_sq": 0.0, "sum_abs_rel": 0.0,
                 "sum_pred": 0.0, "sum_gt": 0.0}
        for method in methods
    }

    for frame_index, frame in enumerate(frames, start=args.start_frame):
        gt = load_depth_map(frame["gt_path"], "Ground truth")
        predictions = {}
        for method, path in frame["prediction_paths"].items():
            if args.exclude_raw and method == "nde_raw":
                continue
            loaded = load_depth_map(path, method)
            predictions[method] = disparity_to_depth(loaded, camera) if method == "sgbm" else loaded
            if predictions[method].shape != gt.shape:
                raise ValueError(
                    f"{method} shape {predictions[method].shape} does not match GT {gt.shape} "
                    f"for {frame['sequence']}/{frame['stem']}."
                )

        gt_valid = np.isfinite(gt) & (gt > 0)
        gt_valid_count = int(np.count_nonzero(gt_valid))
        valid_masks = {
            method: gt_valid & np.isfinite(prediction) & (prediction > 0)
            for method, prediction in predictions.items()
        }
        common_mask = gt_valid.copy()
        for mask in valid_masks.values():
            common_mask &= mask
        if not np.any(common_mask):
            print(f"SKIP no common valid pixels: {frame['sequence']}/{frame['stem']}")
            continue

        frame_stats = {}
        for method, prediction in predictions.items():
            stats, absolute_error = calculate_statistics(prediction, gt, common_mask, gt_valid_count)
            individual_coverage = float(np.count_nonzero(valid_masks[method]) / gt_valid_count * 100.0)
            frame_stats[method] = stats
            row = {
                "frame_index": frame_index,
                "sequence": frame["sequence"],
                "timestamp": frame["stem"],
                "model": args.model,
                "method": f"{args.model}_raw" if method == "nde_raw" else f"{args.model}_corrected" if method == "nde_corrected" else "sgbm",
                "individual_coverage_pct": individual_coverage,
                **stats,
            }
            per_frame_rows.append(row)

            # Keep a deterministic sample for plots; numeric summary metrics below use every pixel.
            plot_errors[method].append(select_plot_sample(absolute_error))
            item = pooled[method]
            pred_values = prediction[common_mask].astype(np.float64)
            gt_values = gt[common_mask].astype(np.float64)
            error = pred_values - gt_values
            count = len(error)
            item["count"] += count
            item["sum_error"] += float(np.sum(error))
            item["sum_abs"] += float(np.sum(np.abs(error)))
            item["sum_sq"] += float(np.sum(error**2))
            item["sum_abs_rel"] += float(np.sum(np.abs(error) / gt_values))
            item["sum_pred"] += float(np.sum(pred_values))
            item["sum_gt"] += float(np.sum(gt_values))

    if not per_frame_rows:
        raise RuntimeError("No frames could be evaluated.")

    evaluated_frames = sorted({(row["sequence"], row["timestamp"]) for row in per_frame_rows})
    for method in methods:
        # Per-frame CSV labels contain the selected model prefix.
        rows = [row for row in per_frame_rows if row["method"] == (f"{args.model}_raw" if method == "nde_raw" else f"{args.model}_corrected" if method == "nde_corrected" else "sgbm")]
        mean_rows.append({
            "model": args.model,
            "method": f"{args.model}_raw" if method == "nde_raw" else f"{args.model}_corrected" if method == "nde_corrected" else "sgbm",
            "frames": len(rows),
            **{metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS},
        })
        item = pooled[method]
        count = item["count"]
        sampled_errors = np.concatenate(plot_errors[method])
        pooled_rows.append({
            "model": args.model,
            "method": f"{args.model}_raw" if method == "nde_raw" else f"{args.model}_corrected" if method == "nde_corrected" else "sgbm",
            "frames": len(rows),
            "valid_pixels": count,
            "mean_individual_coverage_pct": float(np.mean([row["individual_coverage_pct"] for row in rows])),
            "mean_common_coverage_pct": float(np.mean([row["common_coverage_pct"] for row in rows])),
            "mean_prediction_m": item["sum_pred"] / count,
            "mean_ground_truth_m": item["sum_gt"] / count,
            "mean_error_m": item["sum_error"] / count,
            "mae_m": item["sum_abs"] / count,
            "rmse_m": float(np.sqrt(item["sum_sq"] / count)),
            "abs_rel": item["sum_abs_rel"] / count,
            "sampled_median_absolute_error_m": float(np.median(sampled_errors)),
            "sampled_p95_absolute_error_m": float(np.percentile(sampled_errors, 95)),
            "sampled_p99_absolute_error_m": float(np.percentile(sampled_errors, 99)),
            "plot_error_samples": len(sampled_errors),
        })

    per_frame_path = output_dir / "metrics_per_frame.csv"
    mean_path = output_dir / "metrics_mean_per_frame.csv"
    pooled_path = output_dir / "metrics_pooled_pixels.csv"
    write_csv(per_frame_path, list(per_frame_rows[0]), per_frame_rows)
    write_csv(mean_path, list(mean_rows[0]), mean_rows)
    write_csv(pooled_path, list(pooled_rows[0]), pooled_rows)
    display_max = save_error_plots(
        {method: np.concatenate(samples) for method, samples in plot_errors.items()},
        output_dir,
        args.model,
    )

    print(f"Frames compared: {len(evaluated_frames)}; skipped for missing maps: {missing_count}")
    print(f"Common valid pixels are used for all methods within each frame.")
    print(f"Plot display limit: {display_max:.4f} m (plots use a deterministic sample per frame).")
    for method, values in plot_errors.items():
        sample = np.concatenate(values)
        outside_pct = float(np.mean(sample > display_max) * 100.0)
        display_name = f"{args.model}_raw" if method == "nde_raw" else f"{args.model}_corrected" if method == "nde_corrected" else "sgbm"
        print(f"{display_name}: {outside_pct:.3f}% of plotted errors exceed the display limit; metrics use all pixels.")
    for row in mean_rows:
        print(
            f"{row['method']}: mean-per-frame depth={row['mean_prediction_m']:.4f} m "
            f"(GT {row['mean_ground_truth_m']:.4f} m), MAE={row['mae_m']:.4f} m, "
            f"RMSE={row['rmse_m']:.4f} m, AbsRel={row['abs_rel']:.4f}, "
            f"common coverage={row['common_coverage_pct']:.1f}%"
        )
    print(f"Summary output root: {output_dir}")
    print(f"Per-frame metrics: {per_frame_path.name}")
    print(f"Mean-per-frame metrics: {mean_path.name}")
    print(f"Pooled-pixel metrics: {pooled_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
