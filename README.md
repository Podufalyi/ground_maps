# Stereo depth and 3D reconstruction

This project compares monocular neural depth estimation (NDE) with stereo depth from SGBM. It can calibrate NDE maps against SGBM, convert depth maps into point clouds, transform clouds into the world coordinate system using camera poses, and evaluate results against ground-truth (GT) depth maps.

## Project layout

| Path | Contents |
|---|---|
| `01_dataset/01_images/<sequence>/` | Rectified stereo images named `left_*` and `right_*` |
| `01_dataset/03_camera_data_for_stereorectified_images.yaml` | Stereo camera intrinsics and baseline |
| `01_dataset/01_images/<sequence>/poses.txt` | Timestamped camera poses used for global coordinates |
| `01_dataset/02_transformations_to_ground_truth/<sequence>/<timestamp>.txt` | GT alignment transforms |
| `01_dataset/03_students_room08_ground_truth_depth_maps/<sequence>/` | GT depth maps |
| `02_neural_models/` | ONNX model files used by the NDE runners |
| `03_docs/` | Project specification and workflow documentation |
| `04_results/` | Generated depth maps, point clouds, and comparisons |
| `05_algorithms/` | Model runners and processing utilities |

The scripts discover input sequences and write results under `04_results/`, grouped by result type, model, and sequence. Depth and disparity TIFFs contain numeric data; PNG previews are for visualization only.

## Setup

Run commands from this directory (`Project/`). Use Python 3 and install the libraries required by the scripts:

```bash
python -m pip install numpy opencv-python onnxruntime open3d matplotlib
```

Make sure the dataset, camera calibration, `poses.txt`, GT maps, and required ONNX files are present in the paths above. For example, the runners expect UniDepth at `02_neural_models/uni_depth/unidepthv2.onnx` and DepthPro at `02_neural_models/depth_pro/model_fp16.onnx`.

## Processing workflow

### 1. Generate depth maps

All NDE runners process the left images. `--workers`, `--start-frame`, and `--frames` select concurrency and the sorted input range. `--preview` additionally writes a PNG visualization.

```bash
python 05_algorithms/run_unidepth.py --workers 2 --preview --start-frame 1 --frames 10
python 05_algorithms/run_depth_pro.py --workers 1 --preview --start-frame 1 --frames 10
python 05_algorithms/run_depth_anything.py --model vits --workers 2 --preview --start-frame 1 --frames 10
python 05_algorithms/run_metric3d.py --model vit_small --workers 2 --preview --start-frame 1 --frames 10
```

`run_depth_anything.py --model` supports `vits`, `vitb`, `vitl`, `vits_indoor`, `vitb_indoor`, and `vitl_indoor`. `run_metric3d.py --model` supports `vit_small`, `vit_large`, and `convnext_large`; Metric3D limits `--workers` to 1 or 2. Depth Anything has relative depth scale before calibration; do not treat its raw values as metric depth.

Generate stereo disparity maps with:

```bash
python 05_algorithms/run_sgbm.py --workers 2 --preview --start-frame 1 --frames 10
```

`run_sgbm.py` requires matching `left_*` and `right_*` images and writes disparity TIFFs. The correction and point-cloud utilities convert disparity to depth using the camera focal length and stereo baseline.

### 2. Correct NDE maps with SGBM

```bash
# Process every model found under 04_results/nde
python 05_algorithms/run_sgbm_correction.py --workers 2 --preview --start-frame 1 --frames 10

# Or process one model only
python 05_algorithms/run_sgbm_correction.py --model unidepth --workers 2 --preview --frames 10
```

The correction runner fits a linear mapping between each NDE map and the corresponding SGBM depth over the shared valid ROI. Correction is model-dependent; compare corrected and raw results before using corrected maps downstream.

### 3. Generate and transform point clouds

```bash
# Generate clouds for all available NDE, corrected, and SGBM maps
python 05_algorithms/utilities/depth_to_pointcloud.py --workers 2 --frames 10 --preview

# Optionally select one source frame by timestamp or filename
python 05_algorithms/utilities/depth_to_pointcloud.py --image 1775563548_891492685 --preview

# Transform all frame clouds to global coordinates using the sequence poses.txt
python 05_algorithms/utilities/pointcloud_to_global.py --workers 2

# Transform one frame only
python 05_algorithms/utilities/pointcloud_to_global.py --image 1775563548_891492685

# Merge the corrected UniDepth clouds for each sequence
python 05_algorithms/utilities/pointcloud_to_global.py --merge unidepth --source correction --workers 2 --voxel-size 0.02
```

`depth_to_pointcloud.py` also accepts `--max-depth METERS` to discard farther points. Its `--preview` flag writes a black-and-white validity mask. For `pointcloud_to_global.py`, `--merge MODEL` selects a model (for example `unidepth`, `depth_pro`, or `sgbm`); `--source` can be `nde`, `correction`, or `sgbm`. `--voxel-size` controls voxel downsampling in meters. Bare `--merge` merges all discovered groups, so prefer an explicit model and source for comparable outputs.

### 4. Compare depth maps and evaluate against GT

Compare every available model for one sequence. This writes raw and corrected MAE bar charts and ECDF plots directly into `04_results/comparison/<sequence>/`:

```bash
python 05_algorithms/utilities/compare_depth_maps.py --all-models --sequence 2026_04_07-14_05_46 --start-frame 1 --frames 10
```

The all-model mode requires complete raw and corrected maps for every selected frame and produces plots only. Raw Depth Anything is omitted from the raw metric-MAE chart because its scale is relative. Its raw curve in the ECDF is median-scale-aligned per frame and should be interpreted accordingly.

Compare raw/corrected maps and SGBM for a single model, with per-frame metric CSVs and plots:

```bash
python 05_algorithms/utilities/compare_depth_maps.py --sequence 2026_04_07-14_05_46 --model unidepth --start-frame 1 --frames 10
```

Evaluate depth and projected point-cloud errors against GT. This evaluator supports at most 20 frames per run; use `--exclude-raw` for relative-scale NDE models such as raw Depth Anything.

```bash
python 05_algorithms/utilities/evaluate_depth_against_ground_truth.py --sequence 2026_04_07-14_05_46 --model unidepth --start-frame 1 --frames 10
python 05_algorithms/utilities/evaluate_depth_against_ground_truth.py --sequence 2026_04_07-14_05_46 --model depth_anything_v2_vits --exclude-raw --frames 10
```

This evaluator reports pixel-corresponded depth and 3D errors. It is not a nearest-neighbor cloud-to-cloud (C2C) metric.

## CLI options at a glance

| Option | Used by | Meaning |
|---|---|---|
| `--workers N` | All processing runners/utilities | Number of concurrent inputs; defaults to 1. Metric3D accepts only 1 or 2. |
| `--start-frame N` | NDE, SGBM, correction, cloud generation, comparisons | 1-based position in the sorted matched frame list. |
| `--frames N` | Same, plus GT evaluator | Maximum number of frames. The GT evaluator caps this at 20. |
| `--preview` | NDE, SGBM, correction, cloud generation, global transform | Write an additional visualization or validity-mask image. |
| `--model NAME` | NDE runners, correction, compare/evaluation | Select a model or variant; available values depend on the runner. |
| `--image NAME` | Cloud generation/global transform | Select one image by timestamp or filename. |
| `--merge [MODEL]` | Global transform utility | Merge all groups, or select a specific model. |
| `--source SOURCE` | Global transform utility | Limit merging to `nde`, `correction`, or `sgbm`. |
| `--voxel-size METERS` | Global transform utility | Voxel size used during merge; default is 0.02 m. |

Run any script with `--help` for its full option list. Processing time per frame and a final summary are printed by the runners.

## Current scope

Implemented: NDE and SGBM depth generation, SGBM-based linear correction, point-cloud generation, pose-based global transformation and merging, depth-map metrics, and pixel-corresponded 3D evaluation. TSDF fusion and a true nearest-neighbor C2C evaluation are not implemented yet.
