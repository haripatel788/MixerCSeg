# MixerCSeg — structural damage research extension

## Objective
Extend the original crack segmentation model with reproducible, CPU-based geometric descriptors for future structural diagnosis, causal reasoning and prognosis. This is a research prototype, not a structural safety assessment system.

## Implementation
The original model architecture is unchanged. `main.py` removes hard-coded GPU visibility and dataset paths. `test.py` accepts explicit checkpoint, dataset, device and output paths; stages trusted checkpoint weights on CPU and loads them strictly; preserves upstream per-image maximum mask scaling; and exports predicted and reference PNG masks plus JSON reports. `research/damage_analysis.py` calculates pixel count, area percentage, 8-connected regions, bounding box and PCA-based dominant axial orientation. `run_research.sh` runs unit tests, checks CUDA and launches inference.

## Verification to date
- All four modified Python files passed syntax checks on macOS.
- Eight synthetic-mask unit tests passed locally (0.004 seconds): diagonal, empty, horizontal, invalid, isotropic, separate regions, threshold and vertical cases.
- Local CPU environment: Python 3.13, NumPy 2.5.5, OpenCV Headless 5.1.0.95. This is not the recommended model environment.
- Bash syntax check passed. GPU execution and real-data end-to-end integration remain unverified.

## Lab execution
Clone the research branch and use the original project's compatible CUDA environment and installation instructions (see upstream README). Do not reuse the Mac test virtual environment.

```bash
git clone --branch structural-research https://github.com/haripatel788/MixerCSeg.git
cd MixerCSeg
```

Original resources: [upstream repository](https://github.com/spiderforest/MixerCSeg), [datasets](https://drive.google.com/drive/folders/1H-YwfW6gc--23bDyC92kQzTFK1a4KGmW), [checkpoints](https://drive.google.com/drive/folders/13cfgbyYiBMcxdLLkQTB984RyDQOiJ1B4). Confirm the matching dataset split, checkpoint and architecture options before running; exact server paths and downloaded contents have not been verified.

With the lab environment activated, use absolute dataset and checkpoint paths and a new output directory. Start with five images:

```bash
PYTHON=python bash run_research.sh /data/CrackMap /models/checkpoint.pth ./results/smoke_test cuda:0 5
```

The paths are examples. Use `PYTHON=python3` if appropriate. Inspect the five predicted/reference pairs and corresponding JSON files. If successful, run the full split in a different empty directory by omitting the final sample limit. Record commit SHA, dataset/split, checkpoint identity, architecture arguments, software versions and GPU. Do not treat a partial run as a complete benchmark.

## Outputs and interpretation
For each image stem, the output contains `<stem>_pre.png`, `<stem>_lab.png` and `damage_reports/<stem>.json`. Reports describe the prediction, not the ground truth. The default threshold is 0.5 on per-image maximum-scaled, quantized scores; it is not calibrated confidence. Any nonzero mask has a maximum scaled to one, so weak responses can produce apparent damage. Orientation is global, axial (modulo 180 degrees), in image coordinates; ambiguous orientation is null. Connected regions are not necessarily distinct physical cracks. Measurements are in pixels, not millimeters. Missing engineering context remains null.

## Evaluation plan
Use published MixerCSeg metrics as literature reference, not independently reproduced results. Evaluate the original labeled dataset first using the original evaluation protocol and matching split; verify metric definitions and preprocessing before comparing. Then evaluate the lab dataset separately, using appropriate annotations and reporting domain shift. Assess geometry against reference masks and sensitivity to threshold, including crack-free images. Do not claim causal diagnosis or prognosis without engineering context, temporal evidence and validation. No new model accuracy or physical damage measurements have been established yet.
