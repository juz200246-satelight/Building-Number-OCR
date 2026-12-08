# Combined Three-Artifact Pipeline

This folder evaluates a pipeline for images affected by low illumination, motion blur, and perspective distortion. The stages are run in order, followed by OCR:

```text
All-three-artifact input
  -> Stage 1: low-illumination enhancement
  -> Stage 2: motion deblurring (selected branch)
  -> Stage 3: perspective correction
  -> Tesseract OCR
```

Each stage passes lossless PNG images to the next. The experiment follows UCSD ECE 253 protocol D and uses the team-wide splits and Tesseract 5.3.4 setup used by `../perspective_distortion/`.

## Contents and related code

- `02_combined.ipynb` — Stage 3 combined evaluation and reporting.
- `combined_stage1_lowlight.py` and `combined_stage1_lowlight_windows.cmd` — Stage 1 runner and Windows launcher.
- `combined_stage2_deblur_colab.ipynb` — Stage 2 deblurring workflow.
- `handoff_manifest.csv` — Stage 2 image handoff manifest, when present in the shared data folder.
- `results/` — recorded evaluation outputs (see [Results](#results)).

The Stage 3 notebook imports shared code from `../perspective_distortion/code/ece253_common.py` and `../perspective_distortion/code/perspective.py`. Stage 1's individual experiment is documented in `../low_illumination/pengfei_low_illumination/`; Stage 2's protocol, model provenance, environment, and development-set limitations are documented in `../motion_blur/`.

## Stage 1: low-illumination enhancement

### Method

Stage 1 uses the original pretrained Zero-DCE model (Guo et al., CVPR 2020), with the authors' `Zero-DCE_code/model.py` and `snapshots/Epoch99.pth` checkpoint. The checkpoint SHA-256 begins `a4395acb` and ends `3612` (79,416 parameters); its hash is checked before every run. Inference is one full-resolution forward pass with eight curve iterations. Output quantization follows the authors' test script (`x*255 + 0.5`, clamped to uint8). There is no resizing, cropping, denoising, or tuning. Large images are processed in overlapping 768-pixel tiles with a 32-pixel halo, verified pixel-identical to whole-image inference.

The method was selected in the individual experiment and was not changed after combined results were observed. Zero-DCE is blind and reference-free: it uses no ground truth, clean reference, or information about how the low light was produced.

### Inputs and execution

```text
SVHN   SVHN_all_artifacts/{source_id}_all_three.png   499 images
Campus iphone_picture/All_3_Artifacts/{number}a.HEIC  61 images
```

Campus HEIC files are read with `pillow-heif`, EXIF-transposed with `PIL.ImageOps.exif_transpose`, and converted to RGB at full resolution. Only files matching those patterns are processed; other files in the input folders are ignored.

```bash
git clone https://github.com/Li-Chongyi/Zero-DCE.git
pip install numpy pillow pillow-heif torch
python combined_stage1_lowlight.py \
  --svhn-in <SVHN_all_artifacts> \
  --campus-in <All_3_Artifacts> \
  --out-root <combined> \
  --zerodce-code Zero-DCE/Zero-DCE_code \
  --resume
```

On Windows, place the `Zero-DCE` clone next to the `.cmd` file and run the launcher. It creates a virtual environment, finds the `253` folder, and runs or resumes each dataset. `--resume` keeps finished outputs and reruns only missing or incomplete ones; without it, the script refuses to overwrite existing output.

### Outputs and recorded run

```text
combined/svhn/1_lowlight/{source_id}_all_three.png  499 PNGs
combined/campus/1_lowlight/{number}a.png             61 PNGs
combined/{dataset}/1_lowlight/lowlight_log.csv
combined/{dataset}/1_lowlight/lowlight_run_info.json
```

Outputs are lossless RGB uint8 PNGs with the same stem and dimensions as the decoded input. Each file is reopened after saving and compared with the written array. If Zero-DCE fails for an image, the decoded input is saved unchanged and logged as `fallback`.

Recorded run: SVHN 499/499 successful, campus 61/61 successful, and zero fallbacks. Output counts match the inputs. Campus ran on CPU in about 1.9 hours and was interrupted once; `137a` and `149a` were retained from the first run and are marked `kept from earlier run` in the log. Copies of both logs are in `results/stage1_lowlight/`. Images are not stored in this repository.

For interpretation, under protocol D on the single-artifact low-light sets, Zero-DCE did not improve exact-match accuracy: SVHN evaluation 20.8% → 16.0% (McNemar p = 0.02), and campus evaluation 70.7% → 68.3% (p = 1.00). See `../low_illumination/pengfei_low_illumination/README.md` for the individual experiment.

## Stage 2: motion deblurring

### Inputs and execution

The entry point is `combined_stage2_deblur_colab.ipynb`. Run the notebook in Colab with a GPU runtime and set `COMBINED_DIR` to the actual mounted shared folder. Example paths used by team members include `/content/drive/MyDrive/ECE253dataset/combined` and `/content/drive/MyDrive/253/combined`; do not assume these paths are interchangeable.

The logged inputs are `svhn/1_lowlight/` (499 PNGs) and `campus/1_lowlight/` (61 PNGs), each with `lowlight_log.csv` and `lowlight_run_info.json`. The notebook embeds the audited ID/ground-truth mapping and existing 100/399 and 20/41 splits. Ground truth must not be inferred from filenames. Campus `137a` and `149a` reuse earlier Zero-DCE results and remain included with provenance notes.

The completed input audit found 16 extra byte-identical SVHN upload copies. They were reported and preserved outside the explicit 499-image log cohort; the notebook does not silently deduplicate or substitute missing listed inputs.

### Frozen deblurring branches

| Dataset | Branch | Definition |
|---|---|---|
| Both | `bypass` | Reference current Stage 1 files directly. |
| SVHN | `wiener` | Rebuilt float32 9×9, +18-degree generating kernel; K = 0.01. |
| Campus | `wiener_forced` | Re-estimate one cepstral candidate from each current Stage 1 image; K = 0.1. |
| Campus | `wiener_fallback` | Same candidate and K, with the original reliability rule; copy Stage 1 bytes if unreliable. |
| Both | `cnn` | Pinned official GOPRO_L1 FP32 inference. |

The combined SVHN generating operator used `BORDER_REFLECT`; restoration retains the previously validated fixed 32-pixel `REFLECT_101` padding. Perspective, gamma, noise, and nonlinear Zero-DCE mean the current input does not satisfy an exact linear blur model, even though the generating motion PSF is known. The `wiener` branch is not a guaranteed performance upper bound. Campus estimates do not consume ground truth, Reference images, or OCR scores.

### Handoff to Stage 3

The completed handoff is in the shared `combined` folder under `stage2_deblur_20261202T021916_FINAL_HANDOFF`:

```text
handoff_manifest.csv
svhn/2_deblur_wiener/
svhn/2_deblur_cnn/
campus/2_deblur_wiener_forced/
campus/2_deblur_wiener_fallback/
campus/2_deblur_cnn/
ocr/   tables/   logs/   figures/
HANDOFF_EN.md   summary_zh.md   path_relocation.json
```

Join `path_relative_to_combined` from the updated `handoff_manifest.csv` to your own `COMBINED_DIR` to resolve images. Each image branch preserves filename, width, height, and RGB uint8 PNG format. OCR inputs are grayscale, height-128 intermediates and are not the Stage 3 image interface. `bypass` points directly to Stage 1.

Frozen historical logs retain their original timestamp run name; consult `path_relocation.json` when resolving historical absolute paths. The final handoff manifest already contains renamed paths. `ARCHIVE_*` folders are early checks, not the final image handoff.

The saved run contains 1,181 recovery/fallback PNGs and 1,741 OCR/handoff rows, with zero unresolved execution errors in the completed audit. This describes Stage 2's effect on OCR; full Hybrid performance belongs to the separate Stage 3 evaluation. No OCR, restoration, model training, or parameter search was rerun for the Stage 2 code upload. Source review files are in `../motion_blur/code/`; the notebook embeds required implementations and audited mappings and does not depend on downloading local files from the author's Windows computer.

## Stage 3: perspective correction and branch selection

Stage 3 uses the implementation in `../perspective_distortion/code/perspective.py`. It evaluates the supported Stage 2 branches using `02_combined.ipynb`. For each dataset, the Stage 2 branch is selected using Stage 3 development accuracy. Ties are resolved by preferring the simpler branch in this order: `bypass`, `wiener_fallback`, `wiener`, `wiener_forced`, `cnn`. The selected branch is then used for the combined pipeline; evaluation choices are frozen before reporting the evaluation split.

Stage 3 images are written under:

```text
combined/{dataset}/3_perspective/{branch}/
```

The source images and generated stage images live outside this repository. Mount Google Drive before running the notebook; the shared folder path must be configured for your account.

## Environment and how to run Stage 3

The combined evaluation notebook is intended for Google Colab with a CPU runtime. The recorded environment is Python 3.13, OpenCV 4.10, and Tesseract 5.3.4, with the same dependencies and OCR environment as `../perspective_distortion/`.

1. Open `02_combined.ipynb` in Google Colab and select a CPU runtime.
2. Mount Google Drive under `/content/drive`.
3. Verify that the shared `combined` folder is available and configure the path if needed (one team's shortcut is `/content/drive/MyDrive/253/combined`).
4. Run the setup cells and then the notebook from top to bottom.

The notebook resumes from a checkpoint when checkpointed Stage 1, Stage 2, or Stage 3 data is already available.

### OCR and evaluation protocol

- Tesseract OCR engine: OEM 1; page segmentation mode: PSM 7.
- Digits-only whitelist; grayscale conversion; resize to height 128 pixels; no border.
- SVHN: 100 development / 399 evaluation images.
- Campus: 20 development / 41 evaluation numbers.
- Branch selection uses development data only; evaluation is reported once with frozen choices.

## Results

Use the recorded files in `results/` rather than notebook printouts for final numbers:

- `combined_selection.json` — selected Stage 2 branch for each dataset and development branch-selection details.
- `eval_all_branches.csv` — Stage 2 and Stage 3 evaluation rows for every tested branch.
- `eval_main.csv` — baseline, stage-by-stage, combined, and clean-reference evaluation summaries.
- `eval_transitions_vs_raw.csv` — paired prediction transitions relative to raw images, including McNemar comparisons.
- `predictions_all_stages.csv` — per-image raw, reference, Stage 1, Stage 2, and Stage 3 OCR predictions.
- `control_stretch_only_summary.csv` — aggregate stretch-only control results.
- `control_stretch_only_svhn_eval.csv` — per-image stretch-only SVHN control predictions.
- `combined_eval_accuracy.png` — evaluation accuracy comparison figure.
- `improved_examples/` — representative images and `improved_ids.csv`, identifying examples whose final predictions improve over earlier predictions.
