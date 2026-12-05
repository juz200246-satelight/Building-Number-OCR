# Combined Three-Artifact Pipeline

## Purpose

This folder runs the combined pipeline for images affected by low illumination, motion blur, and perspective distortion. It applies the restoration stages sequentially and compares OCR predictions across the raw image, each intermediate stage, and the final result.

The experiment follows UCSD ECE 253 protocol D and uses the same team-wide splits and Tesseract 5.3.4 OCR setup as `../perspective_distortion/`.

## Pipeline Overview

The processing chain is:

```text
All-three-artifact input
  -> Stage 1: low-illumination correction
  -> Stage 2: motion deblur
  -> Stage 3: perspective correction
  -> Tesseract OCR
```

Each stage passes lossless PNG files to the next stage.

- **Stage 1:** low-illumination correction is taken from the team's Stage 1 pipeline.
- **Stage 2:** deblur alternatives are read from `handoff_manifest.csv` and Gaileng Chen's Stage 2 handoff. Supported branches include `bypass`, `wiener`, `wiener_forced`, `wiener_fallback`, and `cnn`.
- **Stage 3:** perspective correction uses the method implementation in `../perspective_distortion/code/perspective.py`.

The Stage 2 branch is selected for each dataset from Stage 3 development accuracy. Ties use the simpler branch in this order: `bypass`, `wiener_fallback`, `wiener`, `wiener_forced`, `cnn`. The selected branches are recorded in `results/combined_selection.json`.

## Folder Layout

```text
combined_3_artifacts/
├── 02_combined.ipynb
├── handoff_manifest.csv
└── results/
    ├── combined_selection.json
    ├── combined_eval_accuracy.png
    ├── eval_all_branches.csv
    ├── eval_main.csv
    ├── eval_transitions_vs_raw.csv
    ├── predictions_all_stages.csv
    ├── control_stretch_only_summary.csv
    ├── control_stretch_only_svhn_eval.csv
    └── improved_examples/
```

The notebook imports shared code and utilities from:

- `../perspective_distortion/code/ece253_common.py`
- `../perspective_distortion/code/perspective.py`

## Environment

- Google Colab
- CPU runtime
- Python 3.13
- OpenCV 4.10
- Tesseract 5.3.4
- Same dependencies and OCR environment as `../perspective_distortion/`

Mount Google Drive before running the notebook. The data and generated stage images are stored outside the repository at:

```text
/content/drive/MyDrive/253/combined
```

This path is a shortcut to the team's shared Drive folder. Stage 3 results are written to:

```text
combined/{dataset}/3_perspective/{branch}/
```

The source images are not included in this repository.

## How to Run

1. Open `02_combined.ipynb` in Google Colab.
2. Use a CPU runtime.
3. Mount Google Drive under `/content/drive`.
4. Run the setup cells and verify the shared folder is available at `/content/drive/MyDrive/253/combined`.
5. Run the notebook from top to bottom.

The notebook resumes from a checkpoint when checkpointed Stage 1, Stage 2, or Stage 3 data is already available.

OCR and splits follow Protocol D:

- Tesseract OCR engine: OEM 1
- OCR mode: PSM 7
- Digits-only whitelist
- Grayscale conversion
- Resize to height 128 pixels
- No border
- SVHN: 100 development / 399 evaluation images
- Campus: 20 development / 41 evaluation numbers
- Development selection only; evaluation is reported once with frozen choices

## Outputs

Recorded outputs are in `results/`; use these files rather than notebook printouts for final numbers.

- `combined_selection.json` — selected Stage 2 branch for each dataset and development branch selection details.
- `eval_all_branches.csv` — Stage 2 and Stage 3 evaluation rows for every tested branch.
- `eval_main.csv` — baseline, stage-by-stage, combined, and clean-reference evaluation summaries.
- `eval_transitions_vs_raw.csv` — paired prediction transitions relative to the raw image, including McNemar comparisons.
- `predictions_all_stages.csv` — per-image raw, reference, Stage 1, Stage 2, and Stage 3 OCR predictions.
- `control_stretch_only_summary.csv` — aggregate stretch-only control results.
- `control_stretch_only_svhn_eval.csv` — per-image stretch-only SVHN control predictions.
- `combined_eval_accuracy.png` — evaluation accuracy comparison figure.
- `improved_examples/` — representative images and `improved_ids.csv`, which identifies examples whose final predictions improve over earlier predictions.
