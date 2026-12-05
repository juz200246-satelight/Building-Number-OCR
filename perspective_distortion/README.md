# Perspective Distortion

Perspective rectification experiments for Junpeng Zhao’s building-number OCR work in the UCSD ECE 253 “Group Apple” project.

## Purpose

This folder compares classical, AI-based, UVDoc, and oracle methods for restoring perspective-distorted building-number images. The experiments use team-wide SVHN and campus splits, a fixed OCR protocol, and an oracle only available for synthetic SVHN perspective data.

Rectification methods are implemented in `code/perspective.py`. Shared dataset, split, OCR, metrics, and strong-perspective generation utilities are in `code/ece253_common.py`.

## Folder Layout

- `code/`
  - `ece253_common.py`: shared paths, Protocol D OCR, team splits, metrics, campus loading, and strong-perspective generation.
  - `perspective.py`: classical, AI, UVDoc, oracle, normalization, and geometric-error implementations.
- `notebooks/`
  - `00_setup_and_generate.ipynb`: setup and generation of strong-perspective SVHN variants.
  - `01_perspective.ipynb`: experimental development, configuration selection, and evaluation.
  - `02_combined.ipynb`: combined-analysis notebook.
- `csv/`
  - Team-wide train/dev/eval splits and experiment manifests.
  - `svhn_split.csv`, `campus_split.csv`
  - `campus_inventory.csv`
  - `selection_manifest.csv`
  - `variant_manifest.csv`
  - `svhn_perspective_strong_manifest.csv`
- `results/`
  - Development rounds, frozen configuration, and final evaluation outputs. See **Outputs** below.

## Environment

Designed for Google Colab with a GPU runtime optional for PaddleOCR and CPU use for the main rectification and OCR pipeline:

- Python 3.13
- OpenCV 4.10.0
- Tesseract 5.3.4
- PaddlePaddle 3.2.2
- PaddleOCR 3.7.0
- UVDoc

Do not use PaddlePaddle 3.3.x; it is incompatible with this workflow due to a OneDNN `NotImplementedError`.

Data and generated artifacts live on Google Drive:

```text
/content/drive/MyDrive/253/
├── SVHN_all_artifacts/
├── SVHN_perspective_strong/
├── iphone_picture/
├── csv/
└── results/
```

Images are not stored in this repository.

## How to Run

Run the notebooks in this order:

1. `notebooks/00_setup_and_generate.ipynb`
2. `notebooks/01_perspective.ipynb`

Mount Google Drive under `/content/drive` before running either notebook.

The fixed OCR protocol is Tesseract 5.3.4 with Protocol D: OEM 1, PSM 7, a digit whitelist, grayscale conversion, height 128, resize-appropriate interpolation, no border, and whitespace-only normalization. Corpus CER is total edit distance divided by total ground-truth characters. OCR failures after one retry are counted as incorrect empty predictions; no samples are excluded.

SVHN and campus dev/eval splits are fixed by seed 253. Methods are selected using dev accuracy only, with smaller stretch and simpler configuration used to break ties. The chosen configurations are frozen in `results/frozen_config.json`, and evaluation is run once with `FORCE_EVAL` guards.

## Methods

- **Classical initial:** plate-corner detection and four-point perspective crop.
- **Classical adapted:** digit-component detection, text-line fitting, homography estimation, and a perspective/affine/shear/rotation fallback chain.
- **AI initial:** top-scoring PP-OCRv5 mobile text box.
- **AI adapted:** multi-scale padded PP-OCRv5 detection using either boxes or DB polygons.
- **UVDoc:** learned dense text-image rectification.
- **Oracle:** inverse of the known synthetic homography, available for strong-perspective SVHN only.

## Outputs

`results/frozen_config.json` stores the frozen dev-selected classical and AI configurations.

The `results/dev_round1/` through `results/dev_round5/` folders contain:

- `summary.csv`: aggregate exact-match accuracy, CER, errors, and runtime summaries.
- `predictions.csv`: per-image OCR predictions and metadata.
- `transitions.csv`: changes between initial and adapted predictions.
- `detector_grid.csv`: detector search/configuration records.
- `accuracy.png`: accuracy comparison chart.
- `detector_check.png`: detector diagnostic visualization.

`results/eval/` contains the final one-time evaluation outputs:

- `summary.csv`: aggregate evaluation metrics.
- `predictions.csv`: per-image predictions and rectification metadata.
- `transitions.csv`: initial-to-adapted prediction transitions.
- `accuracy.png`: evaluation accuracy chart.
- `detector_check.png`: final detector diagnostic visualization.

Use the files in `results/` for recorded results and generated figures.
