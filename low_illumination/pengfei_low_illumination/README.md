# Artifact 1 — Low Illumination (Pengfei Zhu)

ECE 253 · Group Apple · Robust Building Number Recognition Under Diverse Image Degradations

This folder contains everything for the low-illumination artifact and for Stage 1 of the combined pipeline: code, input manifests, results, slides and report notes. Images are **not** included; see [Data](#data).

## Methods compared

| Method | Type | Settings |
|---|---|---|
| Raw input | baseline | unenhanced low-light image |
| CLAHE | classical | LAB luminance channel, clip limit 2.0, 8×8 tiles (OpenCV) |
| Zero-DCE | learning-based | original pretrained model, authors' `Epoch99.pth` (SHA-256 `a4395acb…3612`, 79,416 params), no fine-tuning |

Zero-DCE source: <https://github.com/Li-Chongyi/Zero-DCE> (`Zero-DCE_code/model.py`, `snapshots/Epoch99.pth`). Not redistributed here; clone it next to this folder.

## Main result — team protocol D, shared eval splits

OCR: Tesseract 5.3.4 (binary SHA-256 `9f831cab…06a5`, eng.traineddata `7d4322bd…70b2`), `--oem 1 --psm 7`, whitelist `0123456789`, height 128 (INTER_AREA down / INTER_CUBIC up), grayscale, no border. Per image: crop → resize to height 128 → enhancement → grayscale → OCR. Exact match after stripping whitespace; blank = wrong. Labels and splits: `label_split_mapping.csv` from the Stage 2 handoff.

| Method | SVHN eval (n = 399) | CER | Campus eval (n = 41) | CER |
|---|---|---|---|---|
| Raw | 20.8% (83) | 70.4% | 70.7% (29) | 22.0% |
| CLAHE | 17.3% (69) | 76.5% | 58.5% (24) | 32.7% |
| Zero-DCE | 16.0% (64) | 77.6% | 68.3% (28) | 20.8% |

Paired exact McNemar vs. raw (fixed / broken): SVHN CLAHE 23/37, p = 0.09; SVHN Zero-DCE 22/41, **p = 0.02**; campus CLAHE 1/6, p = 0.13; campus Zero-DCE 1/2, p = 1.00.

**Takeaway:** neither method improved whole-number accuracy. Brightening amplifies noise, so Tesseract returns more blank outputs (SVHN blanks 237 → 271 with Zero-DCE).

**Campus split note:** two campus splits exist in the team. The table uses the Stage 2 handoff split (`label_split_mapping.csv`). On `perspective_distortion/csv/campus_split.csv` (20 numbers swap dev/eval) the campus results are the same: raw 29/41, CLAHE 24/41 (+1/−6, p = 0.12), Zero-DCE 28/41 (+1/−2, p = 1.00); CER 22.4% / 33.3% / 21.8%. SVHN split and labels are identical in both sources (`svhn_split.csv`, `selection_manifest.csv`).

Files: `results/protocol_d/` (`summary.csv`, `tests.csv`, `per_image.csv`, `run_info.json`). Input list with crop boxes: `manifests/protocol_d_input_list.csv`.

## Stage 1 of the combined pipeline

Zero-DCE (Epoch99) at full input resolution, tiled inference (768 px tiles, 32 px halo; verified pixel-identical to whole-image inference), lossless PNG, same stem and size as the input. SVHN 499/499 and campus 61/61 processed, **0 fallbacks**. Logs: `results/stage1_combined/`. Code: `code/stage1_combined/` (`Run_Stage1_Lowlight.cmd` is the Windows launcher; supports `--resume`). Report text: `report/Stage1_Lowlight_notes.md`.

## Earlier experiments (development)

- `results/individual_midterm/` — midterm experiment: 62 campus low-light crops, Tesseract 5.5.3, color crops at height 128. Raw 67.7%, CLAHE 53.2%, Zero-DCE 71.0%. Zero-DCE was selected from this experiment.
- `results/final_analysis/` — Wilson CIs, paired bootstrap, McNemar, CER, error types, darkness terciles (`ANALYSIS_NOTES.md`).
- `results/crop_height_sweep/` — same experiment at crop heights 64–256 px (sensitivity check; 128 px was fixed in advance).

These used Tesseract 5.5.3 and are **not** directly comparable with the protocol D numbers above.

## Data

Not committed (size). Sources:
- SVHN low-light crops: `SVHN_low_light_499.zip` / `SVHN_all_artifacts.zip` (team Drive), labels and split from the Stage 2 handoff `logs/label_split_mapping.csv`.
- Campus low-light photos: team Drive `iphone_picture/Low illumination` (63 HEIC; the team's 61 numbers exclude `9203`; `9257I.HEIC` used for 9257). 24 full-frame photos were cropped with my own boxes (`manifests/crop_boxes_fractions.py`), which may differ from teammates' crops.
- `manifests/low_illumination_final_63_*`: version where 20 brighter photos were replaced by digitally darkened, resized copies; not used for the protocol D result.

## Reproduce

```bash
git clone https://github.com/Li-Chongyi/Zero-DCE.git
pip install numpy opencv-python pillow pillow-heif scipy torch matplotlib
# protocol D (needs Tesseract 5.3.4 + the eng.traineddata above; edit the list's `path` column to your image locations)
python code/protocol_d/protoD_lowlight.py --list manifests/protocol_d_input_list.csv \
  --zerodce-code Zero-DCE/Zero-DCE_code --tesseract /usr/bin/tesseract --out results/protocol_d
# Stage 1 (combined pipeline)
python code/stage1_combined/process_lowlight_stage.py --svhn-in <SVHN_all_artifacts> --campus-in <All_3_Artifacts> \
  --out-root <combined> --zerodce-code Zero-DCE/Zero-DCE_code --resume
```

## Layout

```
code/individual_experiment/  run_lowlight_ocr.py, analyze_lowlight.py, sweep.sh
code/protocol_d/             protoD_lowlight.py
code/stage1_combined/        process_lowlight_stage.py, Run_Stage1_Lowlight.cmd
code/slides/                 scripts that built the slides (python-pptx-free XML builders)
manifests/                   input lists, crop boxes, provenance
results/                     individual_midterm, final_analysis, crop_height_sweep, protocol_d, stage1_combined
slides/                      Objective & Artifacts + Result 1 slides (.pptx) and previews
report/                      Stage 1 notes for the final report
```
