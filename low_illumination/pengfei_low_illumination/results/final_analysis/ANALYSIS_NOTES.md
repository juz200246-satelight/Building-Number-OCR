# ECE 253 Artifact 1 — Low Illumination: final-version analysis

Same data and protocol as the midterm (62 labeled low-light crops; raw / CLAHE on LAB L, clip 2.0, 8×8 / original Zero-DCE `Epoch99.pth`; Tesseract 5.5.3 `-l eng --oem 1 --psm 7`, digit whitelist; exact match after stripping whitespace; blank = wrong; same denominator). Main result uses the 128 px shared crop height fixed at the midterm. Re-running at 128 px reproduced every midterm prediction exactly.

## Main result (128 px), n = 62

| Method | Correct | Accuracy | Wilson 95% CI | Δ vs raw (paired bootstrap 95% CI) | CER |
|---|---|---|---|---|---|
| Raw | 42 | 67.7% | 55.4–78.0% | — | 27.7% |
| CLAHE | 33 | 53.2% | 41.0–65.1% | −14.5 pp (−27.4 to −1.6) | 42.9% |
| Zero-DCE | 44 | 71.0% | 58.7–80.8% | +3.2 pp (−4.8 to +12.9) | 24.8% |

CER = Levenshtein edits ÷ 238 ground-truth digits; blank output counts as deleting every digit. On non-blank outputs only: raw 6.0%, CLAHE 10.5%, Zero-DCE 4.3%.

## Paired tests (exact McNemar on per-image correctness)

| Comparison | A wrong, B right | A right, B wrong | p | Holm-adjusted p (3 tests) |
|---|---|---|---|---|
| Raw → CLAHE | 4 | 13 | 0.049 | 0.098 |
| Raw → Zero-DCE | 5 | 3 | 0.727 | 0.727 |
| CLAHE → Zero-DCE | 14 | 3 | 0.013 | 0.038 |

## Error types (counts out of 62)

| Method | Correct | Wrong digit(s), same length | Missing / extra digits | Blank |
|---|---|---|---|---|
| Raw | 42 | 2 | 4 | 14 |
| CLAHE | 33 | 2 | 5 | 22 |
| Zero-DCE | 44 | 2 | 3 | 13 |

## Accuracy by darkness of the raw crop (mean luma 0–255, terciles)

| Tercile | Luma range | n | Raw | CLAHE | Zero-DCE |
|---|---|---|---|---|---|
| Darkest | 0.1–9.9 | 21 | 16 | 12 | 19 |
| Middle | 10.2–25.4 | 21 | 15 | 11 | 14 |
| Brightest | 25.7–71.5 | 20 | 11 | 10 | 11 |

In the darkest tercile Zero-DCE fixed 3 raw errors and broke none; in the other two terciles its fixes and breaks roughly cancel. Raw accuracy does not fall as crops get darker in this set.

## Crop-height sensitivity (all three conditions rerun at each height)

| Height | Raw | CLAHE | Zero-DCE |
|---|---|---|---|
| 64 px | 72.6% | 72.6% | 75.8% |
| 96 px | 67.7% | 61.3% | 64.5% |
| 128 px (main) | 67.7% | 53.2% | 71.0% |
| 192 px | 62.9% | 43.5% | 59.7% |
| 256 px | 56.5% | 33.9% | 48.4% |

At 256 px, Tesseract crashes deterministically (SIGFPE) on raw `2120l`; per protocol it is scored as incorrect. No other failures at any height.

The 128 px main result was fixed before the sweep. The sweep is a sensitivity check, not a way to pick the best height, since every height uses the same 62 test images.

## Files

- `method_summary.csv`, `paired_tests.csv`, `darkness_terciles.csv`, `height_sensitivity.csv`, `analysis.json`
- `per_image_extended.csv` — per-image predictions, edit distance, error type, raw-crop luma, darkness tercile
- `fig1_accuracy_ci`, `fig2_error_breakdown`, `fig3_darkness_terciles`, `fig4_height_sensitivity` (.png + .svg)
- `sweep/h*/` — full per-height run outputs (predictions, summary, run_info)
- `scripts/` — `run_lowlight_ocr.py` (experiment), `analyze_lowlight.py` (this analysis), `sweep.sh`, `manifest.csv`

Reproduce: `bash sweep.sh` then
`python analyze_lowlight.py --main results_lowlight --sweep sweep/h64 sweep/h96 sweep/h128 sweep/h192 sweep/h256 --out final_analysis`
