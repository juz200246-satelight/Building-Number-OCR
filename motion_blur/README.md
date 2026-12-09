# Motion blur experiments

ECE253 motion-blur contribution: controlled SVHN experiments, campus smartphone
ROIs, known/estimated-kernel Wiener, and official pretrained DeepDeblur inference.
The notebooks are the executable entry points. `code/` contains the corresponding
implementation sources for review; some orchestration files are embedded into a
shared notebook namespace and are not standalone command-line programs.

## Verify Reported Results

TA verification uses archived per-image predictions and Python's standard library;
no GPU, Tesseract, model weights, or original images are required. From the repository root:

```bash
cd motion_blur/results
python -B verification/verify_metrics.py
```

See the [archive index](results/ARCHIVE_INDEX.md) for final CSVs and historical
sources. Within `results/`, `svhn/` contains individual synthetic-blur comparisons;
`campus/` contains the corrected estimated-kernel Wiener comparison and 61 actual
candidate PSFs; `combined_stage2/` contains Stage 2 evidence and handoff records;
`verification/` contains the standalone verifier, split snapshots, and audit results.
The verifier recomputes counts, exact-match accuracy, corpus CER, paired fixed/broken
counts, Campus K selection, and split differences without rerunning experiments.

## Start here

| Notebook | Scope |
|---|---|
| `tesseract_D_setup_share_colab.ipynb` | Shared frozen OCR setup and environment fingerprint |
| `svhn_campus_D_wiener_colab.ipynb` | Protocol D baselines and known-kernel SVHN Wiener |
| `pretrained_deepdeblur_colab.ipynb` | Official GOPRO_L1 pretrained inference; no training |
| `campus_estimated_wiener_colab.ipynb` | Campus cepstral kernel estimation; forced/fallback branches |
| `campus_estimated_wiener_K_correction_colab.ipynb` | Limited correction of K selection using forced development outputs |
| [Combined Stage 2](../combined_3_artifacts/combined_stage2_deblur_colab.ipynb) | Deblur current Stage 1 Zero-DCE outputs and export Stage 3 handoff |

Historical preparation/diagnostic notebooks are included for traceability:
`campus_roi_v2_baseline_colab.ipynb`, `campus_roi_v2_followup_colab.ipynb`,
`svhn_controlled_baseline_colab.ipynb`, `svhn_original_diagnostics_colab.ipynb`, and
`svhn_input_processing_colab.ipynb`. Their earlier OCR protocols are intentionally
preserved. They should not be rerun merely to use a completed downstream experiment.
Diagnostic A/B/C/D labels are experiment-specific; use the full protocol name below.

## Running with VS Code and Colab

The following steps rerun experiments from external image data; they are not
needed to verify the archived metrics above.

1. Keep the notebook locally in VS Code and select a remote Google Colab kernel.
   Use a GPU runtime for DeepDeblur and Combined Stage 2.
2. Mount an authorized Google Drive account. Edit the explicit configuration cell
   to point to the prepared dataset, manifests, historical runs, and weight cache.
   The author's example project root is
   `/content/drive/MyDrive/ECE253dataset/experiment_outputs`.
3. A team member's Drive shortcut can have a different mount path. Confirm the
   actual directory; do not substitute another cohort when a configured path is absent.
4. Run the chosen notebook's staged cells. Review the small execution checks before
   full processing. New runs write separate timestamp directories; resume only with
   identical inputs, configuration, model, and OCR environment.

Remote Colab cannot access local Windows paths. Current inference notebooks do not
need automatic notebook export or upload. These repository copies have outputs and
execution metadata removed; executed originals and historical results remain in the
author's project/Drive. Source code and experiment parameters are unchanged.

Dependencies are installed only when missing by notebook setup cells. The runtime
uses NumPy, pandas, Pillow, OpenCV, matplotlib, scikit-image, Tesseract/eng, and
PyTorch for CNN inference. Record actual versions and traineddata SHA-256; do not
repeatedly downgrade the Colab environment to match a version string.

## Frozen OCR and evaluation

`D_gray_h128_psm7_no_border`: read RGB, resize proportionally to height 128 with
`max(1, round(w*128/h))`; AREA downsampling, CUBIC upsampling, no resampling at the
same height; then `COLOR_RGB2GRAY`, no extra border or crop. Tesseract eng, OEM 1,
PSM 7, whitelist `0123456789`; remove whitespace only from predictions.
The executed comparisons used Tesseract 5.3.4. An environment change requires
compatible current-environment comparators, not mixed historical predictions.

Keep 499 SVHN samples and 61 campus pairs. Labels are strings; source IDs are not
labels (`2785` has GT `04`). `svhn_controlled_input_list.csv` preserves the audited
Original crop list; actual images are supplied separately on Drive. Corpus CER is
total Levenshtein edits / total GT characters. Execution failures remain explicit
and are not normal empty predictions or silently removed samples.

Individual SVHN's historical 100/399 split exactly matches
[`perspective_distortion/csv/svhn_split.csv`](../perspective_distortion/csv/svhn_split.csv),
including every source ID and assignment. Individual Campus uses a historical
20/41 split with the same sample set as Perspective, but 20 building numbers have
different assignments. See the archived [split comparison](results/verification/split_comparison.csv).
Combined Stage 2 uses Individual Motion Blur's Campus split; final Combined
Stage 3 uses the Perspective split. Stage 2 standalone statistics must therefore
not be presented as final Combined evaluation results.

The SVHN cohort is from training data and was previously used for OCR diagnosis. The campus
holdout was also inspected before the limited K correction. These are development
and adaptation-holdout analyses, not untouched independent or official test results.

## Restoration definitions

- Independent synthetic experiment: native RGB float64, rotated 3/5/9 kernels,
  `filter2D` correlation with `BORDER_REFLECT_101`. Wiener converts the correlation
  PSF to convolution orientation, uses fixed 32-pixel REFLECT_101 padding, and
  clips/quantizes without per-image min-max normalization. Selected global SVHN K=0.01.
- Campus: one single-candidate 2D real-cepstral estimator receives blur pixels only.
  Forced restoration and image-based reliability fallback are separate. Corrected
  global K=0.1 was selected on 20 forced outputs by accuracy, then lower corpus CER.
  K did not change, so the correction did not change restored images or OCR scores.
- CNN: official [DeepDeblur-PyTorch](https://github.com/SeungjunNah/DeepDeblur-PyTorch),
  commit `e92dc7c3337127887da617ffe819b49cb022fd81`, GOPRO_L1 `model-1000.pt`, FP32.
  Checkpoint SHA-256:
  `8d02a04244f0f54ba645834b6726eafa4348e88df870a31a8ccb037e63ea0e49`.
  Native RGB float32 range 0..255, official three-scale pyramid, right/bottom edge
  padding to multiples of four, exact crop. Fixed 512/64 tiling only after full-image
  CUDA OOM. Strict checkpoint loading; no training or fine-tuning.

## Results and external assets

Final per-image predictions, summaries, input manifests, splits, parameter
configurations, environment fingerprints, and kernel records are archived in
`results/`, including all 61 actual Campus candidate PSFs. Original and restored
images, model weights, and complete historical run directories remain in the
external data workspace; caches and raw notebook outputs are not included here.
See the [archive index](results/ARCHIVE_INDEX.md) for data access and model provenance,
and use the notebook's official weight preparation/cache settings for inference.
Validating saved predictions does not require these assets; reproducing the
image-to-OCR experiments does.

See the [Combined pipeline README](../combined_3_artifacts/README.md)
for the combined pipeline, whose generation boundary and nonlinear intervening
operations differ from the independent synthetic experiment.
