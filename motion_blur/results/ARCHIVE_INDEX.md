# Motion Blur Results Archive

Evidence for the ECE253 Final Project; the full report is submitted separately.
This archive copies historical records. Creating it did not run OCR, restoration,
training, parameter search, or dataset re-splitting.

## Start here

| Report experiment | Final result files |
| --- | --- |
| Individual SVHN | svhn/deepdeblur/tables/main_399.csv; svhn/deepdeblur/summary.csv |
| SVHN per-image evidence | svhn/deepdeblur/comparator_predictions.csv (Original/Blur/Wiener); svhn/deepdeblur/predictions.csv (CNN) |
| Individual Campus, corrected K | campus/K_correction/comparison_adaptation_holdout.csv; presentation_results_en.csv; predictions.csv |
| Campus K selection | campus/K_correction/development_all_K_predictions.csv; development_K_comparison.csv; selection.json |
| Combined Stage 2 only | combined_stage2/tables/main_eval_comparison.csv; tables/summary.csv; ocr/predictions.csv; handoff_manifest.csv |
| Independent audit | verification/metric_verification.csv; metric_verification.json; split_comparison.csv |

The complete DeepDeblur files also contain Campus records; they are preserved
without filtering. Use the corrected Campus archive for the final 20/41
comparison. The comparator file has 3,615 D-protocol rows; the complementary CNN
file has 1,558 rows. The older mixed A/D baseline file is not needed here.

## Historical sources

Individual runs are under /content/drive/MyDrive/ECE253dataset/experiment_outputs/.

| Archive directory | Original source |
| --- | --- |
| svhn/data/ | svhn_motion_strengths_20261126T083618_085161Z_f91912/ |
| svhn/wiener/ | runs/svhn_campus_D_wiener_20261126T193106_186474Z_86cf16/ |
| svhn/deepdeblur/ | runs/pretrained_deepdeblur_20261126T205046_012642Z_a8bac0/ |
| campus/source/ | runs/campus_estimated_wiener_20261126T230632Z_253/ |
| campus/source/psfs/PAIR_ID/psf.npy | The preceding run's estimates/PAIR_ID/psf.npy |
| campus/K_correction/ | runs/campus_estimated_wiener_K_correction_20261126T234422Z/ |
| combined_stage2/ | ECE253dataset/combined/stage2_deblur_20261202T021916_FINAL_HANDOFF/ |

**verification/archive_files.csv** records each original Drive URL/ID, size,
archive-relative path, source SHA-256 and archived SHA-256. All 175 historical
files are byte-identical to their sources. Original filenames are retained
within source groups. Derived verification documents are stored separately.

Absolute paths in historical files are unchanged. Some Stage 2 logs retain the
old timestamp suffix from before the handoff rename. Consult
combined_stage2/path_relocation.json and verification/path_roots.json.
The handoff manifest contains the corrected paths and relative paths. Referenced
external images are not part of this Git archive.

## Final results and configuration

All final comparisons use D_gray_h128_psm7_no_border: Tesseract 5.3.4,
eng/OEM 1/PSM 7, digit whitelist, aspect-preserving RGB resize to height 128
(AREA downsampling, CUBIC upsampling, no resampling at equal height), followed by
RGB-to-gray conversion, no added border, and whitespace-only normalization.
Each source configuration retains the actual environment and traineddata hash.

For SVHN evaluation (399 images), Original is 126/399. Blur / known-kernel
Wiener / DeepDeblur correct counts are 119/128/113 for 3x3, 99/119/102 for
5x5, and 35/77/48 for 9x9. Wiener uses actual saved kernels and frozen K=0.01.
DeepDeblur uses official pretrained GOPRO_L1 without training or fine-tuning.

For the previously inspected Campus adaptation holdout (41 pairs), Reference,
Blur, DeepDeblur, forced Wiener and fallback Wiener have 31, 13, 12, 15 and
13 correct results. Corrected K selection uses **forced restoration** of the
20 development pairs: K=0.003/0.01/0.03/0.1 gives 2/3/3/3 correct and corpus
CER 65/75, 59/75, 57/75, 54/75. K=0.1 wins the CER tie-break.
K did not change; the correction changed the selection evidence, not restored
images or OCR outcomes. All candidates remain worse than development Blur
(6/20). Reliability fallback occurs on 40/41 holdout and 60/61 total pairs;
fallback must not be described as successful restoration.

Combined Stage 2 evaluation correct counts are 18/7/35 for SVHN
bypass/Wiener/CNN, and 2/2/2/2 for Campus bypass/forced-Wiener/fallback-Wiener/CNN.
These measure Stage 2 recognition effects, not complete Hybrid performance.
Stage 1 reuse notes for Campus 137a and 149a and the 16 byte-identical extra
SVHN upload copies remain in the logs.

## Split differences and evaluation limitations

- The historical SVHN split exactly matches Perspective: all 499 source IDs and
  all 100 development / 399 evaluation assignments are identical.
- Campus has the same 61 source IDs and a 20/41 split in both experiments, but
  **20 IDs have different assignments**.
  Motion dev / Perspective eval: 137, 151, 544, 3967, 3969, 4067, 4130, 9475,
  9525, 9605.
  Motion eval / Perspective dev: 3010, 3224, 3855, 4150, 4180, 4197, 9221,
  9245, 9257, 9330.
- **Combined Stage 2 uses Motion Blur's Campus split; the team's final Stage 3
  uses Perspective's Campus split.** Stage 3 predictions are outside this
  archive; check its final statistics in the other member's submission.
  Do not treat these differently assigned evaluation subsets as identical.
- verification/perspective_*_split.csv are repository snapshots used in this
  audit, with source URLs and Git blob hashes in perspective_sources.json.
  No historical split was changed.
- SVHN crops come from the training set and were used in OCR diagnostics.
  The 399 images were held out only for Wiener K selection, not an untouched
  or official SVHN test set.
- Campus data and its adaptation holdout had already been inspected. The
  K correction is exploratory. Combined evaluation inherits these development
  data limitations.
- Reference crops are received observations, not guaranteed degradation-free
  truth. Known-kernel Wiener uses kernel information unavailable to the CNN.

## Lightweight verification

From this directory, with Python 3.9 or newer:

    python -B verification/verify_metrics.py

Optionally regenerate only the derived audit reports:

    python -B verification/verify_metrics.py --output-dir verification

Only Python's standard library is used. The script checks file hashes, sample
sets, string GT (including SVHN 2785 = "04"), raw/normalized predictions,
exact matches, corpus CER, normal empty outputs, paired fixed/broken counts,
forced-output Campus K selection, split differences and saved summaries.
It verifies all 61 archived PSFs against the saved candidate table.
No GPU, Tesseract, packages, weights, original images or network is required.

Execution-error rows and inconsistencies fail verification; denominators are
never silently reduced. Corpus CER is total edits / total GT characters, not
mean per-image CER. This validates recorded results, not pixel-level correctness
of external images.

## External assets

- [Original SVHN data](https://drive.google.com/drive/folders/1LXw7H4vPocEM-m5zEqGzUARi44L6uqdn):
  svhn_motion_controlled_20261126T074250_447831Z_801397/.
- [Native-size strengths and manifest](https://drive.google.com/drive/folders/1YShjqdSqtFit4Hm8GcwK5mI067XRyJZJ):
  svhn_motion_strengths_20261126T083618_085161Z_f91912/.
  The existing motion_blur/svhn_controlled_input_list.csv contains the audited
  source/GT mapping. Do not substitute another 499-image cohort.
- Campus uses the prepared
  campus_motion_roi_v2_work_20261126T064108_193357Z_180182/dataset/ directory
  recorded in source configuration and campus/source/source_pairs.csv.
  Request access from the project owner if these Drive assets are not visible.
  Do not apply source-image bounding boxes again to existing ROIs.
- [Combined shared folder](https://drive.google.com/drive/folders/18vjHKgipzpImBmkdNXXO-aYLbpEC4227)
  and [final Stage 2 handoff](https://drive.google.com/drive/folders/13mEgx1q3ujSRBe-KswOcie2M_vO_LeyM).
  Configure the actual mount location; a shared shortcut can resolve outside
  the ordinary MyDrive path.
- [Official DeepDeblur repository](https://github.com/SeungjunNah/DeepDeblur-PyTorch),
  commit e92dc7c3337127887da617ffe819b49cb022fd81.
  Download [official GOPRO_L1](https://drive.google.com/file/d/1AfZhyUXEA8_UdZco9EdtpWjTBAb8BbWv/view);
  checkpoint model-1000.pt has SHA-256
  8d02a04244f0f54ba645834b6726eafa4348e88df870a31a8ccb037e63ea0e49.
  Check model_provenance.json; do not substitute REDS or AMP weights.

Dataset images, restored images, OCR inputs, weights, cepstrum arrays and caches
are intentionally excluded. No Drive sharing permissions were changed.
verification/security_scan.json records the credential/path scan.
Staging, committing and pushing remain manual steps.
