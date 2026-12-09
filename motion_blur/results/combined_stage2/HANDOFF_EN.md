# Stage 2 team handoff

All native-size RGB PNG branches are listed in handoff_manifest.csv. Use a complete branch for Stage 3 perspective correction; do not select an image-specific winner by GT/OCR. Bypass references the existing Stage 1 files.
No perspective correction, model training, parameter search or automatic branch selection was performed. These are Stage 2 OCR effects, not final Hybrid performance. Existing dev/eval splits are reused and previously inspected.
SVHN: known float32 generation PSF, K=0.01 inherited without retuning. Campus: re-estimated current-image cepstral candidate, K=0.1, forced and reliability-fallback branches kept separate. Fallback is an exact Stage 1 PNG copy. CNN: pinned official GOPRO_L1 FP32, native RGB 0..255, full inference then 512/64 tiles only after CUDA OOM.
Generation REFLECT and fixed Wiener padding REFLECT_101 differ. Nonlinear low-light/Zero-DCE processing violates a simple linear blur model. No guarantee of an upper bound. Runtime device/timing details are in environment.json and logs; CPU/GPU times do not establish algorithmic speed superiority.
The generation rgb dtype was not independently confirmed and is recorded as unknown. Stage 1 campus 137a/149a were reused from an earlier Stage 1 run, as supplied. Outputs preserve the supplied Stage 1 native extent; no recropping.

| Dataset (eval) | Method | Correct / N | Exact-match | CER | Empty | Repaired / Damaged vs Stage 1 |
|---|---|---:|---:|---:|---:|---:|
| svhn | Stage 1 / bypass | 18/399 | 4.51% | 0.9414 | 327 | 0/0 |
| svhn | Known-kernel Wiener, K=0.01 | 7/399 | 1.75% | 0.9782 | 377 | 2/13 |
| svhn | Pretrained DeepDeblur GOPRO_L1 | 35/399 | 8.77% | 0.8530 | 255 | 23/6 |
| campus | Stage 1 / bypass | 2/41 | 4.88% | 0.8742 | 30 | 0/0 |
| campus | Estimated-kernel Wiener: forced candidate | 2/41 | 4.88% | 0.8805 | 29 | 0/0 |
| campus | Estimated-kernel Wiener + reliability fallback | 2/41 | 4.88% | 0.8742 | 30 | 0/0 |
| campus | Pretrained DeepDeblur GOPRO_L1 | 2/41 | 4.88% | 0.8616 | 28 | 0/0 |

Input audit: the SVHN directory contains 515 PNG files, including 16 extra (1) upload copies. All 16 were SHA-256 verified byte-identical to the corresponding Stage 1 log files and preserved in place. The explicit logged cohort remains 499; no missing files or sample exclusions. See logs/extra_upload_copies.csv. Final postflight audit verified all usable native PNG names, sizes, RGB modes and hashes, unchanged Stage 1 inputs, and independently recomputed metrics from raw OCR records. No new inference/OCR was performed during audit. Case categories with zero qualifying samples have no fabricated example.


## Folder rename for team handoff

Final folder: `stage2_deblur_20261202T021916_FINAL_HANDOFF`.
Use the updated `handoff_manifest.csv` for Stage 3 image paths. Drive folder/file IDs and links are unchanged. Frozen configs, caches, prediction logs and prior executed notebook outputs retain their original run names as provenance; `path_relocation.json` maps old paths to the new folder. This naming change did not rerun inference/OCR or alter results.

