# Stage 2: motion deblurring

Entry point: [combined_stage2_deblur_colab.ipynb](combined_stage2_deblur_colab.ipynb).
This complements the existing `02_combined.ipynb` Stage 3 evaluation. Keep all
branches separate until the team's explicitly defined downstream selection/evaluation.

## Inputs and execution

Run locally edited notebook cells on a Colab GPU runtime. Configure `COMBINED_DIR`
to the actual mounted shared folder. The author's shortcut is
`/content/drive/MyDrive/ECE253dataset/combined`; another member may use
`/content/drive/MyDrive/253/combined`. Do not assume these paths are interchangeable.

The inputs are `svhn/1_lowlight/` (499 listed PNGs) and `campus/1_lowlight/`
(61 listed PNGs), each with `lowlight_log.csv` and `lowlight_run_info.json`.
The notebook embeds the audited ID/GT mapping and the existing 100/399 and 20/41
splits. Do not infer GT from filenames. Stage 1 campus 137a and 149a reuse earlier
Zero-DCE results and remain included with provenance notes.

The completed input audit found 16 extra byte-identical SVHN upload copies. They
were reported and preserved outside the explicit 499-image log cohort. The notebook
does not silently deduplicate or substitute missing listed inputs.

## Frozen branches

| Dataset | Branch | Definition |
|---|---|---|
| Both | bypass | Reference current Stage 1 files directly |
| SVHN | wiener | Rebuilt float32 9x9 +18 degree generating kernel; K=0.01 |
| Campus | wiener_forced | Re-estimate one cepstral candidate from each current Stage 1 image; K=0.1 |
| Campus | wiener_fallback | Same candidate and K; original reliability rule; copy Stage 1 bytes if unreliable |
| Both | cnn | Pinned official GOPRO_L1 FP32 inference |

The combined SVHN generating operator used `BORDER_REFLECT`; restoration retains
the previously validated fixed 32-pixel `REFLECT_101` padding. Perspective, gamma,
noise and nonlinear Zero-DCE mean the current input does not satisfy an exact linear
blur model, even though the generating motion PSF is known. It is not a guaranteed
performance upper bound. Campus estimates never consume GT, Reference or OCR scores.

## Stage 3 handoff

Completed results are in the shared `combined` folder under
`stage2_deblur_20261202T021916_FINAL_HANDOFF`:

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

Use `path_relative_to_combined` from the updated `handoff_manifest.csv` joined to
your own `COMBINED_DIR`. Each image branch preserves filename, width/height and RGB
uint8 PNG format. OCR inputs are grayscale height-128 intermediates and are not
the Stage 3 image interface. Bypass points directly to Stage 1.

Frozen historical logs retain their original timestamp run name; consult
`path_relocation.json` when resolving those historical absolute paths. The final
handoff manifest already contains the renamed paths. `ARCHIVE_*` folders are early
checks, not the final image handoff.

The saved run contains 1,181 recovery/fallback PNGs and 1,741 OCR/handoff rows,
with zero unresolved execution errors in the completed audit. This is Stage 2's
effect on OCR; full Hybrid performance belongs to the separate Stage 3 evaluation.
No OCR, restoration, model training or parameter search was rerun for this code upload.

Source review files are in `../motion_blur/code/`; the notebook embeds the required
implementations and audited mappings and does not depend on downloading local files
from the author's Windows computer. See `../motion_blur/README.md` for protocol D,
model provenance, environment and development-set limitations.
