# Stage 1: low-illumination enhancement

Entry point: [combined_stage1_lowlight.py](combined_stage1_lowlight.py) (Windows launcher:
[combined_stage1_lowlight_windows.cmd](combined_stage1_lowlight_windows.cmd)).
Author: Pengfei Zhu. Individual experiment and analysis: `../low_illumination/pengfei_low_illumination/`.

## Method

Original pretrained Zero-DCE (Guo et al., CVPR 2020), authors' `Zero-DCE_code/model.py`
and `snapshots/Epoch99.pth` (SHA-256 `a4395acb…3612`, 79,416 parameters, checked before
every run). One forward pass at full input resolution, 8 curve iterations, output
quantised as in the authors' test script (`x*255 + 0.5`, clamp, uint8). No resizing,
cropping, denoising or tuning. Large images run in overlapping 768 px tiles with a
32 px halo; this was verified pixel-identical to whole-image inference.

The method was selected in the individual experiment and was not changed after
seeing combined results. Zero-DCE is blind and reference-free: it uses no ground truth,
no clean reference and no knowledge of how the low light was produced.

## Inputs and execution

```text
SVHN    SVHN_all_artifacts/{source_id}_all_three.png     499 images
Campus  iphone_picture/All_3_Artifacts/{number}a.HEIC    61 images
```

Campus HEIC files are read with pillow-heif, `PIL.ImageOps.exif_transpose`, converted
to RGB at full resolution. Only files matching the patterns above are processed;
other files in the input folders are ignored.

```bash
git clone https://github.com/Li-Chongyi/Zero-DCE.git
pip install numpy pillow pillow-heif torch
python combined_stage1_lowlight.py --svhn-in <SVHN_all_artifacts> --campus-in <All_3_Artifacts> \
    --out-root <combined> --zerodce-code Zero-DCE/Zero-DCE_code --resume
```

On Windows, put the `Zero-DCE` clone next to the `.cmd` file and double-click it; it creates
a virtual environment, finds the `253` folder and runs or resumes each dataset.
`--resume` keeps finished outputs and redoes only missing or incomplete ones; without
it the script refuses to overwrite any existing output.

## Outputs

```text
combined/svhn/1_lowlight/{source_id}_all_three.png      499 PNGs
combined/campus/1_lowlight/{number}a.png                 61 PNGs
combined/{dataset}/1_lowlight/lowlight_log.csv           filename, status (ok/fallback), note
combined/{dataset}/1_lowlight/lowlight_run_info.json     method, checkpoint hash, versions
```

Lossless PNG, same stem and same width/height as the decoded input, RGB uint8. Every PNG
is reopened after saving and compared with the array written. If Zero-DCE fails on an
image, the decoded input is saved unchanged and logged as `fallback`.

Run result: **SVHN 499/499 ok, campus 61/61 ok, 0 fallbacks**; output counts match the inputs.
Campus ran on CPU in about 1.9 h and was interrupted once; `137a` and `149a` were kept from
the first run (`kept from earlier run` in the log). Copies of both logs are in
`results/stage1_lowlight/`. Images are not stored in the repository.

## Note for interpretation

Under protocol D on the single-artifact low-light sets, Zero-DCE did not improve exact-match
accuracy (SVHN eval 20.8% → 16.0%, McNemar p = 0.02; campus eval 70.7% → 68.3%, p = 1.00).
See `../low_illumination/pengfei_low_illumination/README.md`.
