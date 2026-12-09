"""SVHN low-light control experiment (report Table "Low illumination", rows Gamma only / Inverse gamma).

Two controls on the 399 SVHN evaluation crops, same OCR protocol D as protoD_lowlight.py
(crop -> resize to height 128 -> grayscale -> Tesseract 5.3.4, psm 7, digits only):
  gamma_only          : clean SVHN crop with y = x^2 only (no noise)
  exact_inverse_gamma : shared noisy low-light crop with the exact inverse x = sqrt(y)

Inputs: SVHN_all_artifacts (from the team Drive) with {id}_original.png and {id}_low_light.png,
perspective_distortion/csv/svhn_split.csv and selection_manifest.csv, and results/protocol_d/per_image.csv
(for the raw low-light prediction). Output: per_image_eval.csv and summary.csv in --out.

Example:
  python svhn_controls.py --svhn-dir SVHN_all_artifacts --repo ../../../.. \
      --per-image ../../results/protocol_d/per_image.csv --out ../../results/protocol_d/svhn_controls
"""
import argparse, csv, json, os, subprocess, tempfile

import cv2
import numpy as np
from PIL import Image
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--svhn-dir", required=True)
ap.add_argument("--repo", required=True, help="root of the team repository")
ap.add_argument("--per-image", required=True)
ap.add_argument("--tesseract", default="/usr/bin/tesseract")
ap.add_argument("--out", required=True)
a = ap.parse_args()

sel = {r["source_id"]: r["truth"] for r in csv.DictReader(open(f"{a.repo}/perspective_distortion/csv/selection_manifest.csv"))}
spl = {r["source_id"]: r["split"] for r in csv.DictReader(open(f"{a.repo}/perspective_distortion/csv/svhn_split.csv"))}
raw = {x["filename"].split("_")[0]: x for x in csv.DictReader(open(a.per_image)) if x["dataset"] == "svhn"}
ARGS = ["stdout", "-l", "eng", "--oem", "1", "--psm", "7", "-c", "tessedit_char_whitelist=0123456789"]
TMP = os.path.join(tempfile.mkdtemp(), "c.png")


def h128(img):
    h, w = img.shape[:2]
    if h == 128:
        return img
    return cv2.resize(img, (max(1, round(w * 128 / h)), 128),
                      interpolation=cv2.INTER_AREA if h > 128 else cv2.INTER_CUBIC)


def ocr(rgb):
    cv2.imwrite(TMP, cv2.cvtColor(h128(rgb), cv2.COLOR_RGB2GRAY))
    return subprocess.run([a.tesseract, TMP] + ARGS, capture_output=True, text=True).stdout.strip()


def lev(s, t):
    p = list(range(len(t) + 1))
    for i, cs in enumerate(s, 1):
        c = [i]
        for j, ct in enumerate(t, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (cs != ct)))
        p = c
    return p[-1]


rows = []
for sid, s in spl.items():
    if s != "eval":
        continue
    o = np.asarray(Image.open(f"{a.svhn_dir}/{sid}_original.png").convert("RGB")).astype(np.float64)
    l = np.asarray(Image.open(f"{a.svhn_dir}/{sid}_low_light.png").convert("RGB")).astype(np.float64)
    gamma_only = np.clip(np.round(255 * (o / 255) ** 2), 0, 255).astype(np.uint8)
    inverse = np.clip(np.round(255 * np.sqrt(np.clip(l, 0, 255) / 255)), 0, 255).astype(np.uint8)
    rows.append(dict(source_id=sid, gt=sel[sid], raw_pred=raw[sid]["raw_pred"].strip(),
                     gamma_only_pred=ocr(gamma_only), oracle_inverse_gamma_pred=ocr(inverse)))

os.makedirs(a.out, exist_ok=True)
with open(f"{a.out}/per_image_eval.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

n = len(rows); D = sum(len(r["gt"]) for r in rows)
ok = lambda r, k: r[k] != "" and r[k] == r["gt"]
names = {"raw_pred": "raw_low_light", "gamma_only_pred": "gamma_only_no_noise",
         "oracle_inverse_gamma_pred": "exact_inverse_gamma"}
out = []
for k, name in names.items():
    c = sum(ok(r, k) for r in rows)
    rec = dict(condition=name, n=n, correct=c, acc_pct=f"{100*c/n:.2f}",
               cer_pct=f"{100*sum(lev(r[k], r['gt']) for r in rows)/D:.2f}",
               blank=sum(r[k] == "" for r in rows), fixed_vs_raw="", broke_vs_raw="", mcnemar_exact_p_vs_raw="")
    if k != "raw_pred":
        f_ = sum((not ok(r, "raw_pred")) and ok(r, k) for r in rows)
        b_ = sum(ok(r, "raw_pred") and not ok(r, k) for r in rows)
        rec.update(fixed_vs_raw=f_, broke_vs_raw=b_, mcnemar_exact_p_vs_raw=f"{binomtest(f_, f_ + b_).pvalue:.5f}")
    out.append(rec)
with open(f"{a.out}/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(json.dumps(out, indent=1))
