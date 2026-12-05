#!/usr/bin/env python3
"""
ECE 253 Result 1 (Low Illumination) under team protocol D.

Per image: crop (campus full frames only, from manifest) -> resize to height 128 (aspect kept)
-> condition {raw | CLAHE (LAB L, clip 2.0, 8x8) | Zero-DCE Epoch99} -> grayscale (cv2, ITU-R 601)
-> Tesseract 5.3.4, -l eng --oem 1 --psm 7, whitelist 0123456789, no border.
Score: exact match after stripping whitespace (blank = wrong); corpus CER = edits / GT digits.

Inputs: a CSV with columns dataset,filename,path,gt,x,y,w,h,split  (split may be empty).
Outputs: per_image.csv, summary.csv (per dataset x subset x method), tests.csv, run_info.json
"""
import argparse, csv, hashlib, json, re, subprocess, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageOps
from scipy.stats import binomtest

METHODS = ["raw", "clahe", "zerodce"]
TESS = ["-l", "eng", "--oem", "1", "--psm", "7", "-c", "tessedit_char_whitelist=0123456789"]
EXPECT_TRAINEDDATA = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
EXPECT_CKPT = "a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_rgb(path, box):
    if str(path).lower().endswith((".heic", ".heif")):
        from pillow_heif import register_heif_opener
        register_heif_opener()
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), dtype=np.uint8)
    if box:
        x, y, w, h = box
        rgb = rgb[y:y + h, x:x + w]
    return np.ascontiguousarray(rgb)


def to_h128(rgb):
    h, w = rgb.shape[:2]
    if h == 128:
        return rgb  # protocol D: same height -> no resampling
    interp = cv2.INTER_AREA if h > 128 else cv2.INTER_CUBIC
    return cv2.resize(rgb, (max(1, round(w * 128 / h)), 128), interpolation=interp)


def clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    return cv2.cvtColor(cv2.merge([cv2.createCLAHE(2.0, (8, 8)).apply(L), A, B]), cv2.COLOR_LAB2RGB)


class ZeroDCE:
    def __init__(self, code, ckpt):
        import torch
        self.t = torch
        sys.path.insert(0, str(code))
        import model
        self.net = model.enhance_net_nopool()
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
        self.net.eval()

    def __call__(self, rgb):
        t = self.t
        x = t.from_numpy(rgb / 255.0).float().permute(2, 0, 1).unsqueeze(0)
        with t.no_grad():
            y = self.net(x)[1]
        return y[0].mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(t.uint8).numpy()


def ocr(exe, gray, tmp):
    cv2.imwrite(str(tmp), gray)
    r = subprocess.run([exe, str(tmp), "stdout", *TESS], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:200])
    return r.stdout.strip()


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--zerodce-code", required=True)
    ap.add_argument("--tesseract", default="tesseract")
    ap.add_argument("--tessdata", default="/usr/share/tesseract-ocr/5/tessdata")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "ocr_inputs").mkdir(exist_ok=True)

    ver = subprocess.run([a.tesseract, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    td = sha(Path(a.tessdata) / "eng.traineddata")
    if "5.3.4" not in ver or td != EXPECT_TRAINEDDATA:
        sys.exit(f"ABORT: protocol D needs Tesseract 5.3.4 + eng.traineddata {EXPECT_TRAINEDDATA[:8]}; got {ver} {td[:8]}")
    ckpt = Path(a.zerodce_code) / "snapshots" / "Epoch99.pth"
    if sha(ckpt) != EXPECT_CKPT:
        sys.exit("ABORT: checkpoint is not the authors' Epoch99.pth")
    dce = ZeroDCE(a.zerodce_code, ckpt)

    items = list(csv.DictReader(open(a.list, encoding="utf-8")))
    rows, fails = [], []
    for k, it in enumerate(items, 1):
        box = tuple(int(it[c]) for c in "xywh") if it.get("x") else None
        r = {"dataset": it["dataset"], "filename": it["filename"], "gt": it["gt"], "split": it.get("split", "")}
        try:
            base = to_h128(load_rgb(it["path"], box))
            r["ocr_wh"] = f"{base.shape[1]}x{base.shape[0]}"
            imgs = {"raw": base, "clahe": clahe(base), "zerodce": dce(base)}
        except Exception as ex:
            imgs = None; fails.append((it["filename"], "load", str(ex)))
        for m in METHODS:
            pred = ""
            if imgs is not None:
                try:
                    g = cv2.cvtColor(imgs[m], cv2.COLOR_RGB2GRAY)
                    if it["dataset"] == "campus":
                        cv2.imwrite(str(out / "ocr_inputs" / f"{Path(it['filename']).stem}_{m}.png"), g)
                    pred = ocr(a.tesseract, g, out / "tmp.png")
                except Exception as ex:
                    fails.append((it["filename"], m, str(ex)))
            r[f"{m}_pred"] = pred
            r[f"{m}_ok"] = int(pred != "" and pred == it["gt"])
            r[f"{m}_edits"] = lev(pred, it["gt"])
        rows.append(r)
        if k % 50 == 0 or k == len(items):
            print(f"{k}/{len(items)}", flush=True)

    keys = list(rows[0])
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    summ, tests = [], []
    for ds in sorted({r["dataset"] for r in rows}):
        for sub in ["all", "dev", "eval"]:
            R = [r for r in rows if r["dataset"] == ds and (sub == "all" or r["split"] == sub)]
            if not R:
                continue
            n = len(R); digits = sum(len(r["gt"]) for r in R)
            ok = {m: np.array([r[f"{m}_ok"] for r in R], bool) for m in METHODS}
            for m in METHODS:
                kk = int(ok[m].sum()); lo, hi = wilson(kk, n)
                summ.append({"dataset": ds, "subset": sub, "method": m, "n": n, "correct": kk,
                             "acc_pct": round(100 * kk / n, 1), "wilson_lo": round(100 * lo, 1), "wilson_hi": round(100 * hi, 1),
                             "cer_pct": round(100 * sum(r[f"{m}_edits"] for r in R) / digits, 1),
                             "blank": sum(r[f"{m}_pred"] == "" for r in R),
                             "fixed_vs_raw": "" if m == "raw" else int((~ok["raw"] & ok[m]).sum()),
                             "broke_vs_raw": "" if m == "raw" else int((ok["raw"] & ~ok[m]).sum()),
                             "delta_pp": round(100 * (ok[m].mean() - ok["raw"].mean()), 1)})
            for A, Bm in [("raw", "clahe"), ("raw", "zerodce"), ("clahe", "zerodce")]:
                b01 = int((~ok[A] & ok[Bm]).sum()); b10 = int((ok[A] & ~ok[Bm]).sum())
                p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
                tests.append({"dataset": ds, "subset": sub, "A": A, "B": Bm, "A_wrong_B_right": b01,
                              "A_right_B_wrong": b10, "mcnemar_exact_p": round(p, 4)})
    for name, data in [("summary.csv", summ), ("tests.csv", tests)]:
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    json.dump({"tesseract": ver, "traineddata_sha256": td, "checkpoint_sha256": EXPECT_CKPT,
               "tesseract_args": TESS, "failures": fails, "n_items": len(rows)},
              open(out / "run_info.json", "w"), indent=2)
    for s in summ:
        print(s)
    for t in tests:
        print(t)
    print("failures:", fails)


if __name__ == "__main__":
    main()
