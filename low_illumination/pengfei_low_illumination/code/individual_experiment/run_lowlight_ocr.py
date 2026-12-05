#!/usr/bin/env python3
"""
ECE 253 - Artifact 1: Low Illumination
OCR exact-match comparison on the same labeled low-light crops under three conditions:
  raw      : unenhanced low-light crop
  clahe    : CLAHE on LAB L channel, clipLimit=2.0, tileGridSize=(8, 8)
  zerodce  : original pretrained Zero-DCE (Li et al., CVPR 2020), authors' Epoch99.pth

OCR: tesseract <img> stdout -l eng --oem 1 --psm 7 -c tessedit_char_whitelist=0123456789
Scoring: correct iff pred.strip() == gt (string compare; leading zeros kept; blank = wrong).
Every image counts in every method's denominator; any load/enhance/OCR failure is
recorded and scored as incorrect.

Inputs (pick one):
  (a) naming convention: files like 4150l.jpg in --data (low-light = suffix 'l'),
      ground truth = the digit string before the suffix. Files are assumed already cropped.
  (b) --manifest CSV with columns: filename,gt[,x,y,w,h]
      gt is read as a string (leading zeros preserved). If x,y,w,h are present the
      crop box is applied (in pixels, after EXIF orientation is applied).

Outputs in --out:
  per_image_predictions.csv, summary.csv, run_info.json, run_log.txt,
  accuracy_chart.png (+ .svg), representative_example.png, crops/<condition>/*.png
"""
import argparse, csv, hashlib, json, os, platform, re, subprocess, sys, traceback
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageOps

METHODS = ["raw", "clahe", "zerodce"]
LABELS = {"raw": "Raw input", "clahe": "CLAHE (LAB L, 2.0, 8×8)", "zerodce": "Zero-DCE (Epoch99)"}
TESS_ARGS = ["-l", "eng", "--oem", "1", "--psm", "7", "-c", "tessedit_char_whitelist=0123456789"]
CONVENTION = re.compile(r"^(\d+)l\.(jpe?g|png|heic|heif|tif?f|bmp)$", re.IGNORECASE)

LOG = []
def log(msg):
    print(msg); LOG.append(msg)


# ---------------------------------------------------------------- inputs
def load_items(args):
    data = Path(args.data)
    items = []
    if args.manifest:
        with open(args.manifest, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                box = None
                if all(row.get(k, "").strip() for k in ("x", "y", "w", "h")):
                    box = tuple(int(float(row[k])) for k in ("x", "y", "w", "h"))
                items.append({"filename": row["filename"].strip(),
                              "gt": row["gt"].strip(), "box": box})
        log(f"Manifest: {len(items)} rows from {args.manifest}")
    else:
        for p in sorted(data.iterdir()):
            m = CONVENTION.match(p.name)
            if m:
                items.append({"filename": p.name, "gt": m.group(1), "box": None})
        skipped = [p.name for p in sorted(data.iterdir()) if p.is_file() and not CONVENTION.match(p.name)]
        log(f"Naming convention: {len(items)} low-light files matched; {len(skipped)} other files ignored")
    if not items:
        sys.exit("ERROR: no labeled low-light images found. Provide --manifest or files named like 4150l.jpg")
    names = [it["filename"] for it in items]
    if len(set(names)) != len(names):
        sys.exit("ERROR: duplicate filenames in input list")
    for it in items:
        if not re.fullmatch(r"\d+", it["gt"]):
            sys.exit(f"ERROR: ground truth for {it['filename']} is not a digit string: {it['gt']!r}")
    return items


def read_rgb(path, box):
    if path.suffix.lower() in (".heic", ".heif"):
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            raise RuntimeError("HEIC input needs: pip install pillow-heif")
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    rgb = np.asarray(im, dtype=np.uint8)
    if box:
        x, y, w, h = box
        H, W = rgb.shape[:2]
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > W or y + h > H:
            raise RuntimeError(f"crop box {box} outside image {W}x{H}")
        rgb = rgb[y:y + h, x:x + w]
    return np.ascontiguousarray(rgb)


def resize_height(rgb, target):
    """Shared size normalisation applied to the low-light crop BEFORE any condition."""
    if not target or rgb.shape[0] == target:
        return rgb
    h, w = rgb.shape[:2]
    interp = cv2.INTER_AREA if target < h else cv2.INTER_CUBIC
    return np.ascontiguousarray(cv2.resize(rgb, (max(1, round(w * target / h)), target), interpolation=interp))


# ---------------------------------------------------------------- enhancers
def clahe_lab(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    L2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(L)
    return cv2.cvtColor(cv2.merge([L2, A, B]), cv2.COLOR_LAB2RGB)


class ZeroDCE:
    """Mirrors Zero-DCE_code/lowlight_test.py from github.com/Li-Chongyi/Zero-DCE."""
    def __init__(self, repo_code_dir, ckpt):
        import torch
        self.torch = torch
        sys.path.insert(0, str(repo_code_dir))
        import model  # authors' model.py (enhance_net_nopool)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = model.enhance_net_nopool().to(self.device)
        state = torch.load(ckpt, map_location=self.device)
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self.n_tensors = len(state)

    def _run(self, x):
        with self.torch.no_grad():
            _, enhanced, _ = self.net(x)
        return enhanced

    def __call__(self, rgb, tile=768, halo=32):
        """Full-resolution inference. Large images are processed in overlapping tiles:
        the network is 7 stride-1 3x3 convs (receptive radius 7 px) + per-pixel curves,
        so a halo >= 8 px makes tiled output identical to whole-image output."""
        torch = self.torch
        x = torch.from_numpy(rgb / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(self.device)
        H, W = rgb.shape[:2]
        if H * W <= tile * tile * 2:
            enhanced = self._run(x)
        else:
            enhanced = torch.empty_like(x)
            for y0 in range(0, H, tile):
                for x0 in range(0, W, tile):
                    y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
                    ya, xa = max(0, y0 - halo), max(0, x0 - halo)
                    yb, xb = min(H, y1 + halo), min(W, x1 + halo)
                    e = self._run(x[:, :, ya:yb, xa:xb])
                    enhanced[:, :, y0:y1, x0:x1] = e[:, :, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
        # same quantisation as torchvision.utils.save_image
        out = enhanced[0].mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
        return np.ascontiguousarray(out)


# ---------------------------------------------------------------- OCR
def tesseract_version(exe):
    r = subprocess.run([exe, "--version"], capture_output=True, text=True)
    text = (r.stdout + r.stderr).strip()
    m = re.search(r"tesseract\s+v?(\d+\.\d+\.\d+)", text, re.IGNORECASE)
    return (m.group(1) if m else None), text


def ocr(exe, img_path):
    r = subprocess.run([exe, str(img_path), "stdout", *TESS_ARGS],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"tesseract exit {r.returncode}: {r.stderr.strip()[:300]}")
    return r.stdout


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- chart
def make_chart(summary, n, tess_ver, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
    COL = {"raw": "#9a9993", "clahe": "#2a78d6", "zerodce": "#2a78d6"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})

    fig = plt.figure(figsize=(13.333, 7.5), dpi=150, facecolor=SURF)
    fig.text(0.04, 0.93, "Exact-match OCR accuracy on low-light building-number crops",
             fontsize=22, color=INK, weight="bold")
    fig.text(0.04, 0.885, f"n = {n} labeled crops per condition  ·  Tesseract {tess_ver}  "
             "(--oem 1 --psm 7, digit whitelist)  ·  crops resized to 128 px tall", fontsize=13.5, color=INK2)

    ax = fig.add_axes([0.20, 0.14, 0.40, 0.66], facecolor=SURF)
    order = METHODS[::-1]  # raw on top
    rows = {r["method"]: r for r in summary}
    ys = np.arange(len(order))
    accs = [rows[m]["accuracy"] * 100 for m in order]
    ax.barh(ys, accs, height=0.56, color=[COL[m] for m in order], zorder=2)
    for y, m in zip(ys, order):
        r = rows[m]
        ax.text(r["accuracy"] * 100 + 1.5, y, f"{r['accuracy']*100:.1f}%  ({r['correct']}/{r['n']})",
                va="center", ha="left", fontsize=15, color=INK, weight="bold")
    ax.set_yticks(ys, [LABELS[m] for m in order], fontsize=14, color=INK)
    ax.set_xlim(0, 130)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], color=INK2, fontsize=12)
    ax.xaxis.grid(True, color=GRID, lw=1, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 100); ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", color=MUTED)
    ax.set_xlabel("Exact-match accuracy", color=INK2, fontsize=13)
    ax.xaxis.set_label_coords(100 / 130 / 2, -0.09)

    # right-hand table: change vs raw
    tx = [0.64, 0.765, 0.855, 0.945]
    hy = 0.75
    heads = ["Method", "Raw errors\nfixed", "New errors\nintroduced", "Δ accuracy\n(pp)"]
    for x, h in zip(tx, heads):
        fig.text(x, hy, h, fontsize=12.5, color=INK2, weight="bold",
                 ha="left" if x == tx[0] else "center", va="bottom")
    fig.add_artist(plt.Line2D([tx[0], 0.98], [hy - 0.015] * 2, color=MUTED, lw=1))
    short = {"raw": "Raw input", "clahe": "CLAHE", "zerodce": "Zero-DCE"}
    for i, m in enumerate(METHODS):
        y = hy - 0.09 - i * 0.085
        r = rows[m]
        cells = [short[m], "—", "—", "baseline"] if m == "raw" else \
                [short[m], f"{r['fixed_raw_errors']}", f"{r['new_errors_vs_raw']}", f"{r['delta_pp']:+.1f}"]
        for x, c in zip(tx, cells):
            fig.text(x, y, c, fontsize=15, color=INK if m != "raw" else INK2,
                     ha="left" if x == tx[0] else "center", va="center")
        fig.add_artist(plt.Line2D([tx[0], 0.98], [y - 0.042] * 2, color=GRID, lw=1))
    fig.text(tx[0], hy - 0.09 - 3 * 0.085 + 0.0, "Counts are per image vs. the raw-input prediction\n"
             "on the same crop. Blank OCR output counts as wrong.",
             fontsize=11, color=MUTED, va="top")

    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"accuracy_chart.{ext}", facecolor=SURF)
    plt.close(fig)


def make_example(row, crops_dir, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), dpi=150, facecolor="#fcfcfb")
    stem = Path(row["filename"]).stem
    for ax, m in zip(axs, METHODS):
        p = crops_dir / m / f"{stem}.png"
        if p.exists():
            ax.imshow(np.asarray(Image.open(p)))
        pred = row[f"{m}_pred"]
        ok = row[f"{m}_correct"] == "1"
        ax.set_title(f"{LABELS[m]}\nOCR: \"{pred}\"  {'✓' if ok else '✗'}", fontsize=12)
        ax.axis("off")
    fig.suptitle(f"Ground truth: {row['gt']}", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "representative_example.png", facecolor="#fcfcfb")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with low-light images")
    ap.add_argument("--manifest", help="CSV: filename,gt[,x,y,w,h]")
    ap.add_argument("--zerodce-code", required=True, help="path to Zero-DCE/Zero-DCE_code (contains model.py)")
    ap.add_argument("--ckpt", help="Epoch99.pth (default: <zerodce-code>/snapshots/Epoch99.pth)")
    ap.add_argument("--tesseract", default="tesseract", help="tesseract executable")
    ap.add_argument("--expect-tesseract", default="5.5.3")
    ap.add_argument("--out", default="results_lowlight")
    ap.add_argument("--height", type=int, default=128,
                    help="resize every crop to this height (aspect kept) before all conditions; 0 = native")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    crops = out / "crops"
    for m in METHODS:
        (crops / m).mkdir(parents=True, exist_ok=True)

    # --- verify OCR version
    ver, ver_text = tesseract_version(args.tesseract)
    log(f"Tesseract: {ver_text.splitlines()[0] if ver_text else 'NOT FOUND'}")
    if ver != args.expect_tesseract:
        sys.exit(f"ABORT: Tesseract version {ver} != required {args.expect_tesseract}")
    langs = subprocess.run([args.tesseract, "--list-langs"], capture_output=True, text=True)
    if "eng" not in (langs.stdout + langs.stderr).split():
        sys.exit("ABORT: 'eng' traineddata not installed for this tesseract")

    # --- verify checkpoint
    code_dir = Path(args.zerodce_code)
    ckpt = Path(args.ckpt) if args.ckpt else code_dir / "snapshots" / "Epoch99.pth"
    if ckpt.name != "Epoch99.pth" or not ckpt.is_file():
        sys.exit(f"ABORT: checkpoint must be the authors' Epoch99.pth; got {ckpt}")
    ck_hash = sha256(ckpt)
    dce = ZeroDCE(code_dir, ckpt)  # strict=True load: aborts on any key/shape mismatch
    log(f"Zero-DCE checkpoint: {ckpt}  sha256={ck_hash}  "
        f"tensors={dce.n_tensors} params={dce.n_params} (expected 79416) device={dce.device}")
    if dce.n_params != 79416:
        log("WARNING: parameter count differs from the original Zero-DCE (79,416)")

    items = load_items(args)
    data = Path(args.data)
    enhancers = {"raw": lambda x: x, "clahe": clahe_lab, "zerodce": dce}

    rows, failures = [], []
    for it in items:
        stem = Path(it["filename"]).stem
        row = {"filename": it["filename"], "gt": it["gt"],
               "crop_box": "" if not it["box"] else "x=%d y=%d w=%d h=%d" % it["box"]}
        try:
            rgb = read_rgb(data / it["filename"], it["box"])
            row["orig_crop_wh"] = f"{rgb.shape[1]}x{rgb.shape[0]}"
            rgb = resize_height(rgb, args.height)
            row["crop_wh"] = f"{rgb.shape[1]}x{rgb.shape[0]}"
        except Exception as e:
            rgb = None
            row["crop_wh"] = row["orig_crop_wh"] = ""
            failures.append((it["filename"], "load", str(e)))
        for m in METHODS:
            pred, err = "", ""
            if rgb is None:
                err = "image load failed"
            else:
                try:
                    img = enhancers[m](rgb)
                    if img.shape != rgb.shape:
                        raise RuntimeError(f"size changed {rgb.shape}->{img.shape}")
                    p = crops / m / f"{stem}.png"
                    Image.fromarray(img).save(p)  # lossless, same crop & dims for all
                    pred = ocr(args.tesseract, p).strip()
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    failures.append((it["filename"], m, err))
            row[f"{m}_pred"] = pred
            row[f"{m}_correct"] = "1" if (pred != "" and pred == it["gt"]) else "0"
            row[f"{m}_error"] = err
        rows.append(row)
        log(f"{it['filename']:>24}  gt={it['gt']:<8} " +
            "  ".join(f"{m}={row[m+'_pred']!r}" for m in METHODS))

    n = len(rows)
    fields = ["filename", "gt", "crop_box", "orig_crop_wh", "crop_wh"] + \
             [f"{m}_{k}" for m in METHODS for k in ("pred", "correct", "error")]
    with open(out / "per_image_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    raw_ok = [r["raw_correct"] == "1" for r in rows]
    raw_acc = sum(raw_ok) / n
    summary = []
    for m in METHODS:
        ok = [r[f"{m}_correct"] == "1" for r in rows]
        c = sum(ok)
        summary.append({
            "method": m, "n": n, "correct": c, "accuracy": c / n,
            "blank_outputs": sum(1 for r in rows if r[f"{m}_pred"] == "" and not r[f"{m}_error"]),
            "failures": sum(1 for r in rows if r[f"{m}_error"]),
            "fixed_raw_errors": "" if m == "raw" else sum(1 for a, b in zip(raw_ok, ok) if not a and b),
            "new_errors_vs_raw": "" if m == "raw" else sum(1 for a, b in zip(raw_ok, ok) if a and not b),
            "delta_pp": 0.0 if m == "raw" else round((c / n - raw_acc) * 100, 2),
        })
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader()
        w.writerows([{**s, "accuracy": f"{s['accuracy']:.4f}"} for s in summary])

    # representative example: raw wrong & most enhancements right; else any disagreement
    def score(r):
        dis = len({r[f"{m}_pred"] for m in METHODS}) > 1
        fixed = sum(r[f"{m}_correct"] == "1" for m in ("clahe", "zerodce"))
        return (r["raw_correct"] == "0" and fixed > 0, fixed, dis)
    ex = max(rows, key=lambda r: (score(r), -rows.index(r)))
    make_example(ex, crops, out)
    make_chart(summary, n, ver, out)

    info = {"tesseract_version": ver, "tesseract_version_text": ver_text,
            "tesseract_args": TESS_ARGS, "checkpoint": str(ckpt), "checkpoint_sha256": ck_hash,
            "zerodce_params": dce.n_params, "device": str(dce.device),
            "opencv": cv2.__version__, "crop_height_px": args.height, "python": platform.python_version(),
            "n_images": n, "failures": failures,
            "representative_example": {k: ex[k] for k in ("filename", "gt", "raw_pred", "clahe_pred", "zerodce_pred")}}
    import torch; info["torch"] = torch.__version__
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    log("\n=== SUMMARY ===")
    for s in summary:
        extra = "" if s["method"] == "raw" else \
            f"  fixed={s['fixed_raw_errors']} broke={s['new_errors_vs_raw']} Δ={s['delta_pp']:+.1f}pp"
        log(f"{s['method']:>8}: {s['correct']}/{n} = {s['accuracy']*100:.1f}%  "
            f"blank={s['blank_outputs']} failures={s['failures']}{extra}")
    log(f"Failures: {len(failures)}" + "".join(f"\n  {f}" for f in failures))
    log(f"Example: {ex['filename']} gt={ex['gt']} raw={ex['raw_pred']!r} "
        f"clahe={ex['clahe_pred']!r} zerodce={ex['zerodce_pred']!r}")
    (out / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
