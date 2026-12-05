"""Slide-style figure for Low Illumination results, matching the Perspective Distortion slide layout.
Reads results_lowlight/summary.csv and per_image_predictions.csv (measured values only)."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results_lowlight")
S = {r["method"]: r for r in csv.DictReader(open(res / "summary.csv"))}
P = list(csv.DictReader(open(res / "per_image_predictions.csv")))
n = int(S["raw"]["n"])
all_wrong = sum(all(r[f"{m}_correct"] == "0" for m in ("raw", "clahe", "zerodce")) for r in P)
broke_blank = sum(1 for r in P if r["raw_correct"] == "1" and r["clahe_correct"] == "0" and r["clahe_pred"] == "")

NAVY, BAR_GRAY, TRACK, INK, INK2, RULE = "#2e4d8f", "#a3abb8", "#e3e6ea", "#111111", "#555555", "#c9ced6"
plt.rcParams.update({"font.family": "Carlito", "font.size": 14})

fig = plt.figure(figsize=(13.333, 7.5), dpi=150, facecolor="white")
T = lambda x, y, s, **k: fig.text(x, y, s, **k)

# title + rule
T(0.04, 0.885, "Preliminary Results 4: Low Illumination", fontsize=38, color=INK, va="baseline")
fig.add_artist(Rectangle((0.0, 0.84), 0.86, 0.008, color=NAVY, transform=fig.transFigure))
T(0.04, 0.785, f"{n} low-light crops (same crop for all 3 conditions)  |  Tesseract OCR 5.5.3",
  fontsize=17, color=INK, va="center")

# left: exact-match accuracy as track bars
T(0.04, 0.70, "Exact-match accuracy", fontsize=22, color=NAVY, weight="bold", va="center")
rows = [("Raw input", "raw", BAR_GRAY), ("CLAHE (LAB L, 2.0, 8×8)", "clahe", BAR_GRAY),
        ("Zero-DCE (Epoch99)", "zerodce", NAVY)]
x0, w, h = 0.255, 0.215, 0.032
for i, (lab, m, col) in enumerate(rows):
    y = 0.585 - i * 0.14
    acc, c = float(S[m]["accuracy"]), int(S[m]["correct"])
    T(0.04, y, lab, fontsize=16, color=INK, va="center")
    fig.add_artist(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.004",
                                  fc=TRACK, ec="none", transform=fig.transFigure))
    fig.add_artist(FancyBboxPatch((x0, y - h / 2), max(w * acc, 0.006), h,
                                  boxstyle="round,pad=0,rounding_size=0.004",
                                  fc=col, ec="none", transform=fig.transFigure))
    T(x0 + w + 0.012, y, f"{acc*100:.1f}% ({c}/{n})", fontsize=16, color=INK, weight="bold", va="center")

# divider
fig.add_artist(plt.Line2D([0.585, 0.585], [0.13, 0.73], color=RULE, lw=1.2))

# right: change vs raw table
rx = [0.61, 0.735, 0.835, 0.925]
T(rx[0], 0.70, "Change vs. raw input", fontsize=22, color=NAVY, weight="bold", va="center")
hy = 0.615
for x, s in zip(rx, ["Method", "Fixed", "Broke", "Δ acc."]):
    T(x, hy, s, fontsize=15, color=NAVY, weight="bold", va="center")
fig.add_artist(plt.Line2D([rx[0], 0.985], [hy - 0.03] * 2, color=INK2, lw=1))
for i, (lab, m) in enumerate([("CLAHE", "clahe"), ("Zero-DCE", "zerodce")]):
    y = hy - 0.08 - i * 0.075
    d = float(S[m]["delta_pp"])
    cells = [lab, S[m]["fixed_raw_errors"], S[m]["new_errors_vs_raw"], f"{d:+.1f} pp"]
    for j, (x, s) in enumerate(zip(rx, cells)):
        T(x, y, s, fontsize=16, color=INK, va="center", weight="bold" if j == 3 else "normal")

# key findings
ky = 0.40
T(rx[0], ky, "Key findings", fontsize=22, color=NAVY, weight="bold", va="center")
c_raw, c_cl, c_z = (int(S[m]["correct"]) for m in ("raw", "clahe", "zerodce"))
bul = [
    f"• CLAHE lowered accuracy ({c_raw}/{n} → {c_cl}/{n}): it broke\n   {S['clahe']['new_errors_vs_raw']} correct raw reads"
    f" ({broke_blank} became blank).",
    f"• Zero-DCE gave a small net gain:\n   {c_raw}/{n} → {c_z}/{n} ({float(S['zerodce']['delta_pp']):+.1f} pp).",
    f"• {all_wrong}/{n} crops fail under all three conditions.",
]
yy = ky - 0.06
for b in bul:
    T(rx[0], yy, b, fontsize=15, color=INK, va="top", linespacing=1.15)
    yy -= 0.034 * (b.count("\n") + 1) + 0.03

# footnote
T(0.04, 0.04, "Development-set results; fixed/broke counted per image vs. the raw-input prediction. "
  "Crops resized to 128 px height before all conditions; blank OCR output counts as incorrect.",
  fontsize=12, color=INK2, va="center")

for ext in ("png", "svg"):
    fig.savefig(res / f"slide_low_illumination.{ext}", facecolor="white")
print("ok", all_wrong, broke_blank)
