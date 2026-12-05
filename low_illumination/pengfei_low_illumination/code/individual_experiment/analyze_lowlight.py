#!/usr/bin/env python3
"""
ECE 253 Artifact 1 (Low Illumination) - final-version analysis.

Reads the per-image predictions produced by run_lowlight_ocr.py and adds:
  * Wilson 95% CIs on exact-match accuracy
  * paired bootstrap 95% CIs on the accuracy change vs. raw
  * exact McNemar tests on paired correctness (raw-CLAHE, raw-ZeroDCE, CLAHE-ZeroDCE)
  * character error rate (Levenshtein edits / ground-truth digits; blank = all deletions)
  * error-type breakdown: correct / wrong digits (same length) / missing-or-extra digits / blank
  * accuracy by darkness tercile (mean luma of the raw 128 px crop)
  * crop-height sensitivity, if sweep result folders are given

Usage:
  python analyze_lowlight.py --main results_lowlight --sweep sweep/h64 sweep/h96 sweep/h128 sweep/h192 sweep/h256 --out final_analysis
"""
import argparse, csv, json, re
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.stats import binomtest

METHODS = ["raw", "clahe", "zerodce"]
NAME = {"raw": "Raw input", "clahe": "CLAHE", "zerodce": "Zero-DCE"}
COL = {"raw": "#8a8984", "clahe": "#eb6834", "zerodce": "#2e4d8f"}
INK, INK2, MUTED, GRID, SURF = "#111111", "#52514e", "#8a8984", "#e4e3df", "#ffffff"


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def err_type(pred, gt):
    if pred == gt:
        return "correct"
    if pred == "":
        return "blank"
    if len(pred) == len(gt):
        return "wrong_digits"
    return "length_error"


def mcnemar(a_ok, b_ok):
    """b01 = A wrong & B right ; b10 = A right & B wrong. Exact two-sided binomial on discordant pairs."""
    b01 = int(np.sum(~a_ok & b_ok))
    b10 = int(np.sum(a_ok & ~b_ok))
    n = b01 + b10
    p = binomtest(b01, n, 0.5).pvalue if n else 1.0
    return b01, b10, p


def load(path):
    rows = list(csv.DictReader(open(Path(path) / "per_image_predictions.csv", encoding="utf-8")))
    for r in rows:
        for m in METHODS:
            r[f"{m}_pred"] = r[f"{m}_pred"].strip()
            assert (r[f"{m}_pred"] == r["gt"]) == (r[f"{m}_correct"] == "1"), r["filename"]
    return rows


def luma(png):
    a = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64)
    return float((0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--sweep", nargs="*", default=[])
    ap.add_argument("--out", default="final_analysis")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    main_dir = Path(args.main)
    rows = load(main_dir)
    n = len(rows)
    ok = {m: np.array([r[f"{m}_correct"] == "1" for r in rows]) for m in METHODS}
    gt_digits = sum(len(r["gt"]) for r in rows)

    # ---------------- per-image table (extended)
    for r in rows:
        r["luma_raw"] = round(luma(main_dir / "crops" / "raw" / (Path(r["filename"]).stem + ".png")), 2)
        for m in METHODS:
            r[f"{m}_edits"] = lev(r[f"{m}_pred"], r["gt"])
            r[f"{m}_type"] = err_type(r[f"{m}_pred"], r["gt"])
    order = np.argsort([r["luma_raw"] for r in rows], kind="stable")
    bounds = np.array_split(order, 3)
    tercile_names = ["Darkest third", "Middle third", "Brightest third"]
    for t, idx in enumerate(bounds):
        for i in idx:
            rows[i]["darkness_tercile"] = tercile_names[t]
    keys = ["filename", "gt", "luma_raw", "darkness_tercile"] + \
           [f"{m}_{k}" for m in METHODS for k in ("pred", "correct", "edits", "type")]
    with open(out / "per_image_extended.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    # ---------------- method summary
    rng = np.random.default_rng(0)
    boot_idx = rng.integers(0, n, size=(args.boot, n))
    summ = []
    for m in METHODS:
        k = int(ok[m].sum()); lo, hi = wilson(k, n)
        edits = sum(r[f"{m}_edits"] for r in rows)
        types = {t: sum(r[f"{m}_type"] == t for r in rows) for t in ("correct", "wrong_digits", "length_error", "blank")}
        d = (ok[m].astype(float) - ok["raw"].astype(float))
        bd = d[boot_idx].mean(axis=1) * 100
        summ.append({
            "method": m, "n": n, "correct": k, "accuracy_pct": round(100 * k / n, 1),
            "wilson95_lo_pct": round(100 * lo, 1), "wilson95_hi_pct": round(100 * hi, 1),
            "delta_vs_raw_pp": round(100 * d.mean(), 1),
            "delta_boot95_lo_pp": "" if m == "raw" else round(float(np.percentile(bd, 2.5)), 1),
            "delta_boot95_hi_pp": "" if m == "raw" else round(float(np.percentile(bd, 97.5)), 1),
            "char_edits": edits, "gt_digits": gt_digits, "CER_pct": round(100 * edits / gt_digits, 1),
            "CER_nonblank_pct": round(100 * sum(r[f"{m}_edits"] for r in rows if r[f"{m}_pred"]) /
                                      max(1, sum(len(r["gt"]) for r in rows if r[f"{m}_pred"])), 1),
            "n_nonblank": sum(1 for r in rows if r[f"{m}_pred"]),
            **{f"n_{t}": v for t, v in types.items()},
        })
    with open(out / "method_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)

    # ---------------- paired tests
    tests = []
    for a, b in [("raw", "clahe"), ("raw", "zerodce"), ("clahe", "zerodce")]:
        b01, b10, p = mcnemar(ok[a], ok[b])
        tests.append({"A": a, "B": b, "A_wrong_B_right": b01, "A_right_B_wrong": b10,
                      "discordant": b01 + b10, "both_right": int(np.sum(ok[a] & ok[b])),
                      "both_wrong": int(np.sum(~ok[a] & ~ok[b])),
                      "mcnemar_exact_p": round(p, 4),
                      "holm_adjusted_p": None})
    ps = sorted(range(len(tests)), key=lambda i: tests[i]["mcnemar_exact_p"])
    running = 0.0
    for rank, i in enumerate(ps):
        adj = min(1.0, (len(tests) - rank) * tests[i]["mcnemar_exact_p"])
        running = max(running, adj)
        tests[i]["holm_adjusted_p"] = round(running, 4)
    with open(out / "paired_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0])); w.writeheader(); w.writerows(tests)

    # ---------------- darkness terciles
    dark = []
    for t, idx in enumerate(bounds):
        lum = [rows[i]["luma_raw"] for i in idx]
        rec = {"tercile": tercile_names[t], "n": len(idx),
               "luma_min": round(min(lum), 1), "luma_max": round(max(lum), 1)}
        for m in METHODS:
            rec[f"{m}_correct"] = int(ok[m][idx].sum())
            rec[f"{m}_acc_pct"] = round(100 * ok[m][idx].mean(), 1)
        rec["zerodce_fixed"] = int(np.sum(~ok["raw"][idx] & ok["zerodce"][idx]))
        rec["zerodce_broke"] = int(np.sum(ok["raw"][idx] & ~ok["zerodce"][idx]))
        rec["clahe_fixed"] = int(np.sum(~ok["raw"][idx] & ok["clahe"][idx]))
        rec["clahe_broke"] = int(np.sum(ok["raw"][idx] & ~ok["clahe"][idx]))
        dark.append(rec)
    with open(out / "darkness_terciles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dark[0])); w.writeheader(); w.writerows(dark)

    # ---------------- height sweep
    sweep = []
    for d in args.sweep:
        info = json.load(open(Path(d) / "run_info.json"))
        srows = load(d)
        h = int(info["crop_height_px"])
        rec = {"height_px": h, "n": len(srows), "failures": len(info["failures"])}
        for m in METHODS:
            k = sum(r[f"{m}_correct"] == "1" for r in srows)
            rec[f"{m}_correct"] = k
            rec[f"{m}_acc_pct"] = round(100 * k / len(srows), 1)
            rec[f"{m}_blank"] = sum(r[f"{m}_pred"] == "" for r in srows)
        sweep.append(rec)
    sweep.sort(key=lambda r: r["height_px"])
    if sweep:
        with open(out / "height_sensitivity.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep[0])); w.writeheader(); w.writerows(sweep)

    json.dump({"n": n, "gt_digits": gt_digits, "bootstrap_resamples": args.boot, "bootstrap_seed": 0,
               "summary": summ, "tests": tests, "darkness": dark, "sweep": sweep},
              open(out / "analysis.json", "w"), indent=2)
    make_figures(summ, tests, dark, sweep, n, out)
    for s in summ: print(s)
    for t in tests: print(t)
    for d in dark: print(d)
    for s in sweep: print(s)


# ====================================================================== figures
def make_figures(summ, tests, dark, sweep, n, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Carlito", "font.size": 14, "axes.edgecolor": MUTED,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})
    S = {s["method"]: s for s in summ}
    T = {(t["A"], t["B"]): t for t in tests}

    def frame(ax, keep_left=False):
        for s in ("top", "right") + (() if keep_left else ("left",)):
            ax.spines[s].set_visible(False)

    def save(fig, name):
        for ext in ("png", "svg"):
            fig.savefig(out / f"{name}.{ext}", facecolor=SURF, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)

    # ---- Fig 1: accuracy with Wilson CI + McNemar
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200, facecolor=SURF)
    ys = np.arange(3)[::-1]
    for y, m in zip(ys, METHODS):
        s = S[m]
        ax.barh(y, s["accuracy_pct"], height=0.55, color=COL[m], zorder=2)
        ax.errorbar(s["accuracy_pct"], y, xerr=[[s["accuracy_pct"] - s["wilson95_lo_pct"]],
                    [s["wilson95_hi_pct"] - s["accuracy_pct"]]], fmt="none", ecolor=INK, elinewidth=1.4,
                    capsize=5, zorder=3)
        ax.text(s["wilson95_hi_pct"] + 2, y, f"{s['accuracy_pct']:.1f}%  ({s['correct']}/{n})   "
                f"95% CI {s['wilson95_lo_pct']:.0f}–{s['wilson95_hi_pct']:.0f}%",
                va="center", fontsize=13, color=INK)
    ax.set_yticks(ys, [NAME[m] for m in METHODS], fontsize=15, color=INK)
    ax.set_xlim(0, 135); ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.xaxis.grid(True, color=GRID, zorder=0); frame(ax); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Exact-match accuracy (bars: Wilson 95% CI)")
    tc, tz = T[("raw", "clahe")], T[("raw", "zerodce")]
    ax.set_title(f"Exact-match OCR accuracy, n = {n} paired crops", loc="left", fontsize=17, color=INK, pad=26)
    ax.text(0, 1.04, f"McNemar exact test vs. raw (unadjusted):  CLAHE p = {tc['mcnemar_exact_p']:.3f} "
            f"({tc['A_wrong_B_right']} fixed / {tc['A_right_B_wrong']} broke),  Zero-DCE p = "
            f"{tz['mcnemar_exact_p']:.2f} ({tz['A_wrong_B_right']} fixed / {tz['A_right_B_wrong']} broke)",
            transform=ax.transAxes, fontsize=12.5, color=INK2)
    save(fig, "fig1_accuracy_ci")

    # ---- Fig 2: error breakdown (stacked)
    cats = [("n_correct", "Correct", "#2e4d8f", "white"), ("n_wrong_digits", "Wrong digit(s)", "#eb6834", INK),
            ("n_length_error", "Missing / extra digits", "#eda100", INK), ("n_blank", "Blank output", "#c3c7cf", INK)]
    fig, ax = plt.subplots(figsize=(10, 3.9), dpi=200, facecolor=SURF)
    for y, m in zip(ys, METHODS):
        left = 0
        for key, lab, c, tc_ in cats:
            v = S[m][key]
            if v:
                ax.barh(y, v, left=left, height=0.55, color=c, edgecolor=SURF, linewidth=2, zorder=2)
                if v >= 2:
                    ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=13, color=tc_, weight="bold")
            left += v
        ax.text(n + 1, y, f"CER {S[m]['CER_pct']:.1f}%", va="center", fontsize=13, color=INK)
    ax.set_yticks(ys, [NAME[m] for m in METHODS], fontsize=15, color=INK)
    ax.set_xlim(0, n + 9); ax.set_xticks([0, 10, 20, 30, 40, 50, 60]); ax.spines["bottom"].set_bounds(0, n)
    frame(ax); ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Number of crops (of {n})")
    ax.set_title("Outcome of each OCR read, by error type", loc="left", fontsize=17, color=INK, pad=34)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in cats]
    ax.legend(handles, [l for _, l, _, _ in cats], ncol=4, frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=12.5, handlelength=1.2, columnspacing=1.4)
    save(fig, "fig2_error_breakdown")

    # ---- Fig 3: darkness terciles (grouped bars)
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200, facecolor=SURF)
    w = 0.26
    for j, m in enumerate(METHODS):
        xs = np.arange(3) + (j - 1) * (w + 0.02)
        vals = [d[f"{m}_acc_pct"] for d in dark]
        ax.bar(xs, vals, width=w, color=COL[m], zorder=2, label=NAME[m])
        for x, d in zip(xs, dark):
            ax.text(x, d[f"{m}_acc_pct"] + 2, f"{d[f'{m}_correct']}/{d['n']}", ha="center", fontsize=11.5, color=INK)
    ax.set_xticks(range(3), [f"{d['tercile']}\nmean luma {d['luma_min']:.1f}–{d['luma_max']:.1f}" for d in dark],
                  fontsize=13, color=INK)
    ax.set_ylim(0, 110); ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.spines["left"].set_bounds(0, 100)
    ax.yaxis.grid(True, color=GRID, zorder=0); frame(ax, keep_left=True); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Exact-match accuracy")
    ax.set_title("Accuracy by how dark the raw crop is (mean luma, 0–255)", loc="left", fontsize=17, color=INK, pad=30)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=12.5)
    save(fig, "fig3_darkness_terciles")

    # ---- Fig 4: crop-height sensitivity
    if sweep:
        fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200, facecolor=SURF)
        hs = [s["height_px"] for s in sweep]
        for m in METHODS:
            v = [s[f"{m}_acc_pct"] for s in sweep]
            ax.plot(hs, v, color=COL[m], lw=2, marker="o", ms=7, zorder=3,
                    markeredgecolor=SURF, markeredgewidth=1.5)
            ax.text(hs[-1] + 8, v[-1], NAME[m], va="center", fontsize=13, color=INK)
        ax.axvline(128, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.text(130, 4, "128 px (main result)", fontsize=11.5, color=INK2)
        ax.set_xticks(hs, [str(h) for h in hs]); ax.set_xlim(min(hs) - 12, max(hs) + 60)
        ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.yaxis.grid(True, color=GRID, zorder=0); frame(ax, keep_left=True)
        ax.set_xlabel("Crop height after shared resize (px)"); ax.set_ylabel("Exact-match accuracy")
        ax.set_title(f"Sensitivity to the shared crop height (n = {n} at each height)", loc="left",
                     fontsize=17, color=INK, pad=12)
        save(fig, "fig4_height_sensitivity")


if __name__ == "__main__":
    main()
