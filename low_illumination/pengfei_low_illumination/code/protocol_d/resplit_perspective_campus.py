"""Re-tabulate the protocol D low-light results on the report's split (no new OCR).

Reads results/protocol_d/per_image.csv (predictions are unchanged) and assigns each image the split
from perspective_distortion/csv/campus_split.csv (campus) and svhn_split.csv (SVHN). Writes
summary.csv, tests.csv and per_image.csv (with both split columns) to --out. These are the
numbers in the final report (e.g. campus eval CER 22.44 / 33.33 / 21.79).

Example (from this folder):
  python resplit_perspective_campus.py --repo ../../../.. \
      --per-image ../../results/protocol_d/per_image.csv \
      --out ../../results/protocol_d/perspective_campus_split
"""
import argparse, csv, math, os

from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--per-image", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

R = list(csv.DictReader(open(a.per_image)))
csp = {r["building_number"]: r["split"] for r in csv.DictReader(open(f"{a.repo}/perspective_distortion/csv/campus_split.csv"))}
ssp = {r["source_id"]: r["split"] for r in csv.DictReader(open(f"{a.repo}/perspective_distortion/csv/svhn_split.csv"))}


def lev(s, t):
    p = list(range(len(t) + 1))
    for i, cs in enumerate(s, 1):
        c = [i]
        for j, ct in enumerate(t, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (cs != ct)))
        p = c
    return p[-1]


def wilson(k, n, z=1.959964):
    ph = k / n; d = 1 + z * z / n; c = ph + z * z / (2 * n)
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d


ok = lambda x, m: x[m + "_pred"].strip() != "" and x[m + "_pred"].strip() == x["gt"]
per = []
for x in R:
    sp = ssp[x["filename"].split("_")[0]] if x["dataset"] == "svhn" else csp[x["gt"]]
    y = dict(x); y["split_handoff"] = x["split"]; y["split"] = sp; per.append(y)

summ, tests = [], []
for ds in ["svhn", "campus"]:
    for sub in ["dev", "eval"]:
        E = [x for x in per if x["dataset"] == ds and x["split"] == sub]
        n = len(E); D = sum(len(x["gt"]) for x in E)
        for m in ["raw", "clahe", "zerodce"]:
            k = sum(ok(x, m) for x in E); lo, hi = wilson(k, n)
            row = dict(dataset=ds, subset=sub, method=m, n=n, correct=k, acc_pct=f"{100*k/n:.2f}",
                       wilson_lo=f"{lo:.2f}", wilson_hi=f"{hi:.2f}",
                       cer_pct=f"{100*sum(lev(x[m+'_pred'].strip(), x['gt']) for x in E)/D:.2f}",
                       blank=sum(x[m + "_pred"].strip() == "" for x in E), fixed_vs_raw="", broke_vs_raw="")
            if m != "raw":
                row["fixed_vs_raw"] = sum((not ok(x, "raw")) and ok(x, m) for x in E)
                row["broke_vs_raw"] = sum(ok(x, "raw") and not ok(x, m) for x in E)
            summ.append(row)
        for A, B in [("raw", "clahe"), ("raw", "zerodce"), ("clahe", "zerodce")]:
            f_ = sum((not ok(x, A)) and ok(x, B) for x in E); g_ = sum(ok(x, A) and not ok(x, B) for x in E)
            tests.append(dict(dataset=ds, subset=sub, A=A, B=B, A_wrong_B_right=f_, A_right_B_wrong=g_,
                              mcnemar_exact_p=f"{binomtest(f_, f_ + g_).pvalue:.4f}" if f_ + g_ else "1.0000"))

os.makedirs(a.out, exist_ok=True)


def write(name, rows):
    with open(f"{a.out}/{name}", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


write("summary.csv", summ)
write("tests.csv", tests)
cols = ["dataset", "filename", "gt", "split", "split_handoff"] + [c for c in R[0] if c not in ("dataset", "filename", "gt", "split")]
write("per_image.csv", [{c: x[c] for c in cols} for x in per])
