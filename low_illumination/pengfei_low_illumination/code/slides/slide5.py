"""Fill the Result 1: Low Illumination slide (ppt/slides/slide5.xml) from protocol-D results.
usage: slide5.py <unpacked deck> <results dir with summary.csv/tests.csv/ocr_inputs> """
import csv, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from xmlkit import *
from PIL import Image

D, RES = Path(sys.argv[1]), Path(sys.argv[2])
SL = "slide5.xml"
summ = list(csv.DictReader(open(RES / "summary.csv")))
tests = list(csv.DictReader(open(RES / "tests.csv")))


def pick(ds):
    subs = {r["subset"] for r in summ if r["dataset"] == ds}
    return "eval" if "eval" in subs else "all"


def S(ds, m):
    sub = pick(ds)
    return next(r for r in summ if r["dataset"] == ds and r["subset"] == sub and r["method"] == m)


def T(ds, a, b):
    sub = pick(ds)
    return next(t for t in tests if t["dataset"] == ds and t["subset"] == sub and t["A"] == a and t["B"] == b)


datasets = [d for d in ["svhn", "campus"] if any(r["dataset"] == d for r in summ)]
NAME = {"raw": "Raw input", "clahe": "CLAHE", "zerodce": "Zero-DCE"}
DSN = {"svhn": "SVHN", "campus": "Campus"}

X0, W = 0.69, 8.62
parts = [textbox(X0, 1.12, 8.0, 0.32, [para(run(
    "Low light hides digit edges. We compare a classical contrast method with a pretrained enhancement network, "
    "each applied before the same fixed OCR, on the held-out eval splits.", 11.5))], "Intro")]

# ---- left: methods + table
LW = 4.62
parts.append(textbox(X0, 1.52, LW, 0.26, [para(run("Methods", 13, True, NAVY))], "Methods header", anchor="ctr"))
mw = (LW - 0.15) / 2
for i, (t, d1, d2) in enumerate([("CLAHE (classical)", "Local histogram equalization", "LAB L · clip 2.0 · 8×8"),
                                 ("Zero-DCE (learning)", "Pretrained light-curve CNN", "Epoch99 · no fine-tuning")]):
    x = X0 + i * (mw + 0.15)
    parts.append(textbox(x, 1.82, mw, 0.74, [para(run(t, 11.5, True, NAVY), space_after=2),
                                             para(run(d1, 10.5), space_after=1), para(run(d2, 10.5, False, MUTED))],
                         f"Method card {i+1}", fill=CARD, border=BORDER, inset=0.08))

ds_label = " · ".join(f"{DSN[d]} n = {S(d, 'raw')['n']}" for d in datasets)
parts.append(textbox(X0, 2.72, LW, 0.26, [para([run("Exact-match accuracy ", 13, True, NAVY),
                                                 run(f"({ds_label})", 11, False, MUTED)])], "Table header", anchor="ctr"))
hdr = ["Method"]
for d in datasets:
    hdr += [f"{DSN[d]}", "CER"]
rows = [hdr]
for m in ["raw", "clahe", "zerodce"]:
    row = [NAME[m]]
    for d in datasets:
        s = S(d, m)
        row += [f"{float(s['acc_pct']):.1f}% ({s['correct']})", f"{float(s['cer_pct']):.1f}%"]
    rows.append(row)
if len(datasets) == 1:
    cols = [1.3, 2.12, 1.2]
else:
    cols = [1.12, 1.1, 0.65, 1.1, 0.65]
parts.append(table(X0, 3.02, cols, 0.3, rows, "Low-light results table", highlight=set()))

# ---- right: effect cards (one per method, both datasets)
RX, RW = 5.5, 3.81
parts.append(textbox(RX, 1.52, RW, 0.26, [para(run("Effect on overall system performance", 12.5, True, NAVY))], "Effect header", anchor="ctr"))
for i, m in enumerate(["clahe", "zerodce"]):
    y = 1.82 + i * 0.72
    parts.append(rect(RX, y, RW, 0.62, f"Effect card {i+1}"))
    parts.append(textbox(RX + 0.1, y, 0.9, 0.62, [para(run(NAME[m], 12, True, NAVY))], f"Effect method {i+1}", anchor="ctr"))
    lines = []
    for dd in datasets:
        sd, td = S(dd, m), T(dd, "raw", m)
        p = float(td["mcnemar_exact_p"])
        ptxt = f"p = {p:.2f}" if p >= 0.01 else "p < 0.01"
        delta = f"{float(sd['delta_pp']):+.1f} pt".replace("-", "−")
        sig = p < 0.05
        lines.append(para([run(f"{DSN[dd]}: ", 10, True, INK), run(delta, 10, True, "C00000" if sig and float(sd['delta_pp']) < 0 else INK),
                           run(f"  (+{sd['fixed_vs_raw']} / −{sd['broke_vs_raw']}, {ptxt})", 10, False, MUTED)], space_after=2))
    parts.append(textbox(RX + 1.02, y + 0.04, RW - 1.08, 0.56, lines, f"Effect text {i+1}", anchor="ctr"))

# ---- right: example strip (actual OCR inputs, 128 px grayscale)
EX = "4155l"
preds = {r["method"]: r for r in []}
per = {r["filename"]: r for r in csv.DictReader(open(RES / "per_image.csv"))}
row = per[f"{EX}.HEIC"]
parts.append(textbox(RX, 3.24, RW, 0.24, [para([run(f"Example: {row['gt']} ", 11.5, True, NAVY),
                                               run("(what the OCR sees)", 10, False, MUTED)])], "Example header", anchor="ctr"))
files = [(RES / "ocr_inputs" / f"{EX}_{m}.png", f"ll_example_{m}.png") for m in ["raw", "clahe", "zerodce"]]
rids = add_image_rels(D, SL, files)
gap = 0.1
bw = (RW - 2 * gap) / 3
for i, m in enumerate(["raw", "clahe", "zerodce"]):
    iw, ih = Image.open(files[i][0]).size
    w, h = fit(iw, ih, bw, 0.5)
    x = RX + i * (bw + gap)
    parts.append(pic(x + (bw - w) / 2, 3.54, w, h, rids[i], f"Example {m}", f"OCR input for {row['gt']} after {NAME[m]}"))
    pred = row[f"{m}_pred"] or "(blank)"
    ok = row[f"{m}_ok"] == "1"
    parts.append(textbox(x, 3.54 + h + 0.04, bw, 0.36, [
        para(run(NAME[m], 9.5, True, INK), "ctr"),
        para(run(f"OCR: {pred} {'✓' if ok else '✗'}", 9.5, ok is False, "2E7D32" if ok else "C00000"), "ctr")],
        f"Example label {m}"))

pending = "" if "svhn" in datasets else " SVHN eval (n = 399) pending labels/split files."
campus_scope = "shared eval split (41 of 61)" if pick("campus") == "eval" else "all 61 low-light photos (eval split pending)"
zs_, rs_ = S("svhn", "zerodce"), S("svhn", "raw")
parts.append(textbox(X0, 4.36, W, 0.44, [para([
    run("Takeaway: ", 11, True, NAVY),
    run("neither method improved whole-number accuracy. Brightening also amplifies noise, so Tesseract returns more "
        f"blank outputs (SVHN: {rs_['blank']} → {zs_['blank']} with Zero-DCE).", 11)])],
    "Takeaway", fill=CARD, border=BORDER, inset=0.07, anchor="ctr"))
parts.append(textbox(X0, 4.86, W, 0.34, [para(run(
    "Effect = change in exact-match accuracy vs. the uncorrected input (+fixed / −broken images, exact McNemar p). "
    "Protocol D: crop → resize to height 128 → enhancement → grayscale → Tesseract 5.3.4. "
    "SVHN: synthetic low-light crops, eval 399 of 499. Campus: eval 41 of 61; full frames cropped to the number.", 8.5, False, MUTED))], "Footnote"))

# ---- write slide
p = D / "ppt/slides" / SL
s = p.read_text(encoding="utf-8")
body = [m.group() for m in re.finditer(r'<p:sp>.*?</p:sp>', s, re.S) if 'type="body"' in m.group() or 'idx="1"' in m.group()]
for b in body:
    s = s.replace(b, "")
s = s.replace("</p:spTree>", "".join(parts) + "</p:spTree>")
p.write_text(s, encoding="utf-8")

cs, zs, rs = S("svhn", "clahe"), S("svhn", "zerodce"), S("svhn", "raw")
cc, zc, rc = S("campus", "clahe"), S("campus", "zerodce"), S("campus", "raw")
tz = T("svhn", "raw", "zerodce")
set_notes(D, SL,
          "Pengfei\n"
          "For low illumination we compared a classical method, CLAHE, with a pretrained network, Zero-DCE. Both run before the same fixed OCR, "
          "and we report the held-out eval splits: 399 SVHN images and 41 campus photos. "
          f"The main result is that neither method improved whole-number accuracy. On SVHN the raw input reads {rs['acc_pct']} percent; "
          f"CLAHE drops it to {cs['acc_pct']} and Zero-DCE to {zs['acc_pct']} percent. For Zero-DCE this drop is significant: it fixed {zs['fixed_vs_raw']} numbers but broke {zs['broke_vs_raw']}. "
          f"On campus photos the raw input already reads {rc['correct']} of {rc['n']}; CLAHE broke {cc['broke_vs_raw']} of them, and Zero-DCE was about the same as raw. "
          "Both methods amplify noise in dark regions, so Tesseract more often returns nothing, as in this example of 4155 after CLAHE. "
          "Tesseract already normalizes global brightness, so making the image brighter does not help by itself. "
          "Zero-DCE was chosen as stage one of the combined pipeline from our earlier development results, and we kept that choice fixed.")
print("slide5 built for", datasets, {d: pick(d) for d in datasets})
