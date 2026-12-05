"""Fill slide 3 (Objective & Artifact) in the unpacked deck at sys.argv[1]."""
import re, shutil, sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from xmlkit import *

D = Path(sys.argv[1]); CROPS = Path(sys.argv[2])
slide = D / "ppt/slides/slide3.xml"; rels = D / "ppt/slides/_rels/slide3.xml.rels"
s = slide.read_text(encoding="utf-8")

# ---- images: copy into media, register relationships
imgs = {"e": ("obj_lowlight.png", "4270 under low illumination"),
        "b": ("obj_motionblur.png", "4270 with motion blur"),
        "c": ("obj_perspective.png", "4270 photographed at an oblique angle")}
r = rels.read_text(encoding="utf-8")
rid = {}
for k, (fn, _) in imgs.items():
    shutil.copy(CROPS / f"crop_{k}.png", D / "ppt/media" / fn)
    n = 100 + len(rid)
    rid[k] = f"rId{n}"
    r = r.replace("</Relationships>",
                  f'<Relationship Id="rId{n}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{fn}"/></Relationships>')
rels.write_text(r, encoding="utf-8")

# ---- shapes
X0, W = 0.69, 8.62
parts = []
parts.append(textbox(X0, 1.16, 8.0, 0.42, [para([
    run("Motivation:  ", 12, True, NAVY),
    run("in real photos, low light, camera motion and oblique viewpoints can make OCR misread a single digit, "
        "and then the whole building number is wrong.", 12)])], "Motivation"))

cards = [("e", "Low illumination", "Dark, noisy pixels hide digit edges", "CLAHE  vs  Zero-DCE"),
         ("b", "Motion blur", "Camera motion smears strokes", "Wiener filter  vs  DeepDeblur"),
         ("c", "Perspective distortion", "Oblique view skews the digits", "Classical  vs  PP-OCRv5 homography")]
cw, gap, cy, ch = 2.74, 0.2, 1.62, 1.86
for i, (k, label, what, methods) in enumerate(cards):
    cx = X0 + i * (cw + gap)
    parts.append(rect(cx, cy, cw, ch, f"Artifact card {i+1}"))
    iw, ih = Image.open(CROPS / f"crop_{k}.png").size
    bw, bh = cw - 0.3, 0.82
    w, h = fit(iw, ih, bw, bh)
    parts.append(pic(cx + (cw - w) / 2, cy + 0.1 + (bh - h) / 2, w, h, rid[k], f"Artifact image {i+1}", imgs[k][1]))
    parts.append(textbox(cx + 0.1, cy + 0.98, cw - 0.2, 0.84, [
        para(run(label, 12.5, True, NAVY), "ctr", space_after=2),
        para(run(what, 10.5, False, INK), "ctr", space_after=2),
        para([run("Compared: ", 10, True, MUTED), run(methods, 10, False, INK)], "ctr")],
        f"Artifact text {i+1}", anchor="t"))

by, bh = 3.6, 1.5
lw = 2.95
parts.append(textbox(X0, by, lw, bh, [
    para(run("Objective", 12.5, True, NAVY), space_after=4),
    para([run("Test whether classical and learning-based artifact reduction help a fixed OCR read the ", 10.5),
          run("complete", 10.5, True), run(" number on SVHN and campus images.", 10.5)], space_after=4),
    para(run("System = artifact reduction → Tesseract 5.3.4 (fixed settings).", 10, False, MUTED)),
], "Objective box", fill=CARD, border=BORDER, inset=0.1))
mx, mw = X0 + lw + 0.2, W - lw - 0.2
mets = [("Exact-match accuracy (main): ", "all digits right; blank output = wrong"),
        ("CER: ", "edit distance ÷ ground-truth digits (partial reads)"),
        ("McNemar exact test: ", "paired, per image vs. the uncorrected input"),
        ("Eval splits: ", "SVHN 399 of 499 · campus 41 of 61 (methods chosen on dev)")]
mp = [para(run("Metrics for overall system performance", 12.5, True, NAVY), space_after=4)]
for k, (h_, t_) in enumerate(mets):
    mp.append(para([run(h_, 10.5, True, INK), run(t_, 10.5, False, INK)], bullet=True, space_after=3))
parts.append(textbox(mx, by, mw, bh, mp, "Metrics box", fill=CARD, border=BORDER, inset=0.1))

# ---- replace body placeholder (keep title + slide number)
body = re.search(r'<p:sp><p:nvSpPr><p:cNvPr id="202".*?</p:sp>', s, re.S).group()
s = s.replace(body, "".join(parts))
s = s.replace("<a:t>Objective &amp; Artifact </a:t>", "<a:t>Objective &amp; Artifacts</a:t>")
slide.write_text(s, encoding="utf-8")

# ---- speaker notes
notes_rel = re.search(r'Target="\.\./notesSlides/(notesSlide\d+\.xml)"', rels.read_text()).group(1)
npath = D / "ppt/notesSlides" / notes_rel
n = npath.read_text(encoding="utf-8")
NOTE_OLD = ("Pengfei. Our goal is to recognize building numbers in real photos, where one wrong digit makes the whole "
        "number wrong. We study three artifacts: low illumination, motion blur and perspective distortion. For each one "
        "we compare a classical method with a learning-based one: CLAHE and Zero-DCE for low light, a Wiener filter and "
        "DeepDeblur for blur, and two homography-based corrections for perspective. To keep the comparison fair, every "
        "image goes through the same OCR, Tesseract 5.3.4 with fixed settings, and we compare each method with the raw "
        "input on the same images. Our main metric is exact-match accuracy on held-out evaluation splits, and we use a "
        "McNemar test to check whether a change is more than chance.")
NOTE = ("Pengfei. Our goal is to read complete building numbers in real photos. We study three artifacts. "
        "Low illumination hides digit edges in dark noise, motion blur smears the strokes, and perspective distortion "
        "skews and squeezes the digits. For each artifact we compare a classical method with a learning-based one. "
        "We measure the whole system: artifact reduction followed by the same Tesseract OCR settings for every method. "
        "Our main metric is exact-match accuracy, which only counts a number as correct when every digit is right; "
        "a blank output counts as wrong. We also report character error rate, which shows partial reads. "
        "To decide whether a change is real, we compare each method with the uncorrected input image by image, "
        "using an exact McNemar test. All results are on held-out evaluation splits: 399 SVHN images and 41 campus photos; "
        "methods were chosen on the development split.")
body_ph = re.search(r'(<p:sp>(?:(?!</p:sp>).)*?type="body".*?</p:sp>)', n, re.S).group(1)
new_body = re.sub(r'<p:txBody>.*</p:txBody>',
                  '<p:txBody><a:bodyPr/><a:lstStyle/>' + f'<a:p><a:r><a:rPr lang="en-US" dirty="0"/><a:t>{escape(NOTE)}</a:t></a:r></a:p>' + '</p:txBody>',
                  body_ph, flags=re.S)
npath.write_text(n.replace(body_ph, new_body), encoding="utf-8")
print("slide3 done; notes in", notes_rel)
