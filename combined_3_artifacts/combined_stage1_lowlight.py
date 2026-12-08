#!/usr/bin/env python3
"""
ECE 253 combined pipeline - Stage 1: low-illumination enhancement (Zero-DCE).

Method (selected in the individual Low Illumination experiment, unchanged):
  original pretrained Zero-DCE (Guo et al., CVPR 2020), authors' Zero-DCE_code/snapshots/Epoch99.pth,
  applied once at full input resolution, output quantised exactly like the authors' test script
  (torchvision.utils.save_image: x*255 + 0.5, clamp, uint8). No other processing.

Inputs:
  SVHN   : <svhn_in>/{source_id}_all_three.png
  Campus : <campus_in>/{number}a.HEIC  -> pillow-heif, PIL.ImageOps.exif_transpose, RGB, full resolution

Outputs (lossless PNG, same stem, same size as the decoded input):
  <out_root>/svhn/1_lowlight/{source_id}_all_three.png
  <out_root>/campus/1_lowlight/{number}a.png
  <out_root>/{svhn,campus}/1_lowlight/lowlight_log.csv   (filename,status,note)

If enhancement fails for an image, the decoded input is saved unchanged and logged as 'fallback'.

Usage:
  python combined_stage1_lowlight.py --svhn-in ".../SVHN_all_artifacts" --campus-in ".../iphone_picture/All_3_Artifacts" \
      --out-root ".../combined" --zerodce-code ".../Zero-DCE/Zero-DCE_code"
"""
import argparse, csv, hashlib, json, platform, re, sys, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

EXPECTED_CKPT_SHA256 = "a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class ZeroDCE:
    def __init__(self, code_dir, ckpt):
        import torch
        self.torch = torch
        sys.path.insert(0, str(code_dir))
        import model  # authors' model.py
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = model.enhance_net_nopool().to(self.device)
        self.net.load_state_dict(torch.load(ckpt, map_location=self.device), strict=True)
        self.net.eval()
        self.n_params = sum(p.numel() for p in self.net.parameters())

    def _run(self, x):
        with self.torch.no_grad():
            return self.net(x)[1]

    def __call__(self, rgb, tile=768, halo=32):
        """Full-resolution inference. Large images are processed in overlapping tiles; the network is
        7 stride-1 3x3 convs (receptive radius 7 px) + per-pixel curves, so with halo >= 8 px the tiled
        output is identical to whole-image output (verified pixel-exact)."""
        torch = self.torch
        x = torch.from_numpy(rgb / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(self.device)
        H, W = rgb.shape[:2]
        if H * W <= tile * tile * 2:
            y = self._run(x)
        else:
            y = torch.empty_like(x)
            for y0 in range(0, H, tile):
                for x0 in range(0, W, tile):
                    y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
                    ya, xa, yb, xb = max(0, y0 - halo), max(0, x0 - halo), min(H, y1 + halo), min(W, x1 + halo)
                    e = self._run(x[:, :, ya:yb, xa:xb])
                    y[:, :, y0:y1, x0:x1] = e[:, :, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
        out = y[0].mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
        return np.ascontiguousarray(out)


def decode(path, kind):
    if kind == "campus":
        from pillow_heif import register_heif_opener
        register_heif_opener()
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        note = ""
    else:
        im0 = Image.open(path)
        note = "" if im0.mode == "RGB" else f"input mode {im0.mode} converted to RGB"
        im = im0.convert("RGB")
    return np.asarray(im, dtype=np.uint8), note


def process(kind, in_dir, out_dir, pattern, out_name, dce, limit=None, resume=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in in_dir.iterdir() if p.is_file() and re.fullmatch(pattern, p.name, re.IGNORECASE))
    others = sorted(p.name for p in in_dir.iterdir() if p.is_file() and not re.fullmatch(pattern, p.name, re.IGNORECASE))
    if not files:
        sample = others[:5]
        raise SystemExit(f"ABORT [{kind}]: no input images matching {pattern} directly inside {in_dir}. "
                         f"Found instead: {sample if sample else 'no files'}"
                         + ("; subfolders: " + str([d.name for d in in_dir.iterdir() if d.is_dir()]) if any(d.is_dir() for d in in_dir.iterdir()) else ""))
    if limit:
        files = files[:limit]
    print(f"[{kind}] {len(files)} input images in {in_dir}" + (f"; {len(others)} non-matching files ignored: {others[:5]}" if others else ""))
    log = []
    t0 = time.time()
    for i, p in enumerate(files, 1):
        dst = out_dir / out_name(p)
        if dst.exists():
            if not resume:
                raise SystemExit(f"ABORT: {dst} already exists - this stage never overwrites outputs. "
                                 f"Use --resume to continue an interrupted run.")
            try:
                with Image.open(dst) as im_done:
                    im_done.load()
                    done = np.asarray(im_done.convert("RGB"))
                rgb_in, note_in = decode(p, kind)
                if done.shape != rgb_in.shape:
                    raise ValueError("size differs from input")
                st = "fallback" if np.array_equal(done, rgb_in) else "ok"
                log.append({"filename": dst.name, "status": st,
                            "note": (note_in + "; " if note_in else "") + f"{rgb_in.shape[1]}x{rgb_in.shape[0]}; kept from earlier run"})
                print(f"  [{kind}] {i}/{len(files)}  {dst.name} already done ({st}), kept", flush=True)
                continue
            except Exception as e:
                print(f"  [{kind}] {dst.name} incomplete from interrupted run ({e}); redoing", flush=True)
                dst.unlink()
        try:
            rgb, note = decode(p, kind)
        except Exception as e:
            log.append({"filename": dst.name, "status": "fallback", "note": f"could not decode input: {e}"})
            print(f"  !! {p.name}: decode failed ({e}); nothing to save")
            continue
        status = "ok"
        try:
            out = dce(rgb)
            if out.shape != rgb.shape:
                raise RuntimeError(f"shape changed {rgb.shape}->{out.shape}")
        except Exception as e:
            out, status = rgb, "fallback"
            note = (note + "; " if note else "") + f"Zero-DCE failed, input saved unchanged: {type(e).__name__}: {e}"
        Image.fromarray(out).save(dst, format="PNG")  # lossless
        back = np.asarray(Image.open(dst).convert("RGB"))
        assert back.shape == rgb.shape and np.array_equal(back, out), f"PNG round-trip mismatch {dst}"
        size = f"{rgb.shape[1]}x{rgb.shape[0]}"
        log.append({"filename": dst.name, "status": status, "note": (note + "; " if note else "") + size})
        if i % 25 == 0 or i == len(files) or kind == "campus":
            el = time.time() - t0
            print(f"  [{kind}] {i}/{len(files)}  {p.name} -> {dst.name} {size} {status}  ({el:.0f}s elapsed)", flush=True)
    with open(out_dir / "lowlight_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "status", "note"])
        w.writeheader(); w.writerows(log)
    n_png = len(list(out_dir.glob("*.png")))
    n_fb = sum(r["status"] == "fallback" for r in log)
    print(f"[{kind}] inputs={len(files)} outputs(png)={n_png} ok={len(log)-n_fb} fallback={n_fb}  "
          f"COUNT {'MATCH' if n_png == len(files) else 'MISMATCH'}")
    return {"inputs": len(files), "outputs_png": n_png, "fallback": n_fb, "count_match": n_png == len(files),
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svhn-in"); ap.add_argument("--campus-in")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--zerodce-code", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--limit", type=int, help="process only the first N images per set (testing only)")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run: keep finished outputs, do the rest")
    a = ap.parse_args()
    ckpt = Path(a.ckpt) if a.ckpt else Path(a.zerodce_code) / "snapshots" / "Epoch99.pth"
    h = sha256(ckpt)
    if h != EXPECTED_CKPT_SHA256:
        sys.exit(f"ABORT: checkpoint sha256 {h} != authors' Epoch99.pth {EXPECTED_CKPT_SHA256}")
    dce = ZeroDCE(a.zerodce_code, ckpt)
    assert dce.n_params == 79416, dce.n_params
    print(f"Zero-DCE Epoch99.pth sha256 OK, {dce.n_params} params, device={dce.device}")
    root = Path(a.out_root)
    info = {"method": "Zero-DCE (original, pretrained Epoch99.pth), full resolution, no other processing",
            "checkpoint_sha256": h, "device": str(dce.device), "python": platform.python_version(),
            "torch": dce.torch.__version__}
    if a.svhn_in:
        info["svhn"] = process("svhn", Path(a.svhn_in), root / "svhn" / "1_lowlight",
                               r"\d+_all_three\.png", lambda p: p.name, dce, a.limit, a.resume)
    if a.campus_in:
        info["campus"] = process("campus", Path(a.campus_in), root / "campus" / "1_lowlight",
                                 r"\d+a\.heic", lambda p: p.stem + ".png", dce, a.limit, a.resume)
    for k in ("svhn", "campus"):
        if k in info:
            (root / k / "1_lowlight" / "lowlight_run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
