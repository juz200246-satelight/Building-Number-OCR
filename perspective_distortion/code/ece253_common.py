"""Shared utilities for ECE 253 (Group Apple) experiments on Google Colab.

Contents
- Paths on Google Drive (MyDrive/253)
- Protocol D OCR (frozen team protocol: Tesseract 5.3.4, OEM 1, PSM 7, digit
  whitelist, resize to height 128 -> grayscale, no border). The preprocessing
  function is copied verbatim from the team setup notebook.
- Campus photo loading (HEIC via pillow-heif + EXIF transpose) and inventory
- SVHN / campus split rules
- Metrics: exact match and corpus CER
- Synthetic strong perspective distortion for SVHN (camera-orbit homography)

Policy: an OCR execution error (after one retry) is scored as an incorrect,
empty prediction and is counted separately in `n_error`. Nothing is dropped.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
import uuid
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path("/content/drive/MyDrive/253")
PATHS = {
    "root": ROOT,
    "csv": ROOT / "csv",
    "iphone": ROOT / "iphone_picture",
    "svhn": ROOT / "SVHN_all_artifacts",
    "svhn_strong": ROOT / "SVHN_perspective_strong",
    "results": ROOT / "results",
}
CAMPUS_FOLDERS = {
    "o": "Original",
    "m": "Motion_Blur",
    "l": "Low_illumination",
    "p": "Perspective_Distortion",
    "a": "All_3_Artifacts",
}
SVHN_CONDITIONS = ["original", "low_light", "motion_blur", "perspective", "all_three"]
SEED = 253

# --------------------------------------------------------------------------
# Protocol D (frozen; do not edit)
# --------------------------------------------------------------------------
PROTOCOL_NAME = "D_gray_h128_psm7_no_border"
PROTOCOL = {
    "language": "eng", "oem": 1, "psm": 7, "whitelist": "0123456789",
    "color": "GRAY", "height": 128, "border": 0, "border_value": 255,
    "timeout_seconds": 30, "retries": 1,
}
RECORDED_VERSION_FIRST_LINE = "tesseract 5.3.4"
RECORDED_ENG_SHA256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
RECORDED_BINARY_SHA256 = "9f831cab7525c3dab04af41bda35182af7ea1df9dceeaaa2f3bf207ac45c06a5"
OCR_TMP = Path("/content/ocr_tmp")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def setup_tesseract(install: bool = True, strict: bool = True) -> dict:
    """Install Tesseract via apt if missing, then verify against the team record.

    Hard checks (strict=True): version first line == 5.3.4, eng.traineddata SHA-256.
    Soft check: binary SHA-256 (warn only; a rebuild of the same version may differ).
    """
    if shutil.which("tesseract") is None and install:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "tesseract-ocr", "tesseract-ocr-eng"], check=True)
    exe = shutil.which("tesseract")
    if exe is None:
        raise FileNotFoundError("tesseract not found")
    exe = str(Path(exe).resolve())
    v = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30)
    version_text = (v.stdout + v.stderr).strip()
    listing = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=30)
    m = re.search(r'List of available languages in "([^"]+)"', listing.stdout + listing.stderr)
    if not m:
        raise RuntimeError("Cannot locate tessdata: " + listing.stdout + listing.stderr)
    model = Path(m.group(1)).resolve() / "eng.traineddata"
    env = {
        "tesseract_command": exe,
        "tesseract_version": version_text,
        "tessdata_dir": str(model.parent),
        "traineddata_path": str(model),
        "traineddata_sha256": sha256(model) if model.is_file() else None,
        "tesseract_binary_sha256": sha256(exe),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }
    check = {
        "version_first_line": version_text.splitlines()[0].strip() == RECORDED_VERSION_FIRST_LINE,
        "eng_sha256": env["traineddata_sha256"] == RECORDED_ENG_SHA256,
        "binary_sha256": env["tesseract_binary_sha256"] == RECORDED_BINARY_SHA256,
    }
    env["check"] = check
    if strict and not (check["version_first_line"] and check["eng_sha256"]):
        raise RuntimeError(f"Tesseract does not match protocol D record: {check}\n{version_text}")
    if not check["binary_sha256"]:
        warnings.warn("Tesseract binary hash differs from team record (version and model match).")
    OCR_TMP.mkdir(parents=True, exist_ok=True)
    return env


def resize_then_prepare(rgb, protocol=PROTOCOL):
    """Verbatim from team setup: resize RGB first; then RGB2GRAY; optional border."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected RGB uint8")
    h, w = rgb.shape[:2]
    target = protocol["height"]
    a = rgb
    if h != target:
        a = cv2.resize(a, (max(1, round(w * target / h)), target),
                       interpolation=cv2.INTER_AREA if h > target else cv2.INTER_CUBIC)
    if protocol["color"] == "GRAY":
        a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    border = protocol["border"]
    if border:
        a = cv2.copyMakeBorder(a, border, border, border, border, cv2.BORDER_CONSTANT,
                               value=255 if a.ndim == 2 else (255, 255, 255))
    return a


def _call_tesseract(input_path, env, protocol=PROTOCOL):
    args = [env["tesseract_command"], str(input_path), "stdout", "--tessdata-dir", env["tessdata_dir"],
            "-l", protocol["language"], "--oem", str(protocol["oem"]), "--psm", str(protocol["psm"]),
            "-c", "tessedit_char_whitelist=" + protocol["whitelist"]]
    proc = subprocess.run(args, capture_output=True, timeout=protocol["timeout_seconds"])
    if proc.returncode:
        raise RuntimeError(f"Tesseract exit {proc.returncode}: "
                           + proc.stderr.decode("utf-8", errors="replace")[:300])
    return proc.stdout.decode("utf-8", errors="replace")


def ocr_rgb(rgb: np.ndarray, env: dict, keep_input_to: Path | None = None) -> dict:
    """Run protocol D on an RGB uint8 array. Returns status/raw/pred/error/attempts/seconds."""
    row = {"status": "error", "raw": None, "pred": "", "error": "", "attempts": 0, "seconds": 0.0}
    tmp = OCR_TMP / f"{uuid.uuid4().hex}.png"
    t0 = time.perf_counter()
    try:
        prepared = resize_then_prepare(rgb)
        Image.fromarray(prepared).save(tmp)
        if keep_input_to is not None:
            Path(keep_input_to).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(prepared).save(keep_input_to)
    except Exception as exc:  # preprocessing failure
        row["error"] = f"preprocessing: {type(exc).__name__}: {exc}"
        row["seconds"] = time.perf_counter() - t0
        return row
    try:
        for attempt in range(1, PROTOCOL["retries"] + 2):
            row["attempts"] = attempt
            try:
                raw = _call_tesseract(tmp, env)
                row.update(status="ok", raw=raw, pred=re.sub(r"\s+", "", raw), error="")
                break
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        tmp.unlink(missing_ok=True)
        row["seconds"] = time.perf_counter() - t0
    return row


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Add correct / edits / gt_chars. Error rows have pred '' -> incorrect."""
    df = df.copy()
    df["truth"] = df["truth"].astype(str)
    df["pred"] = df["pred"].fillna("").astype(str)
    df["correct"] = (df["pred"] == df["truth"]).astype(int)
    df["edits"] = [edit_distance(t, p) for t, p in zip(df["truth"], df["pred"])]
    df["gt_chars"] = df["truth"].str.len()
    return df


def summarize(df: pd.DataFrame, by) -> pd.DataFrame:
    """Exact-match accuracy and corpus CER (sum edits / sum GT chars)."""
    g = df.groupby(by, sort=False)
    out = g.agg(n=("correct", "size"), n_correct=("correct", "sum"),
                edits=("edits", "sum"), gt_chars=("gt_chars", "sum"),
                n_error=("status", lambda s: int((s != "ok").sum())),
                n_empty=("pred", lambda s: int((s == "").sum())),
                mean_seconds=("seconds", "mean")).reset_index()
    out["accuracy_pct"] = 100 * out["n_correct"] / out["n"]
    out["corpus_cer_pct"] = 100 * out["edits"] / out["gt_chars"]
    out["accuracy_str"] = [f"{a:.2f}% ({c}/{n})" for a, c, n in
                           zip(out["accuracy_pct"], out["n_correct"], out["n"])]
    return out


# --------------------------------------------------------------------------
# Campus photos
# --------------------------------------------------------------------------
CAMPUS_NAME_RE = re.compile(r"^(\d+)([omlpa])\.(heic|heif|jpg|jpeg|png)$", re.IGNORECASE)
_HEIF_REGISTERED = False


def load_campus_rgb(path) -> np.ndarray:
    """HEIC/JPEG/PNG -> EXIF-transposed RGB uint8."""
    global _HEIF_REGISTERED
    if not _HEIF_REGISTERED:
        from pillow_heif import register_heif_opener
        register_heif_opener()
        _HEIF_REGISTERED = True
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.array(im.convert("RGB"), dtype=np.uint8)


def inventory_campus(iphone_dir: Path = PATHS["iphone"]) -> pd.DataFrame:
    """List every file in the 5 condition folders and classify it.

    status: ok | bad_name | wrong_folder | duplicate
    Only status == ok is used. GT = number string (leading zeros kept).
    """
    rows = []
    for cond, folder in CAMPUS_FOLDERS.items():
        d = Path(iphone_dir) / folder
        if not d.is_dir():
            raise FileNotFoundError(d)
        for p in sorted(d.iterdir()):
            if p.is_dir():
                continue
            name, note = p.name, ""
            # Known typo: uppercase "I" instead of "l" in Low_illumination (e.g. 2990I.HEIC)
            if cond == "l" and re.match(r"^\d+I\.", name):
                name, note = re.sub(r"^(\d+)I\.", r"\1l.", name), "suffix I read as l"
            m = CAMPUS_NAME_RE.match(name)
            row = {"folder": folder, "expected_cond": cond, "filename": p.name, "path": str(p),
                   "number": None, "cond": None, "status": "ok", "note": note}
            if not m:
                row["status"] = "bad_name"
            else:
                row["number"], row["cond"] = m.group(1), m.group(2).lower()
                if row["cond"] != cond:
                    row["status"] = "wrong_folder"
            rows.append(row)
    df = pd.DataFrame(rows)
    ok = df["status"] == "ok"
    dup_keys = df[ok].groupby(["number", "cond"]).size()
    dup_keys = set(dup_keys[dup_keys > 1].index)
    df.loc[ok & df.apply(lambda r: (r["number"], r["cond"]) in dup_keys, axis=1), "status"] = "duplicate"
    return df


def completeness_table(inv: pd.DataFrame) -> pd.DataFrame:
    ok = inv[inv["status"] == "ok"]
    t = (ok.assign(v=1).pivot_table(index="number", columns="cond", values="v", aggfunc="sum", fill_value=0)
         .reindex(columns=list(CAMPUS_FOLDERS), fill_value=0))
    t["n_conditions"] = (t[list(CAMPUS_FOLDERS)] > 0).sum(axis=1)
    t["complete"] = t["n_conditions"] == len(CAMPUS_FOLDERS)
    return t.reset_index()


def number_sort_key(s: str):
    return (int(s), s)


def make_campus_split(numbers, n_dev: int = 20, seed: int = SEED) -> pd.DataFrame:
    """Team rule: sort numbers numerically, rng(253).permutation, first n_dev = dev."""
    ordered = sorted(set(map(str, numbers)), key=number_sort_key)
    perm = np.random.default_rng(seed).permutation(np.array(ordered))
    split = {n: ("dev" if i < n_dev else "eval") for i, n in enumerate(perm)}
    return pd.DataFrame({"building_number": ordered, "split": [split[n] for n in ordered]})


def make_svhn_split(source_ids, n_dev: int = 100, seed: int = SEED) -> pd.DataFrame:
    """Team rule (motion-blur experiment): sort IDs as strings, rng(253).permutation, first 100 = dev."""
    ids = sorted(map(str, source_ids))
    perm = np.random.default_rng(seed).permutation(np.array(ids))
    split = {sid: ("dev" if i < n_dev else "eval") for i, sid in enumerate(perm)}
    return pd.DataFrame({"source_id": ids, "split": [split[s] for s in ids]})


def write_csv_once(df: pd.DataFrame, path: Path) -> str:
    """Write a CSV; if it exists, require identical content (never silently overwrite)."""
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        new = df.astype(str).reset_index(drop=True)
        if old.equals(new):
            return "unchanged"
        raise RuntimeError(f"{path} exists with different content. Delete it manually if intended.")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return "written"


def svhn_path(source_id, condition) -> Path:
    if condition == "perspective_strong":
        return PATHS["svhn_strong"] / f"{source_id}_perspective_strong.png"
    return PATHS["svhn"] / f"{source_id}_{condition}.png"


def load_png_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


# --------------------------------------------------------------------------
# Synthetic strong perspective (camera orbiting a planar number)
# --------------------------------------------------------------------------
STRONG_CONFIG = {
    "name": "perspective_strong",
    "seed": SEED,
    "yaw_abs_deg": (30.0, 60.0),   # matches campus shooting rule (30-60 deg oblique)
    "pitch_deg": (-10.0, 10.0),
    "roll_deg": (-5.0, 5.0),
    "distance_factor": 2.0,        # camera distance = focal = 2 x max(w, h)
    "interpolation": "INTER_LINEAR",
    "border": "BORDER_REPLICATE",
    "canvas": "tight bounding box of warped corners",
}


def _rng_for(source_id, name, seed=SEED):
    digest = hashlib.sha256(f"{seed}|{source_id}|{name}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _rotation(yaw, pitch, roll):
    y, p, r = np.deg2rad([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def strong_perspective(rgb: np.ndarray, source_id, cfg: dict = STRONG_CONFIG):
    """Rotate the image plane about its centre, view it with a pinhole camera.

    With zero rotation the mapping is the identity. Output canvas is the tight
    bounding box of the warped image, so no digit is cut off.
    Returns (warped_rgb, meta) where meta['H'] maps original -> warped pixels.
    """
    h, w = rgb.shape[:2]
    rng = _rng_for(source_id, cfg["name"], cfg["seed"])
    yaw = float(rng.uniform(*cfg["yaw_abs_deg"]) * rng.choice([-1.0, 1.0]))
    pitch = float(rng.uniform(*cfg["pitch_deg"]))
    roll = float(rng.uniform(*cfg["roll_deg"]))
    f = d = cfg["distance_factor"] * max(w, h)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    P = np.c_[src[:, 0] - cx, src[:, 1] - cy, np.zeros(4)]
    Q = P @ _rotation(yaw, pitch, roll).T + np.array([0.0, 0.0, d])
    assert (Q[:, 2] > 0).all()
    dst = f * Q[:, :2] / Q[:, 2:3]
    dst -= dst.min(axis=0)
    out_w = int(np.ceil(dst[:, 0].max())) + 1
    out_h = int(np.ceil(dst[:, 1].max())) + 1
    H = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    out = cv2.warpPerspective(rgb, H, (out_w, out_h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    meta = {"yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll, "focal_px": f,
            "in_w": w, "in_h": h, "out_w": out_w, "out_h": out_h,
            "H": json.dumps(np.asarray(H, float).round(10).tolist())}
    return out, meta
