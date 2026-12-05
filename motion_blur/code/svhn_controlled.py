"""SVHN native-size controlled motion blur and fixed two-condition OCR.

This module is embedded verbatim into the Colab notebook. Importing runs nothing.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid
import warnings

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

EXPECTED_N = 499
CONDITIONS = ("Original", "Synthetic Blur")
IMPLEMENTATION = "svhn-controlled-native-float64-v1"
OCR = {"language": "eng", "oem": 1, "psm": 7, "whitelist": "0123456789",
       "color": "RGB", "height": 128, "width": "max(1, round(width*128/height))",
       "downsampling": "INTER_AREA", "upsampling": "INTER_CUBIC",
       "same_height": "no_resampling", "border": 12, "border_value": [255,255,255],
       "normalization": "remove_whitespace_only", "timeout_seconds": 30, "retries": 1}
DEGRADATION = {"kernel_size": 9, "angle_degrees": 18.0, "kernel_dtype": "float64",
    "kernel_initialization": "zeros with center row set to 1",
    "rotation": "cv2.getRotationMatrix2D((4,4), +18, 1); OpenCV angle convention",
    "warp": {"size": [9,9], "interpolation": "INTER_LINEAR",
             "borderMode": "BORDER_CONSTANT", "borderValue": 0},
    "normalization": "divide rotated kernel by its element sum",
    "operator": "cv2.filter2D correlation, identical kernel on each RGB channel",
    "ddepth": -1, "anchor": [-1,-1], "borderType": "BORDER_REFLECT_101",
    "filter_dtype": "float64", "quantization": "clip [0,255], np.rint (ties to even), uint8",
    "sequence": "native RGB crop -> float64 filter -> PNG -> separate OCR resize",
    "extra_degradations": [], "implementation": IMPLEMENTATION}


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8-sig")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def rgb(path):
    with Image.open(path) as im:
        im.load()
        return np.array(im.convert("RGB"), dtype=np.uint8)


def safe_relative(root, relative):
    root = Path(root).resolve()
    p = Path(str(relative).replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or re.match(r"^[A-Za-z]:", str(p)):
        raise ValueError(f"Expected relative path: {relative}")
    full = (root / p).resolve()
    if not full.is_relative_to(root):
        raise ValueError(f"Path outside input directory: {relative}")
    return full


def validate_sources(fixed_list, source_dir, audit_dir):
    """Explicit list only. No globbing, archive fallback, exclusions, or recropping."""
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    required = {"sample_id", "ground_truth", "source_relative_path"}
    if not required.issubset(fixed_list):
        raise ValueError(f"Missing columns: {required-set(fixed_list)}")
    issues, notes, rows = [], [], []
    if len(fixed_list) != EXPECTED_N or fixed_list.sample_id.nunique() != EXPECTED_N:
        issues.append({"sample_id": "", "path": "", "error":
                       f"Require 499 unique IDs; rows={len(fixed_list)}, unique={fixed_list.sample_id.nunique()}"})
    for r in fixed_list.sort_values("sample_id").to_dict("records"):
        sid, gt = r["sample_id"], r["ground_truth"]
        path = ""
        try:
            if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", sid):
                raise ValueError("Invalid/empty sample_id")
            if not isinstance(gt, str) or not re.fullmatch(r"[0-9]+", gt):
                raise ValueError("ground_truth must be a nonempty digit string")
            path = safe_relative(source_dir, r["source_relative_path"])
            a = rgb(path)
            h,w = a.shape[:2]
            digest = sha256(path)
            with Image.open(path) as im:
                source_mode, source_format = im.mode, im.format
            if r.get("historical_source_sha256") and digest != r["historical_source_sha256"]:
                notes.append({"sample_id": sid, "warning": "Historical source hash differs; recorded current input"})
            if (r.get("historical_width") and (str(w),str(h)) !=
                    (r["historical_width"],r["historical_height"])):
                notes.append({"sample_id": sid, "warning": "Historical dimensions differ; recorded current dimensions"})
            rows.append({**r, "source_original_path": str(path), "width": w, "height": h,
                         "source_sha256": digest, "source_mode": source_mode, "source_format": source_format,
                         "rgb_pixel_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
                         "kernel_size_over_height": 9/h})
        except Exception as exc:
            issues.append({"sample_id": sid, "path": str(path), "error": f"{type(exc).__name__}: {exc}"})
    pd.DataFrame(issues, columns=["sample_id","path","error"]).to_csv(audit_dir/"input_errors.csv", index=False)
    pd.DataFrame(notes, columns=["sample_id","warning"]).to_csv(audit_dir/"input_warnings.csv", index=False)
    actual = pd.DataFrame(rows)
    actual.to_csv(audit_dir/"input_manifest.csv", index=False)
    duplicates = []
    for field in ("source_original_path", "source_sha256", "rgb_pixel_sha256"):
        if field in actual:
            for _, g in actual[actual.duplicated(field,keep=False)].groupby(field):
                duplicates.append({"field": field, "value": g.iloc[0][field],
                                   "sample_ids": json.dumps(g.sample_id.tolist())})
    pd.DataFrame(duplicates, columns=["field","value","sample_ids"]).to_csv(audit_dir/"duplicate_report.csv", index=False)
    if duplicates:
        warnings.warn("Duplicate paths/content reported; all listed samples retained")
    if notes:
        warnings.warn(f"{len(notes)} historical metadata differences; see input_warnings.csv")
    if issues:
        raise RuntimeError(f"Input validation failed ({len(issues)} issues). Supply the listed Original files/labels; "
                           f"no substitute samples. See {audit_dir/'input_errors.csv'}")
    return actual.sort_values("sample_id").reset_index(drop=True)


def motion_kernel():
    k = np.zeros((9,9), dtype=np.float64)
    k[4,:] = 1
    rotation = cv2.getRotationMatrix2D((4,4), 18.0, 1.0)
    k = cv2.warpAffine(k, rotation, (9,9), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    k /= k.sum()
    if not np.isfinite(k).all() or (k < 0).any() or not np.isclose(k.sum(), 1, atol=1e-12):
        raise ValueError("Invalid motion kernel")
    return k


def synthetic_blur(a, kernel):
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("Expected RGB uint8")
    filtered = cv2.filter2D(a.astype(np.float64), ddepth=-1, kernel=kernel,
                           anchor=(-1,-1), borderType=cv2.BORDER_REFLECT_101)
    return np.rint(np.clip(filtered, 0, 255)).astype(np.uint8)


def generation_environment():
    return {"python": sys.version, "platform": platform.platform(), "OpenCV": cv2.__version__,
            "NumPy": np.__version__, "Pillow": importlib.metadata.version("Pillow"),
            "pandas": pd.__version__, "matplotlib": importlib.metadata.version("matplotlib")}


def generate_dataset(actual, dataset_dir, provenance):
    """New directory only; never consumes old blurred images."""
    root = Path(dataset_dir)
    root.mkdir(parents=True, exist_ok=False)
    (root/"original").mkdir()
    (root/"synthetic_blur").mkdir()
    write_json(root/"generation_status.json", {"status": "in_progress", "expected_samples": EXPECTED_N})
    k = motion_kernel()
    np.save(root/"motion_kernel.npy", k)
    np.savetxt(root/"motion_kernel.csv", k, delimiter=",", fmt="%.18e")
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(k, cmap="viridis", interpolation="nearest")
    ax.set(title="9 x 9 PSF: OpenCV rotation +18 degrees", xlabel="column", ylabel="row")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(root/"kernel_visualization.png", dpi=160)
    plt.close(fig)
    write_json(root/"degradation_config.json", {**DEGRADATION, "kernel_matrix": k.tolist(),
               "kernel_sum": float(k.sum()), "kernel_npy_sha256": sha256(root/"motion_kernel.npy")})
    write_json(root/"generation_environment.json", generation_environment())
    actual.to_csv(root/"source_input_manifest.csv", index=False)
    records = []
    for r in actual.to_dict("records"):
        src = Path(r["source_original_path"])
        if sha256(src) != r["source_sha256"]:
            raise RuntimeError(f"Input changed during generation: {src}; validate again into a new run")
        a = rgb(src)
        orig = f"original/{r['sample_id']}.png"
        blur = f"synthetic_blur/{r['sample_id']}.png"
        Image.fromarray(a).save(root/orig, format="PNG")
        Image.fromarray(synthetic_blur(a,k)).save(root/blur, format="PNG")
        for rel in (orig, blur):
            b = rgb(root/rel)
            if b.shape != a.shape:
                raise RuntimeError(f"Generated dimensions mismatch: {rel}")
        records.append({**r, "original_path": orig, "synthetic_blur_path": blur,
                        "original_sha256": sha256(root/orig), "blur_sha256": sha256(root/blur)})
    manifest = pd.DataFrame(records)
    if len(manifest) != EXPECTED_N or manifest.sample_id.nunique() != EXPECTED_N:
        raise RuntimeError("Generated sample count is not 499")
    manifest.to_csv(root/"manifest.csv", index=False)
    write_json(root/"provenance.json", provenance)
    ratio = manifest.kernel_size_over_height
    readme = f"""# SVHN controlled motion-blur development data

499 Original / Synthetic Blur pairs from the supplied SVHN Format 1 training crops.
This is a development/controlled experiment, not official test-set performance.
Original means the received crop: it is not guaranteed clean or degradation-free.
Prior cropping/resizing history and original source bounding boxes are not fully known.
No recropping, enhancement, or OCR-based sample selection occurred.

Inputs and labels: pilot_003/svhn_manifest.csv, cross-checked against
svhn_digitstruct_labels.csv and the Original rows of svhn_predictions.csv.
The fixed list was verified when this notebook was prepared. At run time the actual
source bytes, modes, dimensions and hashes are recorded in source_input_manifest.csv.
Historical mismatches are warnings; exact reproduction of old results is not assumed.
The digitStruct labels were mapped by sample ID to digitStruct/name and bbox/label,
not parsed from filenames. Leading zero strings must be preserved when loading CSV.

Kernel: center row of a 9x9 float64 zero array, rotated by OpenCV
getRotationMatrix2D((4,4), +18, 1), warpAffine INTER_LINEAR / BORDER_CONSTANT zero,
then divided by its sum. motion_kernel.npy is the actual kernel; CSV stores its values.
Blur: native-size RGB uint8 -> float64 -> filter2D(ddepth=-1, anchor=(-1,-1),
BORDER_REFLECT_101) -> clip[0,255] -> np.rint (ties to even) -> uint8 PNG.
No added noise, brightness change, JPEG compression, or other degradation.
Original PNG is RGB conversion only. OCR resizing occurs later in a different folder.

cv2.filter2D performs correlation. A future known-kernel Wiener implementation must
handle kernel direction, center, boundary model and quantization explicitly;
matching nominal kernel size/angle alone does not imply matching operators.
9 / native image height ranges from {ratio.min():.6f} to {ratio.max():.6f}.
A fixed kernel has different relative strength on differently sized crops.

Future Wiener and deep learning experiments MUST consume this manifest.csv and
synthetic_blur/ unchanged, with original/ as the received reference crops.
Paths in original_path and synthetic_blur_path are relative to this directory.
Load with pandas.read_csv(..., dtype=str, keep_default_na=False).
Old blurred images and old experimental results are not used or overwritten.
"""
    (root/"README.md").write_text(readme, encoding="utf-8")
    write_json(root/"generation_status.json", {"status": "complete", "samples": len(manifest),
                                              "images": 2*len(manifest), "manifest_sha256": sha256(root/"manifest.csv")})
    return manifest


def ocr_environment(command="tesseract", tessdata_dir=""):
    exe = shutil.which(command)
    if exe is None:
        raise FileNotFoundError(f"Tesseract not installed: {command}")
    version = subprocess.run([exe,"--version"], capture_output=True, text=True, check=True, timeout=30)
    version_text = version.stdout + version.stderr
    args = [exe, "--list-langs"]
    if tessdata_dir:
        args += ["--tessdata-dir", str(tessdata_dir)]
    langs = subprocess.run(args, capture_output=True, text=True, check=True, timeout=30)
    listing = langs.stdout + langs.stderr
    if not tessdata_dir:
        match = re.search(r'List of available languages in "([^"]+)"', listing)
        if not match:
            raise RuntimeError("Cannot identify actual traineddata path; set TESSDATA_DIR explicitly.\n"+listing)
        tessdata_dir = match.group(1)
    model = Path(tessdata_dir).resolve()/"eng.traineddata"
    if not model.is_file():
        raise FileNotFoundError(f"Actual eng.traineddata not found: {model}")
    if not re.search(r"\btesseract 5\.3\.4\b", version_text):
        warnings.warn("Installed Tesseract differs from preferred 5.3.4; keeping it and recording actual version")
    return {**generation_environment(), "tesseract_command": str(Path(exe).resolve()),
            "tesseract_version": version_text.strip(), "tesseract_binary_sha256": sha256(exe),
            "traineddata_path": str(model), "traineddata_sha256": sha256(model),
            "tessdata_dir": str(model.parent), "language_listing": listing.strip(),
            "package_versions": {d.metadata['Name']: d.version for d in importlib.metadata.distributions()
                                 if d.metadata.get('Name')}}


def prepare_ocr(a, protocol=OCR):
    h,w = a.shape[:2]
    target = protocol["height"]
    width = max(1, round(w*target/h))
    if h != target:
        a = cv2.resize(a, (width,target), interpolation=cv2.INTER_AREA if h>target else cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(a, protocol["border"], protocol["border"], protocol["border"], protocol["border"],
                              borderType=cv2.BORDER_CONSTANT, value=tuple(protocol["border_value"]))


def edit_distance(a,b):
    prev = list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        curr = [i]
        for j,cb in enumerate(b,1):
            curr.append(min(curr[-1]+1,prev[j]+1,prev[j-1]+(ca!=cb)))
        prev = curr
    return prev[-1]


def cache_key(source_hash, protocol, env):
    return fingerprint({"input_sha256": source_hash, "protocol": protocol, "environment": env,
                        "implementation": IMPLEMENTATION})


def call_tesseract(input_path, env, protocol):
    args = [env["tesseract_command"], str(input_path), "stdout", "--tessdata-dir", env["tessdata_dir"],
            "-l", protocol["language"], "--oem", str(protocol["oem"]), "--psm", str(protocol["psm"]),
            "-c", "tessedit_char_whitelist="+protocol["whitelist"]]
    proc = subprocess.run(args, capture_output=True, timeout=protocol["timeout_seconds"])
    stderr = proc.stderr.decode("utf-8",errors="replace")
    if proc.returncode:
        raise RuntimeError(f"Tesseract exit {proc.returncode}: {stderr}")
    return proc.stdout.decode("utf-8",errors="replace"), stderr


ERROR_COLUMNS = ["sample_id","condition","attempt","stage","error","utc_time"]


class OCRRunner:
    def __init__(self, dataset_dir, manifest, run_dir, environment, protocol=None):
        self.dataset_dir, self.run_dir = Path(dataset_dir), Path(run_dir)
        self.manifest = manifest.sort_values("sample_id")
        self.environment = environment
        self.protocol = dict(OCR if protocol is None else protocol)
        self.results, self.errors = {}, []
        for d in ("ocr_inputs", "cache", "figures/case_examples"):
            (self.run_dir/d).mkdir(parents=True, exist_ok=True)
        self.flush()

    def flush(self):
        pd.DataFrame(self.errors, columns=ERROR_COLUMNS).to_csv(self.run_dir/"execution_errors.csv", index=False)
        if self.results:
            pd.DataFrame(self.results.values()).sort_values(["sample_id","condition"]).to_csv(
                self.run_dir/"predictions.csv", index=False)

    def evaluate(self, record, condition):
        sid, gt = record["sample_id"], record["ground_truth"]
        field, hash_field = (("original_path","original_sha256") if condition=="Original"
                            else ("synthetic_blur_path","blur_sha256"))
        path = safe_relative(self.dataset_dir, record[field])
        slug = "original" if condition=="Original" else "synthetic_blur"
        destination = self.run_dir/"ocr_inputs"/slug/f"{sid}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        row = {"sample_id": sid, "condition": condition, "ground_truth": gt, "image_path": str(path),
               "raw_prediction": None, "normalized_prediction": None, "correct": None,
               "edit_distance": None, "gt_length": len(gt), "empty_output": None,
               "preprocessing_seconds": 0.0, "ocr_seconds": 0.0, "status": "error", "error": "",
               "ocr_input_path": str(destination.relative_to(self.run_dir)).replace("\\","/"),
               "cache_hit": False, "attempts": 0, "stderr": "", "input_sha256": "", "cache_key": ""}
        for attempt in range(1, self.protocol["retries"]+2):
            stage = "input_read"
            row["attempts"] = attempt
            try:
                digest = sha256(path)
                row["input_sha256"] = digest
                # The dataset is immutable once generated. Changed data requires a new generation/run;
                # this check never compares against historical pilot hashes.
                if digest != record[hash_field]:
                    raise RuntimeError("Generated input changed since manifest creation; use a new validated run")
                # Per-record storage keeps attempt timing attributable even for identical pixels.
                key = fingerprint({"content_protocol_environment":cache_key(digest,self.protocol,self.environment),
                                   "sample_id":sid,"condition":condition})
                row["cache_key"] = key
                cached_path = self.run_dir/"cache"/f"{key}.json"
                if cached_path.is_file() and destination.is_file():
                    cached = json.loads(cached_path.read_text(encoding="utf-8"))
                    if cached["key"]==key and sha256(destination)==cached["ocr_input_sha256"]:
                        result = cached["result"]
                        row.update(result)
                        row["cache_hit"] = True
                        break
                stage = "preprocessing"
                started = time.perf_counter()
                try:
                    prepared = prepare_ocr(rgb(path), self.protocol)
                    Image.fromarray(prepared).save(destination, format="PNG")
                finally:
                    row["preprocessing_seconds"] += time.perf_counter()-started
                stage = "ocr"
                started = time.perf_counter()
                try:
                    raw, stderr = call_tesseract(destination, self.environment, self.protocol)
                finally:
                    row["ocr_seconds"] += time.perf_counter()-started
                row.update(raw_prediction=raw, normalized_prediction=re.sub(r"\s+", "", raw),
                           status="ok", error="", stderr=stderr)
                result_keys = ("raw_prediction","normalized_prediction","status","error","stderr",
                               "preprocessing_seconds","ocr_seconds","attempts")
                write_json(cached_path, {"key":key,"ocr_input_sha256":sha256(destination),
                                        "result":{k:row[k] for k in result_keys}})
                break
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                self.errors.append({"sample_id":sid,"condition":condition,"attempt":attempt,
                                    "stage":stage,"error":row["error"],
                                    "utc_time":datetime.now(timezone.utc).isoformat()})
                self.flush()
        if row["status"]=="ok":
            pred = row["normalized_prediction"]
            row.update(correct=pred==gt, edit_distance=edit_distance(gt,pred), empty_output=pred=="")
        self.results[(sid,condition)] = row
        return row

    def smoke(self):
        for record in self.manifest.head(3).to_dict("records"):
            for condition in CONDITIONS:
                self.evaluate(record, condition)
        self.flush()
        preview = pd.DataFrame(self.results.values())
        print(preview[["sample_id","condition","status","error"]].to_string(index=False))
        if (preview.status != "ok").any():
            warnings.warn("Smoke check has errors after retry; saved for diagnosis. Full run keeps all samples.")
        return preview

    def full(self):
        # Smoke successes use the bound disk cache; final failures are not retried more than once.
        for i,record in enumerate(self.manifest.to_dict("records"),1):
            for condition in CONDITIONS:
                prior = self.results.get((record["sample_id"],condition))
                if prior is not None and prior["status"] != "ok":
                    continue
                self.evaluate(record, condition)
            if i%25==0:
                self.flush()
                print(f"OCR: {i}/{EXPECTED_N} pairs")
        self.flush()
        predictions = pd.DataFrame(self.results.values()).sort_values(["sample_id","condition"])
        if len(predictions)!=998 or predictions.duplicated(["sample_id","condition"]).any():
            raise RuntimeError("Prediction set incomplete: expected exactly 998 unique rows")
        return predictions


PAIR_CATEGORIES = ["both_correct", "original_correct_blur_wrong", "original_wrong_blur_correct", "both_wrong"]


def summarize(predictions, expected_n=EXPECTED_N):
    if len(predictions)!=expected_n*2 or predictions.sample_id.nunique()!=expected_n:
        raise ValueError("Unexpected evaluation set; denominator will not be changed")
    if predictions.duplicated(["sample_id","condition"]).any() or set(predictions.condition)!=set(CONDITIONS):
        raise ValueError("Invalid condition pairing")
    summary = []
    for condition in CONDITIONS:
        frame = predictions[predictions.condition==condition]
        if len(frame)!=expected_n:
            raise ValueError("Wrong condition count")
        ok = frame.status.eq("ok")
        success = frame.loc[ok]
        n_correct = int(success.correct.eq(True).sum())
        empty = int(success.empty_output.eq(True).sum())
        complete = bool(ok.all())
        summary.append({"condition": condition, "expected_samples": expected_n, "completed_samples": int(ok.sum()),
            "execution_errors": int((~ok).sum()), "complete": complete, "confirmed_correct_count": n_correct,
            "correct_count": n_correct if complete else None,
            "exact_match_accuracy": n_correct/expected_n if complete else None,
            "accuracy_percent": n_correct/expected_n*100 if complete else None,
            "accuracy_lower_bound_percent": n_correct/expected_n*100,
            "accuracy_upper_bound_percent": (n_correct+int((~ok).sum()))/expected_n*100,
            "total_gt_characters": int(frame.gt_length.sum()),
            "total_edit_distance": int(success.edit_distance.sum()) if complete else None,
            "corpus_cer": float(success.edit_distance.sum())/int(frame.gt_length.sum()) if complete else None,
            "normal_empty_count": empty, "normal_empty_proportion_of_499": empty/expected_n,
            "normal_empty_proportion_of_completed": empty/int(ok.sum()) if ok.any() else None,
            "preprocessing_seconds_total": float(frame.preprocessing_seconds.sum()),
            "ocr_seconds_total": float(frame.ocr_seconds.sum()),
            "preprocessing_seconds_mean": float(frame.preprocessing_seconds.mean()),
            "ocr_seconds_mean": float(frame.ocr_seconds.mean())})
    paired = []
    for sid, group in predictions.groupby("sample_id", sort=True):
        a = group[group.condition==CONDITIONS[0]].iloc[0]
        b = group[group.condition==CONDITIONS[1]].iloc[0]
        if a.ground_truth != b.ground_truth:
            raise ValueError(f"Label mismatch within pair {sid}")
        if a.status!="ok" or b.status!="ok":
            category="execution_error"
        else:
            category = PAIR_CATEGORIES[(0 if a.correct else 2)+(0 if b.correct else 1)]
        paired.append({"sample_id":sid,"ground_truth":a.ground_truth,"category":category,
                       "original_prediction":a.normalized_prediction,"blur_prediction":b.normalized_prediction,
                       "original_correct":a.correct,"blur_correct":b.correct,
                       "original_status":a.status,"blur_status":b.status,
                       "original_path":a.image_path,"blur_path":b.image_path})
    return pd.DataFrame(summary), pd.DataFrame(paired)


def display_prediction(value, status):
    if status != "ok":
        return "<EXECUTION ERROR>"
    return "<EMPTY>" if value=="" else value


def save_analysis(predictions, runner, config):
    root = runner.run_dir
    summary, paired = summarize(predictions)
    counts = {cat:int(paired.category.eq(cat).sum()) for cat in PAIR_CATEGORIES+["execution_error"]}
    complete = bool(summary.complete.all())
    delta = float(summary.iloc[1].accuracy_percent-summary.iloc[0].accuracy_percent) if complete else None
    summary["blur_minus_original_percentage_points"] = delta
    summary.to_csv(root/"summary.csv", index=False)
    paired.to_csv(root/"paired_results.csv", index=False)
    fig, ax = plt.subplots(figsize=(7,5))
    for i,r in summary.iterrows():
        if r.complete:
            ax.bar(i,r.accuracy_percent,color=["#3b82b6","#df8542"][i])
            ax.text(i,r.accuracy_percent+1.5,f"{r.accuracy_percent:.2f}%\n{int(r.correct_count)}/499",ha="center")
        else:
            ax.text(i,40,"INCOMPLETE\nAccuracy unavailable",ha="center")
    ax.set(xticks=[0,1],xticklabels=list(CONDITIONS),ylim=(0,112),ylabel="Exact-match accuracy (%)",
           title="SVHN training crops: fixed OCR baseline")
    fig.tight_layout(); fig.savefig(root/"figures/accuracy_comparison.png",dpi=180); plt.close(fig)
    examples = []
    for category in PAIR_CATEGORIES:
        for r in paired[paired.category==category].sort_values("sample_id").head(2).itertuples():
            fig,axes = plt.subplots(1,2,figsize=(9,4))
            for ax,path,label,pred,status in zip(axes,[r.original_path,r.blur_path],CONDITIONS,
                    [r.original_prediction,r.blur_prediction],[r.original_status,r.blur_status]):
                ax.imshow(rgb(path),interpolation="nearest")
                ax.set_title(f"{label}\nOCR: {display_prediction(pred,status)}",fontsize=11,wrap=True)
                ax.axis("off")
            fig.suptitle(f"sample_id={r.sample_id} | GT={r.ground_truth}\n{category}")
            fig.tight_layout()
            name=f"figures/case_examples/{category}_{r.sample_id}.png"
            fig.savefig(root/name,dpi=160); plt.close(fig)
            examples.append({"category":category,"sample_id":r.sample_id,"figure_path":name})
    pd.DataFrame(examples,columns=["category","sample_id","figure_path"]).to_csv(root/"case_example_selection.csv",index=False)
    text = ["# SVHN controlled OCR baseline", "", f"Status: {'COMPLETE' if complete else 'INCOMPLETE'}",
            f"Dataset: `{runner.dataset_dir}`", f"Run: `{root}`", "",
            "499 received training-set crops; development/controlled cohort, not an official test set.",
            "Original is the received crop, not a guarantee of pristine ground truth.",
            "Old pilot OCR scores are excluded; old crop/resize history is not fully known.", "",
            "|Condition|Correct / 499|Accuracy|Corpus CER|Normal empty / 499|Preprocess seconds|OCR seconds|",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        metrics = (f"{int(r.correct_count)}/499|{r.accuracy_percent:.2f}%|{r.corpus_cer:.6f}"
                   if r.complete else "unavailable|unavailable|unavailable")
        text.append(f"|{r.condition}|{metrics}|{r.normal_empty_count}/499 ({r.normal_empty_proportion_of_499:.2%})|"
                    f"{r.preprocessing_seconds_total:.3f}|{r.ocr_seconds_total:.3f}|")
    text += ["",f"Blur - Original: {delta:.4f} percentage points." if complete else
             "Unresolved errors: no final accuracy, CER or percentage-point difference is reported.",
             "Errors remain in all 998 prediction rows; they are not normal empty predictions.",
             "Corpus CER is total Levenshtein edits / total ground-truth characters and may exceed 1.",
             "Timing includes attempts once per prediction; smoke-cache reuse does not double count execution.","",
             "Paired categories: "+json.dumps(counts),
             f"Exception attempts (including recovered): {len(runner.errors)}; unresolved images: {int(summary.execution_errors.sum())}.",
             "", "Actual Tesseract: "+runner.environment["tesseract_version"].splitlines()[0],
             "eng.traineddata: "+runner.environment["traineddata_path"],
             "eng SHA-256: "+runner.environment["traineddata_sha256"],
             "OCR: eng / OEM 1 / PSM 7 / digits; RGB height 128, white border 12; whitespace-only normalization.",
             "", "Failure-analysis leads (descriptive, not parameter tuning):",
             "- Compare failures with native height and kernel_size_over_height in manifest.csv.",
             "- Inspect Original failures for existing crop, illumination, resolution or natural-degradation limits.",
             "- Inspect character deletions/repetitions and normal empty outputs in the deterministic paired examples.",
             "These are inspection leads, not proven explanations or findings from unexamined cases.",
             "", "Future recovery methods must use this dataset's manifest.csv and synthetic_blur/ unchanged."]
    (root/"summary.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    write_json(root/"run_status.json", {"status":"complete" if complete else "incomplete",
              "prediction_rows":len(predictions),"paired_rows":len(paired),"paired_counts":counts,
              "blur_minus_original_percentage_points":delta,"exception_attempts":len(runner.errors),
              "unresolved_errors":int(summary.execution_errors.sum()), "config_fingerprint":fingerprint(config)})
    print((root/"summary.md").read_text(encoding="utf-8"))
    return summary, paired


def save_notebook_copy(run_dir, local_path=""):
    """Best effort; export failure never interrupts experiment/results."""
    root = Path(run_dir)
    try:
        if local_path and Path(local_path).is_file():
            shutil.copy2(local_path,root/"svhn_controlled_baseline_colab.ipynb")
            return
        from google.colab import _message
        response = _message.blocking_request("get_ipynb",timeout_sec=5)
        notebook = response.get("ipynb") if response else None
        if not isinstance(notebook,dict) or "cells" not in notebook:
            raise RuntimeError("No notebook returned by frontend")
        write_json(root/"svhn_controlled_baseline_colab.ipynb",notebook)
    except Exception as exc:
        message = f"Notebook auto-export unavailable: {type(exc).__name__}: {exc}. Save the notebook manually to {root}."
        (root/"notebook_copy_status.txt").write_text(message,encoding="utf-8")
        print(message)
