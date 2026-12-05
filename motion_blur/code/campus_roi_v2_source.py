# %% [markdown]
# # Campus ROI v2：固定 Tesseract OCR 基线
# 仅评估 Reference 与 Motion Blur；61 对 / 122 张，既有 pilot 数据，不是独立测试集。
# 从上到下运行。使用 CPU 即可。先挂载 Drive，再检查实际版本与所有输入，之后前 3 对执行检查及全量 OCR。
# 不使用源图 bbox 再裁剪；保留 B 类、9444m、9495m 和全部困难样本。无增强、恢复模型、参数搜索。
# 本文件交付时未在 Colab 执行，所有真实指标由运行生成。旧整图实验协议不同，不合并结果。

# %%
import sys, subprocess, shutil, importlib.util
from pathlib import Path

# 优先复用当前会话 / 组内已有环境；不强制升级或声称为某预期版本。
# 若有组内固定二进制/模型，在运行本单元前填写这两个路径。
TESSERACT_COMMAND = "tesseract"
TESSDATA_DIR = ""  # 留空：从实际 tesseract --list-langs 输出解析，然后显式绑定
if not shutil.which(TESSERACT_COMMAND):
    if TESSERACT_COMMAND != "tesseract":
        raise FileNotFoundError(TESSERACT_COMMAND)
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "tesseract-ocr", "tesseract-ocr-eng"], check=True)
for module, package in [("numpy", "numpy"), ("pandas", "pandas"), ("PIL", "Pillow"),
                        ("cv2", "opencv-python-headless"), ("matplotlib", "matplotlib")]:
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)
from google.colab import drive
drive.mount("/content/drive")

# %% [markdown]
# ## 配置与运行目录
# 参数预先固定：eng / OEM 1 / PSM 7 / 数字白名单；RGB，高 128，等比缩放，白边 12。
# 宽度采用 round(width × 128 / height)，最小为 1；缩小 AREA，放大 CUBIC，原高 128 时不重采样。
# 每次运行配置单元创建新 run_id。中断后在同一会话重跑后续单元可以复用绑定全部输入与环境的缓存。
# 未解决执行错误会保留 122 行记录，并将主指标留空，不能将其当成正常空输出。
# Notebook 自带交付版源码副本，VS Code Colab 无需 get_ipynb 或另行上传；副本不含运行输出，实际参数另存 config.json。
# 若修改了 notebook 源码且需归档修改版，可上传修改版并填写 NOTEBOOK_SOURCE_PATH（远程路径）。

# %%
import os, re, json, csv, hashlib, io, time, uuid, zipfile, stat, traceback, platform, base64, gzip
from datetime import datetime, timezone
from collections import defaultdict
from importlib import metadata
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

PROJECT = Path("/content/drive/MyDrive/ECE253dataset/experiment_outputs")
DATASET_OVERRIDE = ""  # 可选：指定已有数据根目录，仍严格验证内容
NOTEBOOK_SOURCE_PATH = ""  # 可选：归档自行修改版 notebook 时填写远程路径；默认使用内嵌交付版
EMBEDDED_NOTEBOOK_B64 = "__CAMPUS_ROI_NOTEBOOK_B64__"  # 构建时自动填充，不要手工修改
TARGET_VERSION = "v2_user_reviewed"
EXPECTED_PAIRS = 61
PROTOCOL = {"language": "eng", "oem": 1, "psm": 7, "whitelist": "0123456789",
            "mode": "RGB", "height": 128, "border": 12,
            "downsample": "INTER_AREA", "upsample": "INTER_CUBIC",
            "width_rounding": "python_round_min_1", "normalization": "remove_whitespace_only",
            "timeout_seconds": 30, "implementation": "campus_roi_v2_baseline_1"}
# 仅在真实 CSV 表头不匹配时显式指定列名，不推断/修改 GT，也不使用 source_* 尺寸或 bbox。
SCHEMA = {"pairs": {}, "annotations": {}}
# pairs 支持每对一行；annotations 支持每图一行或每对一行。
# 可映射字段：pair_id, ground_truth, reference_path, blur_path；长表另有 condition,image_path,width,height。
# 宽表尺寸字段为 reference_width/reference_height/blur_width/blur_height。
RUN_ID = "campus_roi_v2_baseline_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:6]
assert PROJECT.is_dir(), f"Drive 项目目录不存在：{PROJECT}"
RUN = PROJECT / "runs" / RUN_ID
RUN.mkdir(parents=True, exist_ok=False)
for folder in ["ocr_inputs", "figures/case_examples", "records", "metadata"]:
    (RUN / folder).mkdir(parents=True)

def dump_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def embedded_notebook_copy():
    # 压缩模板中的单一占位符恢复为载荷本身，重建完整交付 notebook，避免递归嵌套膨胀。
    marker = "__CAMPUS_ROI_" + "NOTEBOOK_B64__"
    if EMBEDDED_NOTEBOOK_B64 == marker:
        raise RuntimeError("此源码尚未构建为 notebook，请运行 tools/build_campus_roi_v2_notebook.py。")
    nb = json.loads(gzip.decompress(base64.b64decode(EMBEDDED_NOTEBOOK_B64, validate=True)).decode("utf-8"))
    assert nb.get("nbformat") == 4 and nb.get("cells"), "内嵌 notebook 格式无效"
    replacements = 0
    for cell in nb["cells"]:
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        replacements += source.count(marker)
        cell["source"] = source.replace(marker, EMBEDDED_NOTEBOOK_B64)
    assert replacements == 1, "内嵌 notebook 模板占位符数量不符"
    return nb

def save_notebook_snapshot(final=False):
    name = "campus_roi_v2_baseline_colab.ipynb"
    if NOTEBOOK_SOURCE_PATH:
        p = Path(NOTEBOOK_SOURCE_PATH)
        if not p.is_file():
            raise FileNotFoundError(f"NOTEBOOK_SOURCE_PATH 是远程运行时路径，文件不存在：{p}")
        nb = json.loads(p.read_text(encoding="utf-8-sig"))
        assert nb.get("nbformat") == 4 and nb.get("cells"), "指定文件不是有效 notebook"
        method, origin = "explicit_file", str(p)
    else:
        nb = embedded_notebook_copy()
        method, origin = "embedded_delivered_source", "bundled source; execution outputs are separate files"
    dump_json(RUN / name, nb)
    dump_json(RUN / "notebook_snapshot.json", {
        "method": method, "origin": origin, "file": name,
        "sha256": sha256_file(RUN / name), "final": final,
        "note": "内嵌副本为交付源码，不含本次单元输出；实际参数见 config.json，实验输出见结果文件。"})
    print("Notebook 副本已保存：", RUN / name, "[" + method + "]")

save_notebook_snapshot()
dump_json(RUN / "run_status.json", {"status": "pending_validation", "run_id": RUN_ID})
(RUN / "summary.md").write_text("尚未完成数据检查及 OCR；没有实验指标。\n", encoding="utf-8")
print("Run:", RUN)

# %% [markdown]
# ## 记录实际环境（不使用预期版本代替实际版本）
# 显式传递实际 tessdata 目录，记录引擎、可执行文件与 eng.traineddata 哈希、Python/包版本。
# 没有找到组内固定环境清单；复用当前运行时已有工具，缺失时使用 Colab apt/pip 可安装版本。

# %%
def inspect_environment(command, tessdata_dir=""):
    binary = Path(shutil.which(command) or command).resolve()
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    args = [str(binary), "--list-langs"]
    if tessdata_dir:
        args += ["--tessdata-dir", str(tessdata_dir)]
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    listing = result.stdout + result.stderr
    if not tessdata_dir:
        match = re.search(r'List of available languages in\s+"([^"]+)"', listing)
        if not match:
            raise RuntimeError("无法明确定位 tessdata，请填写 TESSDATA_DIR。实际输出：" + listing)
        tessdata_dir = match.group(1)
    model = (Path(tessdata_dir) / "eng.traineddata").resolve()
    assert model.is_file(), f"eng.traineddata 缺失：{model}"
    packages = {dist.metadata["Name"]: dist.version for dist in metadata.distributions() if dist.metadata.get("Name")}
    return {"python": sys.version, "platform": platform.platform(), "tesseract_version": version,
            "tesseract_binary": str(binary), "tesseract_binary_sha256": sha256_file(binary),
            "traineddata_path": str(model), "traineddata_sha256": sha256_file(model),
            "tessdata_dir": str(model.parent), "packages": packages,
            "cv2": cv2.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "pillow": Image.__version__, "language_listing": listing}

ENV = inspect_environment(TESSERACT_COMMAND, TESSDATA_DIR)
ENV_HASH = fingerprint(ENV)
PROTOCOL_HASH = fingerprint(PROTOCOL)
dump_json(RUN / "environment.json", ENV)
(RUN / "environment.txt").write_text(json.dumps(ENV, ensure_ascii=False, indent=2), encoding="utf-8")
CONFIG = {"run_id": RUN_ID, "project": str(PROJECT), "target_version": TARGET_VERSION,
          "expected_pairs": EXPECTED_PAIRS, "protocol": json.loads(json.dumps(PROTOCOL)), "protocol_fingerprint": PROTOCOL_HASH, "schema_overrides": SCHEMA,
          "environment_fingerprint": ENV_HASH, "dataset_kind": "previously_used_pilot",
          "conditions": ["reference", "blur"], "quality_exclusions": [], "notebook_snapshot": "campus_roi_v2_baseline_colab.ipynb"}
dump_json(RUN / "config.json", CONFIG)
print(ENV["tesseract_version"])
print("eng.traineddata:", ENV["traineddata_path"], ENV["traineddata_sha256"])

# %% [markdown]
# ## 数据发现、无损升级与严格校验
# 首先读取实际 validation.json；已有合格 v2 只读使用。旧版复制到唯一新目录再覆盖补丁。
# 实际 v1 的 validation.json 没有版本字段：按未标版本旧包记录，须通过 61 对、122 张、裁剪哈希与补丁兼容检查。
# 三个独立 ZIP 合并提取到新目录；若为真正按字节切分的 ZIP，先拼接再解压。冲突的分包成员会报错。
# 补丁只能覆盖新建副本；补丁不执行代码，不把目录名当成版本。所有被检查版本和补丁成员均留档。
# 任何标签、配对、路径、尺寸、数量问题都会阻止全量评测；不静默改变分母。

# %%
ALIASES = {
    "pair_id": ["pair_id"], "ground_truth": ["ground_truth", "gt", "label", "number"],
    "reference_path": ["reference_path", "reference_crop_path", "reference_image_path", "reference_crop", "reference_png"],
    "blur_path": ["blur_path", "blur_crop_path", "blur_image_path", "blur_crop", "blur_png"],
    "condition": ["condition"], "image_path": ["image_path", "crop_path", "relative_path", "path"],
    "width": ["crop_width", "image_width", "width", "roi_width"],
    "height": ["crop_height", "image_height", "height", "roi_height"]}
for c in ["reference", "blur"]:
    for d in ["width", "height"]:
        ALIASES[f"{c}_{d}"] = [f"{c}_crop_{d}", f"{c}_{d}"]

def column(df, key, kind, required=True):
    override = SCHEMA[kind].get(key)
    if override:
        if override not in df:
            raise ValueError(f"{kind}: 映射列不存在 {key}={override}")
        return override
    hits = [x for x in ALIASES[key] if x in df.columns]
    if len(hits) > 1:
        if not all(df[hits[0]].equals(df[x]) for x in hits[1:]):
            raise ValueError(f"{kind}: {key} 有冲突列 {hits}；请明确 SCHEMA 映射")
    if hits:
        return hits[0]
    if required:
        raise ValueError(f"{kind}: 缺少 {key}，实际表头 {list(df.columns)}；请填写 SCHEMA")
    return None

def read_csv_strings(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8-sig")

def validation_version(root):
    doc = json.loads((root / "validation.json").read_text(encoding="utf-8-sig"))
    found = []
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("version", "dataset_version", "data_version", "release") and isinstance(v, str):
                    found.append(v)
                elif isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(doc)
    declarations = set(found)
    if TARGET_VERSION in declarations and any(v != TARGET_VERSION for v in declarations):
        raise ValueError(f"validation.json 存在冲突的版本声明：{sorted(declarations)}")
    if TARGET_VERSION in found:
        return TARGET_VERSION, doc
    if any(v == "v1" or v.startswith("v1_") for v in found):
        return "v1", doc
    return ("unknown" if found else "unversioned"), doc

def safe_relative(value):
    s = str(value).replace("\\", "/")
    p = Path(s)
    if not s or p.is_absolute() or re.match(r"^[A-Za-z]:", s) or ".." in p.parts:
        raise ValueError(f"非安全相对路径：{value}")
    return p

def contained_file(root, value):
    p = root / safe_relative(value)
    if not p.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"路径越出数据集：{value}")
    return p

def dataset_table(root):
    p = read_csv_strings(root / "pairs.csv")
    a = read_csv_strings(root / "annotations.csv")
    version, validation = validation_version(root)
    for key, expected in [("pairs",61),("images",122)]:
        if key in validation and (type(validation[key]) is not int or validation[key] != expected):
            raise ValueError(f"validation.json 的 {key} 声明与固定分母不符：{validation[key]!r}，应为 {expected}")
    if version == TARGET_VERSION and "dataset_version" in p and set(p.dataset_version) != {TARGET_VERSION}:
        raise ValueError("pairs.dataset_version 与 validation.json 的 v2_user_reviewed 声明不一致")
    pc = {k: column(p, k, "pairs") for k in ["pair_id", "ground_truth", "reference_path", "blur_path"]}
    if len(p) != 61 or p[pc["pair_id"]].nunique() != 61 or (p[pc["pair_id"]] == "").any():
        raise ValueError(f"必须为 61 个唯一非空 pair_id，实际行数={len(p)} 唯一数={p[pc['pair_id']].nunique()}")
    long_form = column(a, "condition", "annotations", False) is not None
    ac = {k: column(a, k, "annotations") for k in (["pair_id", "ground_truth", "condition", "image_path", "width", "height"]
          if long_form else ["pair_id", "ground_truth", "reference_path", "blur_path", "reference_width", "reference_height", "blur_width", "blur_height"])}
    annotations = {}
    annotation_hashes = {}
    for _, row in a.iterrows():
        conditions = [row[ac["condition"]].strip().lower().replace(" ", "_")] if long_form else ["reference", "blur"]
        for c in conditions:
            c = {"original": "reference", "motion_blur": "blur"}.get(c, c)
            if c not in ("reference", "blur"):
                raise ValueError(f"annotations 未知 condition：{c}")
            key = (row[ac["pair_id"]], c)
            if key in annotations:
                raise ValueError(f"annotations 重复：{key}")
            fields = ["image_path", "width", "height"] if long_form else [f"{c}_path", f"{c}_width", f"{c}_height"]
            annotations[key] = (row[ac["ground_truth"]], *[row[ac[k]] for k in fields])
            hash_column = "crop_sha256" if long_form else f"{c}_crop_sha256"
            if hash_column in a.columns:
                digest = row[hash_column].lower()
                if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                    raise ValueError(f"annotations 裁剪图哈希格式无效：{key}")
                annotation_hashes[key] = digest
    rows, issues = [], []
    wanted = {(row[pc["pair_id"]], c) for _, row in p.iterrows() for c in ["reference", "blur"]}
    if set(annotations) != wanted:
        raise ValueError(f"annotations 键不匹配：缺失={wanted-set(annotations)}，多余={set(annotations)-wanted}")
    for _, pair in p.sort_values(pc["pair_id"], kind="stable").iterrows():
        for c in ["reference", "blur"]:
            pid, gt, rel = pair[pc["pair_id"]], pair[pc["ground_truth"]], pair[pc[c+"_path"]]
            try:
                if re.fullmatch(r"[0-9]+", gt) is None:
                    raise ValueError(f"ground_truth 必须是非空数字字符串：{gt!r}")
                path = contained_file(root, rel)
                if path.suffix.lower() != ".png" or not path.resolve().is_relative_to((root/"crops"/c).resolve()):
                    raise ValueError(f"必须指向 crops/{c}/ 下的当前 PNG：{rel}")
                agt, apath, aw, ah = annotations[(pid,c)]
                if agt != gt or contained_file(root, apath).resolve() != path.resolve():
                    raise ValueError("pairs 与 annotations 的标签/路径不一致")
                with Image.open(path) as im:
                    if im.format != "PNG":
                        raise ValueError("扩展名 PNG 但实际格式不是 PNG")
                    im.load()
                    w,h = im.size
                    rgb = im.convert("RGB")
                    pixel_hash = hashlib.sha256(f"{w}x{h}:RGB:".encode()+rgb.tobytes()).hexdigest()
                if (int(aw), int(ah)) != (w,h):
                    raise ValueError(f"裁剪图尺寸 {w,h} 与 annotations {aw,ah} 不符；不使用源图 bbox")
                file_hash = sha256_file(path)
                if (pid,c) in annotation_hashes and annotation_hashes[(pid,c)] != file_hash:
                    raise ValueError("当前 PNG 的 SHA-256 与 annotations.crop_sha256 不一致")
                quality = {k:v for k,v in pair.items() if any(t in k.lower() for t in ["quality", "flag", "note", "review", "bbox"])}
                ann_rows = a[a[ac["pair_id"]] == pid]
                quality["annotation_rows"] = ann_rows.to_dict("records")
                rows.append({"pair_id":pid, "condition":c, "ground_truth":gt, "image_path":str(safe_relative(rel)).replace("\\","/"),
                    "absolute_path":str(path.resolve()), "width":w, "height":h, "file_bytes":path.stat().st_size,
                    "sha256":file_hash, "rgb_sha256":pixel_hash, "gt_length":len(gt),
                    "quality_metadata":json.dumps(quality, ensure_ascii=False)})
            except Exception as exc:
                issues.append({"pair_id":pid, "condition":c, "image_path":rel, "error":f"{type(exc).__name__}: {exc}"})
    expected_paths = {str(contained_file(root, row[pc[c+"_path"]]).resolve()) for _,row in p.iterrows() for c in ["reference","blur"]}
    disk_paths = {str(x.resolve()) for c in ["reference","blur"] for x in (root/"crops"/c).rglob("*") if x.is_file() and x.suffix.lower()==".png"}
    if disk_paths != expected_paths:
        issues.append({"error":"PNG 文件集合不符", "extra":sorted(disk_paths-expected_paths), "missing":sorted(expected_paths-disk_paths)})
    if issues:
        raise ValueError(json.dumps(issues, ensure_ascii=False))
    manifest = pd.DataFrame(rows)
    assert len(manifest) == 122
    duplicates = []
    for field in ["absolute_path", "sha256", "rgb_sha256"]:
        for value, group in manifest.groupby(field):
            if len(group)>1:
                duplicates.append({"type":field, "value":value, "members":group[["pair_id","condition","image_path"]].to_dict("records")})
    return manifest, duplicates

def safe_extract(archive, destination, allow_replace=False):
    log = []
    with zipfile.ZipFile(archive) as z:
        members = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX/")]
        names = set()
        for info in members:
            rel = safe_relative(info.filename)
            if str(rel) in names or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"ZIP 重复成员或符号链接：{info.filename}")
            names.add(str(rel))
            target = contained_file(destination, str(rel))
            data = z.read(info)  # 同时校验 CRC
            digest = hashlib.sha256(data).hexdigest()
            if target.exists() and not allow_replace and sha256_file(target) != digest:
                raise ValueError(f"分包成员冲突：{target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            log.append({"archive":str(archive), "member":info.filename, "sha256":digest})
    return log

def find_roots(folder):
    return sorted({p.parent for p in folder.rglob("validation.json")
                   if "patch_staging" not in p.relative_to(folder).parts
                   and (p.parent/"pairs.csv").is_file() and (p.parent/"annotations.csv").is_file()}, key=str)

def validate_legacy_base(root):
    version, doc = validation_version(root)
    if version not in ("v1", "unversioned"):
        raise ValueError(f"不是可升级旧包：实际版本={version}，validation={doc}")
    m, duplicates = dataset_table(root)
    if version == "unversioned":
        # 识别已核实的旧包内容格式，而不是根据目录名推断版本。
        a = read_csv_strings(root/"annotations.csv")
        p = read_csv_strings(root/"pairs.csv")
        if doc.get("pairs") != 61 or doc.get("images") != 122 or doc.get("all_dimensions_and_pair_paths_valid") is not True:
            raise ValueError(f"未标版本包的 validation.json 与已核实旧包格式不符：{doc}")
        if "crop_sha256" not in a or len(a) != 122:
            raise ValueError("未标版本包必须提供全部 122 张裁剪图的 annotations.crop_sha256")
        if "dataset_version" in p and any(v and v != "v1" and not v.startswith("v1_") for v in p.dataset_version):
            raise ValueError("未标版本 validation 与 pairs.dataset_version 冲突，不自动应用补丁")
    return m, {"declared_version":version, "validation":doc, "verified_images":122,
               "verified_pairs":61, "duplicate_groups":len(duplicates),
               "note":"unversioned 表示元数据未声明版本，不根据目录名冒充已声明 v1"}

def validate_patch_compatibility(root, patch_root, base_manifest, base_version):
    # 对真实更新包核对全部 pair_id/标签/路径；对未替换图确认 v2 哈希已与旧图一致。
    metadata_files = [patch_root/"pairs.csv", patch_root/"annotations.csv"]
    if not all(p.is_file() for p in metadata_files):
        if base_version == "unversioned":
            raise ValueError("未标版本旧包的补丁必须包含完整 pairs.csv 和 annotations.csv")
        return {"method":"declared_v1_then_full_post_patch_validation"}
    p = read_csv_strings(metadata_files[0])
    a = read_csv_strings(metadata_files[1])
    pc = {k:column(p,k,"pairs") for k in ["pair_id","ground_truth","reference_path","blur_path"]}
    ac = {k:column(a,k,"annotations") for k in ["pair_id","ground_truth","condition","image_path","width","height"]}
    if len(p)!=61 or p[pc["pair_id"]].nunique()!=61 or len(a)!=122 or "crop_sha256" not in a:
        raise ValueError("补丁元数据必须为 61 对、122 行完整裁剪图哈希")
    expected = {}
    for _,r in p.iterrows():
        for c in ["reference","blur"]:
            expected[(r[pc["pair_id"]],c)] = (r[pc["ground_truth"]],safe_relative(r[pc[c+"_path"]]).as_posix())
    actual = {(r.pair_id,r.condition):(r.ground_truth,r.image_path) for r in base_manifest.itertuples()}
    if expected != actual:
        raise ValueError("旧包与补丁的 pair_id、标签或图片路径不一致，不能应用该补丁")
    seen, changed, unchanged = set(), [], []
    for _,r in a.iterrows():
        c = {"original":"reference","motion_blur":"blur"}.get(r[ac["condition"]],r[ac["condition"]])
        key = (r[ac["pair_id"]],c)
        rel = safe_relative(r[ac["image_path"]]).as_posix()
        if key in seen or key not in expected or expected[key] != (r[ac["ground_truth"]],rel):
            raise ValueError(f"补丁 annotations 与 pairs 不一致：{key}")
        seen.add(key)
        replacement = contained_file(patch_root,rel)
        source = replacement if replacement.is_file() else contained_file(root,rel)
        if sha256_file(source) != r["crop_sha256"].lower():
            raise ValueError(f"补丁无法形成目标 v2 内容，PNG 哈希不符：{rel}")
        with Image.open(source) as im:
            if im.size != (int(r[ac["width"]]),int(r[ac["height"]])):
                raise ValueError(f"补丁目标 PNG 尺寸不符：{rel}")
        (changed if replacement.is_file() else unchanged).append(rel)
    assert set(expected)==seen
    _, doc = validation_version(patch_root)
    if "changed_images" in doc and sorted(Path(p).name for p in changed)!=sorted(doc["changed_images"]):
        raise ValueError("补丁实际替换图片与 validation.changed_images 不一致")
    if "unchanged_images" in doc and len(unchanged)!=doc["unchanged_images"]:
        raise ValueError("补丁未替换图片数与 validation.unchanged_images 不一致")
    return {"method":"all_labels_paths_dimensions_and_crop_hashes", "changed":changed,"unchanged_count":len(unchanged)}

def choose_dataset():
    candidates = [Path(DATASET_OVERRIDE)] if DATASET_OVERRIDE else []
    if not DATASET_OVERRIDE:
        for child in sorted(PROJECT.iterdir()):
            if child.is_dir() and child.name.startswith("campus_motion_roi"):
                candidates.extend(find_roots(child))
    inventory, valid_v2, v1 = [], [], []
    for root in sorted(set(candidates), key=str):
        try:
            version, doc = validation_version(root)
            entry = {"root":str(root), "version":version, "validation":doc}
            if version == TARGET_VERSION:
                try:
                    m, dup = dataset_table(root)
                    valid_v2.append((root,m,dup,doc))
                    entry["content_valid"] = True
                except Exception as exc:
                    entry["content_valid"] = False
                    entry["error"] = str(exc)
            elif version in ("v1", "unversioned"):
                try:
                    _, base_check = validate_legacy_base(root)
                    entry["base_check"] = base_check
                    v1.append(root)
                except Exception as exc:
                    entry["content_valid"] = False
                    entry["error"] = str(exc)
            inventory.append(entry)
        except Exception as exc:
            inventory.append({"root":str(root), "error":str(exc)})
    dump_json(RUN/"dataset_inventory.json", inventory)
    if valid_v2:
        signatures = {fingerprint(x[1][["pair_id","condition","ground_truth","image_path","sha256"]].to_dict("records")) for x in valid_v2}
        if len(signatures)>1:
            raise RuntimeError("发现内容不同的多个合格 v2；请填写 DATASET_OVERRIDE，不自动选择。")
        return valid_v2[0]
    if any(x.get("version")==TARGET_VERSION for x in inventory):
        raise RuntimeError("已有声明为 v2 的目录未通过内容校验，已保存 dataset_inventory.json；不覆盖，不运行。")
    if DATASET_OVERRIDE and not v1:
        raise RuntimeError("显式 DATASET_OVERRIDE 未通过检查；详见 dataset_inventory.json，不改用其他数据。")
    patch = PROJECT/"campus_motion_roi_v2_patch.zip"
    if not patch.is_file():
        raise FileNotFoundError(f"没有合格 v2，且补丁不存在：{patch}")
    work = PROJECT/("campus_motion_roi_v2_work_" + RUN_ID.removeprefix("campus_roi_v2_baseline_"))
    work.mkdir(exist_ok=False)
    provenance = {"patch":str(patch), "patch_sha256":sha256_file(patch), "new_workspace":str(work), "members":[]}
    if v1:
        if len(v1)>1:
            signatures = {fingerprint(dataset_table(p)[0][["pair_id","condition","ground_truth","image_path","sha256"]].to_dict("records")) for p in v1}
            if len(signatures)>1:
                raise RuntimeError("存在内容不同的多个旧包候选；请指定 DATASET_OVERRIDE")
        root = work/"dataset"
        shutil.copytree(v1[0],root)
        provenance["copied_v1"] = str(v1[0])
    else:
        parts = [PROJECT/f"campus_motion_roi_v1_part{i:02d}.zip" for i in range(1,4)]
        if not all(p.is_file() for p in parts):
            raise FileNotFoundError("缺少 v1 三个分包中的一个或多个："+str(parts))
        provenance["parts"] = [{"path":str(p),"sha256":sha256_file(p)} for p in parts]
        stage = work/"base_extracted"
        stage.mkdir()
        if all(zipfile.is_zipfile(p) for p in parts):
            for p in parts:
                provenance["members"] += safe_extract(p,stage)
        else:
            merged = work/"v1_combined.zip"
            with merged.open("wb") as output:
                for p in parts:
                    with p.open("rb") as source:
                        shutil.copyfileobj(source,output)
            if not zipfile.is_zipfile(merged):
                raise ValueError("分包既非独立 ZIP，也不是可按字节拼接的 ZIP；停止，不猜测文件结构。")
            provenance["members"] += safe_extract(merged,stage)
        roots = find_roots(stage)
        if len(roots)!=1:
            raise ValueError(f"解压后数据集根目录不唯一：{roots}")
        root = roots[0]
    base_manifest, base_check = validate_legacy_base(root)
    provenance["base_check"] = base_check
    dump_json(RUN/"dataset_preparation.json",provenance)
    # 先提取补丁到隔离目录，再定位 validation.json 的父目录作为补丁根。
    patch_stage = work/"patch_staging"
    patch_stage.mkdir()
    provenance["members"] += safe_extract(patch,patch_stage)
    patch_roots = [p.parent for p in patch_stage.rglob("validation.json") if validation_version(p.parent)[0]==TARGET_VERSION]
    if len(patch_roots)!=1:
        raise ValueError("补丁必须包含唯一声明 v2_user_reviewed 的 validation.json")
    patch_root = patch_roots[0]
    outside = [p for p in patch_stage.rglob("*") if p.is_file() and not p.is_relative_to(patch_root)]
    if outside:
        raise ValueError(f"补丁根目录之外存在文件，需核对：{outside}")
    provenance["patch_compatibility"] = validate_patch_compatibility(root,patch_root,base_manifest,base_check["declared_version"])
    dump_json(RUN/"dataset_preparation.json",provenance)
    for p in patch_root.rglob("*"):
        if p.is_file():
            dest = root/p.relative_to(patch_root)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest)
    dump_json(RUN/"dataset_preparation.json",provenance)
    version,doc = validation_version(root)
    assert version==TARGET_VERSION
    m,dup = dataset_table(root)
    dump_json(work/"confirmed_v2.json", {"dataset_root":str(root),"run_id":RUN_ID,"version":version})
    return root,m,dup,doc

try:
    DATASET, MANIFEST, DUPLICATES, VALIDATION = choose_dataset()
    MANIFEST.to_csv(RUN/"input_manifest.csv",index=False,encoding="utf-8-sig")
    dump_json(RUN/"duplicate_report.json",DUPLICATES)
    metadata_names = ["validation.json","pairs.csv","annotations.csv"] + [
        name for name in ["quality_flags.csv","user_changes.csv","README.md","PATCH_README.txt"] if (DATASET/name).is_file()]
    for name in metadata_names:
        shutil.copy2(DATASET/name,RUN/"metadata"/name)
    CONFIG.update({"dataset_root":str(DATASET),"dataset_version":TARGET_VERSION,
                   "metadata_sha256":{n:sha256_file(DATASET/n) for n in metadata_names},
                   "manifest_sha256":sha256_file(RUN/"input_manifest.csv")})
    dump_json(RUN/"config.json",CONFIG)
    dump_json(RUN/"run_status.json",{"status":"validated","pairs":61,"images":122})
    print("已核实：",DATASET,TARGET_VERSION,"61 对 / 122 张；重复报告组数：",len(DUPLICATES))
    display(MANIFEST[["pair_id","condition","ground_truth","width","height"]].head(6))
    if DUPLICATES:
        print(json.dumps(DUPLICATES,ensure_ascii=False,indent=2))
except Exception as exc:
    dump_json(RUN/"validation_failure.json",{"error":str(exc),"traceback":traceback.format_exc()})
    dump_json(RUN/"run_status.json",{"status":"validation_failed","error":str(exc)})
    (RUN/"summary.md").write_text("数据校验失败；全量 OCR 未执行，未改变 61 对分母。\n\n"+str(exc),encoding="utf-8")
    raise

# %% [markdown]
# ## OCR 函数与前 3 对执行检查
# 正常空输出 status=ok、empty_output=True；读取失败/超时/非零退出码 status=error，预测与距离保持缺失。
# 发生异常时保存诊断（输入哈希、可执行文件、模型、stderr 等），按同一协议重试一次，不调整设置。
# 缓存绑定源文件与实际 OCR 输入内容、全部协议、实际环境、引擎和模型。耗时为实际工作耗时，缓存读取另计。

# %%
def levenshtein(a,b):
    previous = list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        current = [i]
        for j,cb in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(ca!=cb)))
        previous = current
    return previous[-1]

def normalize(raw):
    return "".join(raw.split())

ERROR_COLUMNS = ["pair_id","condition","attempt","phase","error","stderr","preprocessing_seconds","ocr_seconds","diagnostics"]
ERROR_EVENTS = []
if (RUN/"execution_errors.csv").exists():
    ERROR_EVENTS = read_csv_strings(RUN/"execution_errors.csv").to_dict("records")

def save_errors():
    pd.DataFrame(ERROR_EVENTS,columns=ERROR_COLUMNS).to_csv(RUN/"execution_errors.csv",index=False,encoding="utf-8-sig")

def verify_environment_unchanged():
    assert sha256_file(ENV["tesseract_binary"])==ENV["tesseract_binary_sha256"], "Tesseract binary changed"
    assert sha256_file(ENV["traineddata_path"])==ENV["traineddata_sha256"], "traineddata changed"
    assert fingerprint(PROTOCOL)==PROTOCOL_HASH, "Protocol changed; start a new run"

def prepare_ocr_input(source, input_path):
    # 仅处理当前裁剪 PNG；这里没有读取或使用任何源图坐标。
    with Image.open(source) as im:
        rgb = np.asarray(im.convert("RGB"))
    h,w = rgb.shape[:2]
    target_w = max(1,round(w*PROTOCOL["height"]/h))
    if h!=PROTOCOL["height"]:
        rgb = cv2.resize(rgb,(target_w,PROTOCOL["height"]),interpolation=cv2.INTER_AREA if h>PROTOCOL["height"] else cv2.INTER_CUBIC)
    b = PROTOCOL["border"]
    rgb = cv2.copyMakeBorder(rgb,b,b,b,b,cv2.BORDER_CONSTANT,value=(255,255,255))
    Image.fromarray(rgb).save(input_path)
    return sha256_file(input_path)

def recognize(item):
    item = dict(item)
    key = fingerprint({"pair_id":item["pair_id"],"condition":item["condition"]})[:24]
    input_path = RUN/"ocr_inputs"/(key+".png")
    record_path = RUN/"records"/(key+".json")
    binding = fingerprint({"source_sha256":item["sha256"],"protocol":PROTOCOL,"environment":ENV,
                           "ground_truth":item["ground_truth"],"dataset_version":TARGET_VERSION,"image_path":item["image_path"]})
    base = {k:item[k] for k in ["pair_id","condition","ground_truth","image_path","gt_length"]}
    prep_total = ocr_total = 0.0
    for attempt in [1,2]:
        phase,stderr = "read_preprocess",""
        prep_start = time.perf_counter()
        prep_elapsed = ocr_elapsed = 0.0
        try:
            source = Path(item["absolute_path"])
            if sha256_file(source)!=item["sha256"]:
                raise RuntimeError("源文件自校验后发生变化；必须重新启动运行，不能混用")
            if record_path.exists():
                cached = json.loads(record_path.read_text(encoding="utf-8"))
                if cached.get("binding")==binding and cached.get("status")=="ok" and input_path.is_file() and sha256_file(input_path)==cached["ocr_input_sha256"]:
                    cached["cache_hit"] = True
                    cached["cache_lookup_seconds"] = time.perf_counter()-prep_start
                    return cached
            input_hash = prepare_ocr_input(source,input_path)
            prep_elapsed = time.perf_counter()-prep_start
            phase = "ocr"
            command = [ENV["tesseract_binary"],str(input_path),"stdout","--tessdata-dir",ENV["tessdata_dir"],
                       "-l","eng","--oem","1","--psm","7","-c","tessedit_char_whitelist=0123456789"]
            started = time.perf_counter()
            try:
                result = subprocess.run(command,capture_output=True,timeout=PROTOCOL["timeout_seconds"])
                stderr = result.stderr.decode("utf-8",errors="replace")
                if result.returncode:
                    raise RuntimeError(f"Tesseract exit={result.returncode}: {stderr}")
                raw = result.stdout.decode("utf-8")
            finally:
                ocr_elapsed = time.perf_counter()-started
            normalized = normalize(raw)
            answer = {**base,"raw_prediction":raw,"normalized_prediction":normalized,
                "correct":normalized==item["ground_truth"],"edit_distance":levenshtein(item["ground_truth"],normalized),
                "empty_output":normalized=="","preprocessing_seconds":prep_total+prep_elapsed,"ocr_seconds":ocr_total+ocr_elapsed,
                "status":"ok","error":"","stderr":stderr,"binding":binding,"ocr_input_sha256":input_hash,
                "ocr_input_path":str(input_path.relative_to(RUN)),"cache_hit":False,"attempts":attempt,
                "cache_lookup_seconds":0.0}
            dump_json(record_path,answer)
            return answer
        except Exception as exc:
            if phase=="read_preprocess":
                prep_elapsed = time.perf_counter()-prep_start
            if isinstance(exc,subprocess.TimeoutExpired):
                stderr = (exc.stderr or b"").decode("utf-8",errors="replace") if isinstance(exc.stderr,(bytes,type(None))) else str(exc.stderr)
            prep_total += prep_elapsed
            ocr_total += ocr_elapsed
            diagnostics = {"source_exists":Path(item["absolute_path"]).is_file(),"binary_exists":Path(ENV["tesseract_binary"]).is_file(),
                           "model_exists":Path(ENV["traineddata_path"]).is_file(),"input_exists":input_path.is_file(),"timeout":PROTOCOL["timeout_seconds"]}
            error = f"{type(exc).__name__}: {exc}"
            ERROR_EVENTS.append({**base,"attempt":attempt,"phase":phase,"error":error,"stderr":stderr,
                                 "preprocessing_seconds":prep_elapsed,"ocr_seconds":ocr_elapsed,"diagnostics":json.dumps(diagnostics)})
            save_errors()
            print("执行错误；同配置重试" if attempt==1 else "未解决的执行错误",base["pair_id"],base["condition"],error)
    answer = {**base,"raw_prediction":None,"normalized_prediction":None,"correct":None,"edit_distance":None,
              "empty_output":None,"preprocessing_seconds":prep_total,"ocr_seconds":ocr_total,"status":"error","error":error,
              "stderr":stderr,"binding":binding,"ocr_input_path":str(input_path.relative_to(RUN)),"cache_hit":False,"attempts":2,"cache_lookup_seconds":0.0}
    dump_json(record_path,answer)
    return answer

verify_environment_unchanged()
SMOKE_IDS = sorted(MANIFEST.pair_id.unique())[:3]
SMOKE = [recognize(row) for row in MANIFEST[MANIFEST.pair_id.isin(SMOKE_IDS)].to_dict("records")]
save_errors()
pd.DataFrame(SMOKE).to_csv(RUN/"execution_check.csv",index=False,encoding="utf-8-sig")
display(pd.DataFrame(SMOKE)[["pair_id","condition","status","raw_prediction","error"]])
if any(r["status"]!="ok" for r in SMOKE):
    dump_json(RUN/"run_status.json",{"status":"smoke_failed","full_evaluation_started":False})
    (RUN/"summary.md").write_text("前 3 对执行检查仍有异常，全量 OCR 未运行。请检查 execution_errors.csv；参数不得依结果调整。",encoding="utf-8")
    raise RuntimeError("执行检查未通过；修复环境/读取故障后重跑本单元。")
print("前 3 对流程正常；未根据识别对错调整任何参数。")

# %% [markdown]
# ## 全量 OCR：始终保留全部 61 对
# 全量运行复用已验证的 6 次执行检查。每处理一张就保存记录和 predictions.csv，异常样本不删去。

# %%
assert len(MANIFEST)==122 and MANIFEST.pair_id.nunique()==61
assert len(SMOKE)==6 and all(r["status"]=="ok" for r in SMOKE)
verify_environment_unchanged()
dump_json(RUN/"run_status.json",{"status":"running","expected_images":122})
prediction_rows = []
full_started = time.perf_counter()
for i,row in enumerate(MANIFEST.to_dict("records"),1):
    prediction_rows.append(recognize(row))
    pd.DataFrame(prediction_rows).to_csv(RUN/"predictions.csv",index=False,encoding="utf-8-sig")
    if i%20==0 or i==122:
        print(f"{i}/122")
PREDICTIONS = pd.DataFrame(prediction_rows)
FULL_WALL_SECONDS = time.perf_counter()-full_started
save_errors()
assert len(PREDICTIONS)==122 and not PREDICTIONS.duplicated(["pair_id","condition"]).any()

# %% [markdown]
# ## 指标、配对分析与图表
# Exact match 固定除以 61；Corpus CER = 总编辑距离 / 总 GT 字符数，可大于 1。
# 若存在未解决执行错误，该 condition 的完整主指标留空；另报已观察正确数/61 的下界，不能当作完整准确率。
# 空输出仅统计正常执行，比例同时给出 /61 和 /正常执行数。异常对另列 execution_error，不伪装成“四类”之一。
# 示例为四类配对结果内按 pair_id 字符串排序前 2 对；显示当前原始裁剪 PNG，不做展示增强。

# %%
CATEGORIES = ["both_correct","reference_correct_blur_wrong","reference_wrong_blur_correct","both_wrong"]

def summarize(predictions):
    assert len(predictions)==122 and predictions.pair_id.nunique()==61
    assert not predictions.duplicated(["pair_id","condition"]).any()
    summaries,paired = [],[]
    for c in ["reference","blur"]:
        g = predictions[predictions.condition==c]
        assert len(g)==61
        ok = g[g.status=="ok"]
        errors = len(g)-len(ok)
        correct = int(ok.correct.eq(True).sum())
        empty = int(ok.empty_output.eq(True).sum())
        summaries.append({"condition":c,"n":61,"complete":errors==0,"execution_errors":errors,
            "correct_count":correct if errors==0 else None,"accuracy":correct/61 if errors==0 else None,
            "observed_correct_count":correct,"accuracy_lower_bound":correct/61,
            "corpus_cer":float(ok.edit_distance.sum())/int(g.gt_length.sum()) if errors==0 else None,
            "total_edit_distance":int(ok.edit_distance.sum()) if errors==0 else None,"total_gt_characters":int(g.gt_length.sum()),
            "empty_output_count":empty,"empty_output_fraction_all_61":empty/61,
            "empty_output_fraction_completed":empty/len(ok) if len(ok) else None,
            "completed_images":len(ok),"preprocessing_seconds":float(g.preprocessing_seconds.sum()),"ocr_seconds":float(g.ocr_seconds.sum())})
    for pid,g in predictions.groupby("pair_id",sort=True):
        r = g[g.condition=="reference"].iloc[0]
        b = g[g.condition=="blur"].iloc[0]
        assert r.ground_truth==b.ground_truth
        if r.status!="ok" or b.status!="ok":
            cat = "execution_error"
        else:
            cat = {(True,True):CATEGORIES[0],(True,False):CATEGORIES[1],(False,True):CATEGORIES[2],(False,False):CATEGORIES[3]}[(bool(r.correct),bool(b.correct))]
        paired.append({"pair_id":pid,"ground_truth":r.ground_truth,"reference_prediction":r.normalized_prediction,
            "blur_prediction":b.normalized_prediction,"reference_correct":r.correct,"blur_correct":b.correct,
            "reference_status":r.status,"blur_status":b.status,"category":cat})
    return pd.DataFrame(summaries),pd.DataFrame(paired)

SUMMARY,PAIRED = summarize(PREDICTIONS)
COMPLETE = bool(SUMMARY.complete.all())
DELTA_PP = (SUMMARY.loc[1,"accuracy"]-SUMMARY.loc[0,"accuracy"])*100 if COMPLETE else None
SUMMARY["blur_minus_reference_percentage_points"] = DELTA_PP
SUMMARY.to_csv(RUN/"summary.csv",index=False,encoding="utf-8-sig")
PAIRED.to_csv(RUN/"paired_results.csv",index=False,encoding="utf-8-sig")
COUNTS = {c:int(PAIRED.category.eq(c).sum()) for c in CATEGORIES+["execution_error"]}
dump_json(RUN/"paired_counts.json",COUNTS)
fig,ax = plt.subplots(figsize=(7,4.5))
for i,row in SUMMARY.iterrows():
    value = row.accuracy*100 if row.complete else 0
    ax.bar(i,value,color=["#3576ae","#d87936"][i],width=.55)
    label = f"{value:.2f}%\n{int(row.correct_count)}/61" if row.complete else f"INCOMPLETE\n{int(row.execution_errors)} execution errors"
    ax.text(i,value+2,label,ha="center",va="bottom")
ax.set(xticks=[0,1],xticklabels=["Reference","Motion Blur"],ylabel="Exact-match accuracy (%)",ylim=(0,115),
       title="Campus ROI v2 pilot | fixed Tesseract baseline" + ("" if COMPLETE else " | INCOMPLETE"))
fig.tight_layout()
fig.savefig(RUN/"figures/accuracy_comparison.png",dpi=180)
display(fig)
plt.close(fig)

def output_label(row):
    if row.status!="ok":
        return "<EXECUTION ERROR>"
    return row.normalized_prediction if row.normalized_prediction else "<EMPTY>"

example_index = []
for category in CATEGORIES:
    examples = PAIRED[PAIRED.category==category].sort_values("pair_id").head(2)
    for rank,(_,pair) in enumerate(examples.iterrows(),1):
        fig,axes = plt.subplots(1,2,figsize=(11,4))
        for ax,c in zip(axes,["reference","blur"]):
            item = MANIFEST[(MANIFEST.pair_id==pair.pair_id)&(MANIFEST.condition==c)].iloc[0]
            result = PREDICTIONS[(PREDICTIONS.pair_id==pair.pair_id)&(PREDICTIONS.condition==c)].iloc[0]
            with Image.open(item.absolute_path) as im:
                ax.imshow(im.convert("RGB"),interpolation="nearest")
            ax.axis("off")
            ax.set_title(f"{'Reference' if c=='reference' else 'Motion Blur'} | OCR: {output_label(result)}",wrap=True,fontsize=10)
        fig.suptitle(f"pair_id={pair.pair_id} | GT={pair.ground_truth}\n{category}")
        fig.tight_layout()
        relative = f"figures/case_examples/{category}_{rank}.png"
        fig.savefig(RUN/relative,dpi=160,bbox_inches="tight")
        display(fig)
        plt.close(fig)
        example_index.append({"category":category,"pair_id":pair.pair_id,"path":relative})
dump_json(RUN/"figures/case_examples/index.json",example_index)
display(SUMMARY)
print("配对计数：",COUNTS,"Blur - Reference:",DELTA_PP,"percentage points")

# %% [markdown]
# ## 保存运行报告及后续检查线索
# 以下线索由失败结果和尺寸产生，是待检查问题，不是因果判断。分辨率、照度、视角都可能影响配对差异。
# 没有失败样例时不虚构原因；未实际人工看图时不会声称已确认具体视觉原因。最多列出 3 项。

# %%
failure_ids = PAIRED.loc[PAIRED.category.isin(CATEGORIES[1:]),"pair_id"].tolist()
QUESTIONS = []
if failure_ids:
    failed_keys = PREDICTIONS.loc[(PREDICTIONS.status=="ok") & PREDICTIONS.correct.eq(False),["pair_id","condition"]]
    dims = MANIFEST.merge(failed_keys,on=["pair_id","condition"],validate="one_to_one").sort_values(["height","pair_id"])
    smallest = dims.iloc[0]
    QUESTIONS.append(f"失败样本中原始裁剪分辨率最低之一是 {smallest.pair_id}/{smallest.condition} ({smallest.width}×{smallest.height})；检查原始数字笔画是否已缺失或采样不足，统一放大无法补回信息。")
    rbad = PAIRED[PAIRED.category.isin([CATEGORIES[2],CATEGORIES[3]])].sort_values("pair_id")
    if not rbad.empty:
        QUESTIONS.append(f"Reference 也失败的样本（例如 {', '.join(rbad.pair_id.head(2))}）中，检查反光/照度、视角、背景和字符间距；不能把全部差异归因于运动模糊。")
    discrepant = PAIRED[PAIRED.category.isin(CATEGORIES[1:3])].sort_values("pair_id")
    if not discrepant.empty:
        QUESTIONS.append(f"识别对错不一致的配对（例如 {', '.join(discrepant.pair_id.head(2))}）中，逐对核对模糊拖尾、有效数字尺寸、照度与视角的共同变化；当前结果不能单独识别模糊的因果效应。")
    if len(QUESTIONS)<3:
        QUESTIONS.append("检查失败输出的缺字、重复字和多余字符是否与笔画粘连或分割有关；保留全部输出，不以 GT 修正。")
QUESTIONS = QUESTIONS[:3]
lines = ["# Campus ROI v2 固定 OCR 基线", "", "状态："+("COMPLETE" if COMPLETE else "INCOMPLETE：有未解决执行错误，完整主指标不报告"),
         f"Run ID: `{RUN_ID}`", f"数据目录：`{DATASET}`", f"版本：`{TARGET_VERSION}`；61 对 / 122 张。",
         "此前使用过的 pilot 数据；保留全部质量类别，不宣称独立测试集。", "",
         "Tesseract 实际版本："+ENV["tesseract_version"].splitlines()[0],
         "协议：eng / OEM 1 / PSM 7 / whitelist 0123456789；RGB、等比高 128、AREA 缩小/CUBIC 放大、12 px 白边。",
         f"实际 eng.traineddata：`{ENV['traineddata_path']}`；SHA-256 `{ENV['traineddata_sha256']}`。",
         "只移除输出空白字符；没有灰度增强、阈值化、锐化、去模糊、透视矫正或 GT 引导后处理。", "",
         "| Condition | Correct / 61 | Accuracy | Corpus CER | Normal empty / 61 | Unresolved errors | Prep (s) | OCR (s) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
for _,s in SUMMARY.iterrows():
    result = f"{int(s.correct_count)}/61 | {s.accuracy*100:.2f}% | {s.corpus_cer:.6f}" if s.complete else "N/A | N/A | N/A"
    lines.append(f"| {s.condition} | {result} | {int(s.empty_output_count)}/61 ({s.empty_output_fraction_all_61*100:.2f}%) | {int(s.execution_errors)} | {s.preprocessing_seconds:.3f} | {s.ocr_seconds:.3f} |")
lines += ["", "四类配对结果："]+[f"- {c}: {COUNTS[c]}" for c in CATEGORIES]
lines += [f"- execution_error: {COUNTS['execution_error']}","",
          "Blur 相对 Reference 准确率变化："+(f"{DELTA_PP:+.2f} percentage points" if COMPLETE else "N/A（不完整）"),
          f"累计异常尝试记录：{len(ERROR_EVENTS)}；未解决图片错误：{int(SUMMARY.execution_errors.sum())}。",
          f"重复文件/内容报告组数：{len(DUPLICATES)}；未去重。", f"全量单元墙钟耗时：{FULL_WALL_SECONDS:.3f} s。",
          "耗时含实际执行检查与重试工作；缓存命中复用原耗时，不重复累计同一成功记录；异常尝试详见 execution_errors.csv。",
          "CER 按总编辑距离/总 GT 字符数计算，不是逐图 CER 平均，不裁剪到 1。",
          "原始预测及正常空输出均保留；错误预测字段缺失，必须结合 status 读取。CSV 重新读取时务必 dtype=str、keep_default_na=False。",
          "", "下一步值得检查的问题（未确认因果）："]+[f"- {q}" for q in QUESTIONS]
if not QUESTIONS:
    lines.append("- 没有可用的正常执行失败样例，暂不推测视觉原因。")
lines += ["", "配对照片可能同时存在分辨率、照度、视角差异；不预设裁剪提升准确率，不将差异全部归因于模糊。",
          "旧整图实验裁剪与 OCR 设置不同，本报告未合并旧结果。没有自动调参或继续运行恢复模型。",
          "", f"结果目录：`{RUN}`", "Notebook 副本：`campus_roi_v2_baseline_colab.ipynb`",
          "执行完整性应同时查看 run_status.json、execution_errors.csv 和 validation_failure.json（若存在）。"]
(RUN/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
save_notebook_snapshot(final=True)
required = ["config.json","environment.txt","input_manifest.csv","predictions.csv","paired_results.csv","summary.csv",
            "summary.md","execution_errors.csv","figures/accuracy_comparison.png","campus_roi_v2_baseline_colab.ipynb"]
assert all((RUN/p).is_file() for p in required)
assert len(list((RUN/"ocr_inputs").glob("*.png")))==122 or not COMPLETE
dump_json(RUN/"run_status.json",{"status":"complete" if COMPLETE else "incomplete","pairs":61,"images":122,
                               "unresolved_execution_errors":int(SUMMARY.execution_errors.sum()),"completed_utc":datetime.now(timezone.utc).isoformat()})
display(Markdown((RUN/"summary.md").read_text(encoding="utf-8")))
print("所有输出：",RUN)
