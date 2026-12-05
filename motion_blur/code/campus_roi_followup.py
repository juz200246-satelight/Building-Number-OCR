"""Prepared campus ROI experiments. No discovery, upgrades, or baseline OCR."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
import time
import warnings
import numpy as np
import pandas as pd
from PIL import Image
import cv2

PROTOCOL = {"language":"eng", "oem":1, "psm":7, "whitelist":"0123456789",
            "mode":"RGB", "height":128, "border":12, "downsample":"INTER_AREA",
            "upsample":"INTER_CUBIC", "width_rounding":"python_round_min_1",
            "normalization":"remove_whitespace_only", "timeout_seconds":30,
            "implementation":"campus_roi_v2_baseline_1"}
PROTOCOL_KEYS = tuple(k for k in PROTOCOL if k != "implementation")

def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8-sig")

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()

FIXED_PROTOCOL_FINGERPRINT = fingerprint(PROTOCOL)

def write_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)

def relative_file(root, path):
    rel=Path(str(path).replace("\\","/"))
    if not str(path) or rel.is_absolute() or ".." in rel.parts or re.match(r"^[A-Za-z]:",str(rel)):
        raise ValueError(f"图片路径必须相对于指定数据目录：{path}")
    target=(Path(root)/rel).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError(f"图片路径越出数据目录：{path}")
    return target

def load_prepared_dataset(dataset_dir):
    """pairs.csv is authoritative; historical annotations/version/hash are advisory."""
    root=Path(dataset_dir)
    pairs=read_csv(root/"pairs.csv")
    required={"pair_id","ground_truth","reference_path","blur_path"}
    if not required.issubset(pairs):
        raise ValueError(f"pairs.csv 缺少必要列：{sorted(required-set(pairs))}")
    if len(pairs)!=61 or pairs.pair_id.nunique()!=61 or pairs.pair_id.str.strip().eq("").any():
        raise ValueError("需要 61 个唯一且非空 pair_id；不会改变分母")
    if not pairs.ground_truth.str.fullmatch(r"[0-9]+").all():
        raise ValueError("ground_truth 必须是完整非空数字字符串，不能缺失或含空白")
    rows=[]
    for p in pairs.sort_values("pair_id").itertuples():
        for condition in ("reference","blur"):
            rel=getattr(p,condition+"_path")
            path=relative_file(root,rel)
            with Image.open(path) as im:
                im.load()
                if im.format!="PNG":
                    raise ValueError(f"应使用当前裁剪 PNG：{path}")
                width,height=im.size
            rows.append({"pair_id":p.pair_id,"condition":condition,"ground_truth":p.ground_truth,
                         "image_path":str(Path(rel.replace("\\","/"))).replace("\\","/"),
                         "absolute_path":str(path),"width":width,"height":height,
                         "sha256":sha256(path),"gt_length":len(p.ground_truth)})
    manifest=pd.DataFrame(rows)
    if len(manifest)!=122 or manifest.duplicated(["pair_id","condition"]).any():
        raise ValueError("必须有 122 条唯一配对图片记录")
    notes=[]
    for field in ("absolute_path","sha256"):
        if manifest.duplicated(field,keep=False).any():
            notes.append(f"发现重复 {field}，已保留全部样本，不去重")
    metadata={"dataset_dir":str(root),"current_images":122,"current_pairs":61}
    try:
        doc=json.loads((root/"validation.json").read_text(encoding="utf-8-sig"))
        metadata["validation"]=doc
        if doc.get("version",doc.get("dataset_version"))!="v2_user_reviewed":
            notes.append("历史 validation.json 的版本声明缺失或不同；记录后继续使用显式指定目录")
        if doc.get("pairs",61)!=61 or doc.get("images",122)!=122:
            notes.append("历史 validation.json 数量与当前有效清单不一致；以实际 61 对/122 张为准")
    except (OSError,ValueError,AttributeError) as e:
        metadata["validation_error"]=str(e)
        notes.append("历史 validation.json 缺失或不可解析；继续运行")
    if "dataset_version" in pairs:
        metadata["pair_versions"]=sorted(set(pairs.dataset_version))
        if set(pairs.dataset_version)!={"v2_user_reviewed"}:
            notes.append("pairs.csv 历史 dataset_version 与目标名称不同；标签/配对检查通过后继续")
    try:
        annotations=read_csv(root/"annotations.csv")
        if {"pair_id","condition"}.issubset(annotations) and not annotations.duplicated(["pair_id","condition"]).any():
            lookup=annotations.set_index(["pair_id","condition"])
            actual_keys=set(zip(manifest.pair_id,manifest.condition))
            if set(lookup.index)!=actual_keys:
                notes.append("历史 annotations.csv 图片键集合不同；以当前 pairs.csv 为准")
            mismatches=[]
            for r in manifest.itertuples():
                key=(r.pair_id,r.condition)
                if key not in lookup.index:
                    continue
                old=lookup.loc[key]
                for field,current in [("ground_truth",r.ground_truth),("crop_path",r.image_path),
                                      ("crop_width",str(r.width)),("crop_height",str(r.height)),("crop_sha256",r.sha256)]:
                    if field in old and old[field]!=current:
                        mismatches.append({"pair_id":r.pair_id,"condition":r.condition,"field":field})
            metadata["annotation_mismatches"]=mismatches
            if mismatches:
                notes.append(f"历史 annotations.csv 有 {len(mismatches)} 项标签/路径/尺寸/哈希差异；仅提示，不阻止运行")
        else:
            notes.append("历史 annotations.csv 键缺失或重复；继续使用当前 pairs.csv")
    except (OSError,ValueError,pd.errors.ParserError) as e:
        notes.append(f"历史 annotations.csv 不可用：{e}；继续运行")
    metadata["warnings"]=notes
    metadata["metadata_sha256"]={n:sha256(root/n) for n in ("pairs.csv","annotations.csv","validation.json") if (root/n).is_file()}
    for note in notes:
        warnings.warn(note,stacklevel=2)
    return manifest,metadata

def normalize(raw):
    return "".join(raw.split())

def levenshtein(a,b):
    previous=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        current=[i]
        for j,cb in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(ca!=cb)))
        previous=current
    return previous[-1]

def scored(row):
    r=dict(row)
    r["gt_length"]=len(r["ground_truth"])
    if r["status"]=="ok":
        prediction=normalize(r["raw_prediction"])
        r.update(normalized_prediction=prediction,correct=prediction==r["ground_truth"],
                 edit_distance=levenshtein(r["ground_truth"],prediction),empty_output=prediction=="")
    else:
        r.update(normalized_prediction=None,correct=None,edit_distance=None,empty_output=None)
    return r

def metric_summary(frame):
    """Identical fixed 61 denominator and corpus CER; no per-image CER mean."""
    if len(frame)!=61 or frame.pair_id.nunique()!=61:
        raise ValueError("每组指标必须保留全部 61 个唯一配对样本")
    ok=frame[frame.status=="ok"]
    errors=61-len(ok)
    correct=int(ok.correct.eq(True).sum())
    empty=int(ok.empty_output.eq(True).sum())
    return {"n":61,"complete":errors==0,"execution_errors":errors,
            "correct_count":correct if not errors else None,"accuracy":correct/61 if not errors else None,
            "observed_correct_count":correct,"accuracy_lower_bound":correct/61,
            "corpus_cer":float(ok.edit_distance.sum())/int(frame.gt_length.sum()) if not errors else None,
            "empty_output_count":empty,"empty_output_fraction_all_61":empty/61,
            "empty_output_fraction_completed":empty/len(ok) if len(ok) else None,
            "total_gt_characters":int(frame.gt_length.sum()),
            "total_edit_distance":int(ok.edit_distance.sum()) if not errors else None,
            "preprocessing_seconds":float(pd.to_numeric(frame.preprocessing_seconds).sum()),
            "ocr_seconds":float(pd.to_numeric(frame.ocr_seconds).sum())}

def load_completed_baseline(run_dir, manifest):
    """Read only. Incompatible content invalidates comparison, never triggers baseline OCR."""
    root=Path(run_dir)
    predictions=read_csv(root/"predictions.csv")
    if len(predictions)!=122 or predictions.duplicated(["pair_id","condition"]).any():
        raise ValueError("指定的已完成基线必须有 122 条唯一预测，不能自动重跑补齐")
    predictions=pd.DataFrame([scored(r) for r in predictions.to_dict("records")])
    def optional_json(name):
        try:
            value=json.loads((root/name).read_text(encoding="utf-8-sig"))
            if not isinstance(value,dict):
                raise ValueError("应为 JSON 对象")
            return value
        except (OSError,ValueError) as e:
            warnings.warn(f"基线历史 {name} 不可用：{e}；继续保留成绩但不认定直接可比",stacklevel=2)
            return {}
    config=optional_json("config.json")
    environment=optional_json("environment.json")
    keys=["pair_id","condition","ground_truth","sha256"]
    new_values=manifest[keys].sort_values(keys[:2]).reset_index(drop=True)
    try:
        old=read_csv(root/"input_manifest.csv")
        old_values=old[keys].sort_values(keys[:2]).reset_index(drop=True)
        valid_content=old_values.equals(new_values)
    except (OSError,ValueError,KeyError,pd.errors.ParserError):
        valid_content=False
    valid_labels=predictions[keys[:3]].sort_values(keys[:2]).reset_index(drop=True).equals(new_values[keys[:3]])
    valid_protocol=all(config.get("protocol",{}).get(k)==PROTOCOL[k] for k in PROTOCOL_KEYS)
    complete=predictions.status.eq("ok").all()
    comparable=bool(valid_content and valid_labels and valid_protocol and complete)
    reason={"input_content_matches":valid_content,"prediction_labels_match":valid_labels,
            "protocol_matches":valid_protocol,"complete":bool(complete),"comparable":comparable}
    if not comparable:
        warnings.warn("当前输入/标签/协议与已完成基线不兼容；旧成绩仅作历史记录，不自动重跑，配对增益不计算",stacklevel=2)
    return predictions,environment,reason

def prepare_input(source, destination):
    with Image.open(source) as im:
        rgb=np.asarray(im.convert("RGB"))
    h,w=rgb.shape[:2]
    target_w=max(1,round(w*128/h))
    if h!=128:
        rgb=cv2.resize(rgb,(target_w,128),interpolation=cv2.INTER_AREA if h>128 else cv2.INTER_CUBIC)
    rgb=cv2.copyMakeBorder(rgb,12,12,12,12,cv2.BORDER_CONSTANT,value=(255,255,255))
    Image.fromarray(rgb).save(destination)

def inspect_environment(command="tesseract", tessdata_dir=""):
    binary=Path(shutil.which(command) or command).resolve()
    version=subprocess.run([str(binary),"--version"],capture_output=True,text=True,check=True).stdout.strip()
    if not tessdata_dir:
        result=subprocess.run([str(binary),"--list-langs"],capture_output=True,text=True,check=True)
        match=re.search(r'List of available languages in\s+"([^"]+)"',result.stdout+result.stderr)
        if not match:
            raise RuntimeError("请显式填写 tessdata_dir，不能猜测模型路径")
        tessdata_dir=match.group(1)
    model=(Path(tessdata_dir)/"eng.traineddata").resolve()
    return {"tesseract_version":version,"tesseract_binary":str(binary),"tesseract_binary_sha256":sha256(binary),
            "traineddata_path":str(model),"traineddata_sha256":sha256(model),"tessdata_dir":str(model.parent),
            "cv2":cv2.__version__,"numpy":np.__version__,"pandas":pd.__version__,"pillow":Image.__version__}

def environment_identity(env):
    keys=("tesseract_version","tesseract_binary_sha256","traineddata_sha256","cv2","numpy","pillow")
    return {k:env.get(k) for k in keys}

def cache_binding(item, restored_sha, parameters, environment):
    return fingerprint({"pair_id":item["pair_id"],"source_sha256":item["sha256"],
                        "restored_sha256":restored_sha,"ground_truth":item["ground_truth"],
                        "method_parameters":parameters,"protocol":PROTOCOL,"environment":environment_identity(environment),
                        "evaluator":"prepared_roi_followup_1"})

def evaluate_restored_method(manifest, method_name, image_dir, parameters, environment, cache_dir, output_dir):
    """OCR only on explicit restored blur outputs. Never runs reference or raw-blur OCR."""
    if method_name.lower() in {"reference","blur","motion blur","baseline","original"}:
        raise ValueError("已完成的基线只读复用；此入口只接受新的去模糊方法")
    if fingerprint(PROTOCOL)!=FIXED_PROTOCOL_FINGERPRINT:
        raise ValueError("本次 OCR 协议固定；请恢复既定配置，不重新调参")
    rows=manifest[manifest.condition=="blur"].to_dict("records")
    if len(rows)!=61:
        raise ValueError("去模糊方法必须覆盖全部 61 张 Blur")
    cache_dir=Path(cache_dir)
    output_dir=Path(output_dir)
    cache_dir.mkdir(parents=True,exist_ok=True)
    inputs=output_dir/"ocr_inputs"
    inputs.mkdir(parents=True,exist_ok=True)
    results=[]
    errors=[]
    for item in rows:
        key=fingerprint(item["pair_id"])[:24]
        target=inputs/(key+".png")
        base={k:item[k] for k in ("pair_id","ground_truth","image_path","gt_length")}
        base.update(condition=method_name,method=method_name)
        prep_total=ocr_total=0.0
        for attempt in (1,2):
            start=time.perf_counter()
            prep=ocr=0.0
            phase="preprocessing"
            try:
                if sha256(item["absolute_path"])!=item["sha256"]:
                    raise ValueError("输入在清单读取后改变，请重建当前清单；旧缓存不能复用")
                # Restored directory mirrors the dataset-relative layout: crops/blur/*.png.
                restored=relative_file(image_dir,item["image_path"])
                digest=sha256(restored)
                binding=cache_binding(item,digest,{"method":method_name,"parameters":parameters},environment)
                record_path=cache_dir/(binding+".json")
                input_cache=cache_dir/(binding+".png")
                if record_path.exists() and input_cache.exists():
                    try:
                        cached=json.loads(record_path.read_text(encoding="utf-8"))
                    except (OSError,ValueError):
                        cached={}
                    if cached.get("binding")==binding and cached.get("status")=="ok" and sha256(input_cache)==cached.get("ocr_input_sha256"):
                        shutil.copy2(input_cache,target)
                        result={**cached,**base,"cache_hit":True,"ocr_input_path":str(target)}
                        break
                prepare_input(restored,target)
                prep=time.perf_counter()-start
                phase="ocr"
                begin=time.perf_counter()
                try:
                    run=subprocess.run([environment["tesseract_binary"],str(target),"stdout","--tessdata-dir",environment["tessdata_dir"],
                                        "-l","eng","--oem","1","--psm","7","-c","tessedit_char_whitelist=0123456789"],
                                       capture_output=True,timeout=30)
                    if run.returncode:
                        raise RuntimeError(run.stderr.decode("utf-8",errors="replace"))
                    raw=run.stdout.decode("utf-8")
                finally:
                    ocr=time.perf_counter()-begin
                result=scored({**base,"raw_prediction":raw,"status":"ok","error":"", "cache_hit":False,
                               "preprocessing_seconds":prep_total+prep,"ocr_seconds":ocr_total+ocr,
                               "ocr_input_path":str(target),"ocr_input_sha256":sha256(target),"binding":binding,
                               "restored_sha256":digest,"source_sha256":item["sha256"]})
                shutil.copy2(target,input_cache)
                write_json(record_path,result)
                break
            except Exception as exc:
                if phase=="preprocessing":
                    prep=time.perf_counter()-start
                prep_total+=prep
                ocr_total+=ocr
                message=f"{type(exc).__name__}: {exc}"
                errors.append({"pair_id":item["pair_id"],"method":method_name,"attempt":attempt,"phase":phase,"error":message})
                result=scored({**base,"raw_prediction":None,"status":"error","error":message,"cache_hit":False,
                               "preprocessing_seconds":prep_total,"ocr_seconds":ocr_total})
        results.append(result)
        pd.DataFrame(results).to_csv(output_dir/"predictions.csv",index=False,encoding="utf-8-sig")
        pd.DataFrame(errors,columns=["pair_id","method","attempt","phase","error"]).to_csv(output_dir/"execution_errors.csv",index=False,encoding="utf-8-sig")
    return pd.DataFrame(results)

def paired_comparison(raw_blur, restored):
    pairs=raw_blur[["pair_id","ground_truth","correct","status"]].merge(
        restored[["pair_id","ground_truth","correct","status"]],on=["pair_id","ground_truth"],suffixes=("_blur","_restored"),validate="one_to_one")
    if len(pairs)!=61:
        raise ValueError("方法对比必须包含相同标签的完整 61 对")
    def classify(r):
        if r.status_blur!="ok" or r.status_restored!="ok":
            return "execution_error"
        return {(True,True):"both_correct",(True,False):"blur_correct_restored_wrong",
                (False,True):"blur_wrong_restored_correct",(False,False):"both_wrong"}[(bool(r.correct_blur),bool(r.correct_restored))]
    pairs["category"]=[classify(r) for r in pairs.itertuples()]
    return pairs
