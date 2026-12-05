"""Finite RGB/gray x border/no-border OCR experiment; no automatic protocol promotion."""
from pathlib import Path
from datetime import datetime, timezone
import json
import shutil
import subprocess
import tempfile
import time
import re
import warnings
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import svhn_controlled as base
from svhn_diagnostics import metrics, score_row, paired_changes, ENV_KEYS

INPUT_PROTOCOLS={"A":dict(base.OCR),"B":{**base.OCR,"border":0},
    "C":{**base.OCR,"color":"GRAY","border_value":255},
    "D":{**base.OCR,"color":"GRAY","border_value":255,"border":0}}
INPUT_NAMES={"A":"RGB + 12px white border","B":"RGB, no added border",
             "C":"GRAY + 12px white border","D":"GRAY, no added border"}
INPUT_VERSION="svhn-input-processing-v1"
MANUAL_FIELDS=["strokes_disappear","black_frame_observation","human_readability","notes","reviewed_by"]


def resize_then_prepare(rgb,protocol):
    """Resize RGB first; then explicit RGB2GRAY if requested; finally optional white border."""
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError("Expected RGB uint8")
    h,w=rgb.shape[:2];target=protocol["height"]
    a=rgb
    if h!=target:
        a=cv2.resize(a,(max(1,round(w*target/h)),target),
                     interpolation=cv2.INTER_AREA if h>target else cv2.INTER_CUBIC)
    if protocol["color"]=="GRAY":a=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    border=protocol["border"]
    if border:
        a=cv2.copyMakeBorder(a,border,border,border,border,cv2.BORDER_CONSTANT,
                            value=255 if a.ndim==2 else (255,255,255))
    return a


def recorded_path(root,value):
    p=Path(value)
    return p if p.is_absolute() else base.safe_relative(root,value)


def load_input_cohort(dataset_dir,diagnostics_dir,out):
    dataset_dir,diagnostics_dir,out=map(Path,(dataset_dir,diagnostics_dir,out))
    manifest=base.read_csv(dataset_dir/"manifest.csv")
    old=base.read_csv(diagnostics_dir/"protocols/A/predictions.csv")
    selection=base.read_csv(diagnostics_dir/"fixed_review_selection.csv")
    old_config=json.loads((diagnostics_dir/"config.json").read_text(encoding="utf-8"))
    if len(manifest)!=499 or manifest.sample_id.nunique()!=499:raise ValueError("Require 499 unique Original samples")
    if not manifest.sample_id.str.fullmatch(r"[A-Za-z0-9_-]+").all():raise ValueError("Invalid sample_id")
    if not manifest.ground_truth.str.fullmatch(r"[0-9]+").all():raise ValueError("GT must be digit strings, with leading zeros")
    if len(old)!=499 or old.sample_id.nunique()!=499:raise ValueError("Previous A must have 499 unique rows")
    joined=manifest[["sample_id","ground_truth"]].merge(old,on="sample_id",suffixes=("_manifest","_old"),validate="one_to_one")
    if len(joined)!=499 or not joined.ground_truth_manifest.eq(joined.ground_truth_old).all():
        joined.to_csv(out/"label_mapping_issue.csv",index=False)
        raise ValueError("ID/GT mismatch; do not correct GT using predictions")
    if len(selection)!=30 or selection.sample_id.nunique()!=30 or not set(selection.sample_id)<=set(manifest.sample_id):
        raise ValueError("Require the existing fixed 30 IDs; no resampling")
    rows=[];errors=[]
    for r in manifest.sort_values("sample_id").to_dict("records"):
        try:
            image=base.safe_relative(dataset_dir,r["original_path"]);a=base.rgb(image)
            h,w=a.shape[:2]
            rows.append({"sample_id":r["sample_id"],"ground_truth":r["ground_truth"],"image_path":str(image),
                         "width":w,"height":h,"input_sha256":base.sha256(image)})
        except Exception as exc:errors.append({"sample_id":r["sample_id"],"error":f"{type(exc).__name__}: {exc}"})
    pd.DataFrame(errors,columns=["sample_id","error"]).to_csv(out/"input_errors.csv",index=False)
    if errors:raise RuntimeError("Unreadable Original files; see input_errors.csv. No samples removed")
    actual=pd.DataFrame(rows);actual.to_csv(out/"input_manifest.csv",index=False)
    selection.to_csv(out/"fixed_review_selection.csv",index=False)
    actual[actual.duplicated("input_sha256",keep=False)].to_csv(out/"duplicate_content.csv",index=False)
    return actual,old,selection,old_config


def check_A_reuse(actual,old,old_config,env,diagnostics_dir,out):
    reasons=[];checks=[]
    if old_config.get("protocols",{}).get("A")!=INPUT_PROTOCOLS["A"]:reasons.append("A OCR protocol differs")
    old_env=old_config.get("environment",{})
    for key in ENV_KEYS:
        if not old_env.get(key) or old_env[key]!=env.get(key):reasons.append(f"environment differs: {key}")
    lookup=old.set_index("sample_id")
    for r in actual.itertuples():
        p=lookup.loc[r.sample_id];issues=[]
        if p.status!="ok":issues.append("old execution error")
        if p.input_sha256!=r.input_sha256:issues.append("input content changed")
        if p.normalized_prediction!=re.sub(r"\s+","",p.raw_prediction):issues.append("normalization mismatch")
        try:
            path=recorded_path(diagnostics_dir,p.ocr_input_path)
            with Image.open(path) as im:
                im.load();saved=np.array(im)
                if im.mode!="RGB":issues.append("old A input not RGB")
            expected=resize_then_prepare(base.rgb(r.image_path),INPUT_PROTOCOLS["A"])
            if not np.array_equal(saved,expected):issues.append("actual A input pixels differ")
        except Exception as exc:issues.append(f"saved A input unavailable: {exc}")
        checks.append({"sample_id":r.sample_id,"issues":"; ".join(issues)})
    audit=pd.DataFrame(checks);audit.to_csv(Path(out)/"A_reuse_input_audit.csv",index=False)
    if audit.issues.ne("").any():reasons.append("per-image check differs; rerun A in new directory")
    result={"reuse":not reasons,"reasons":reasons,"compared_environment_keys":ENV_KEYS}
    base.write_json(Path(out)/"A_reuse_decision.json",result)
    print("A reuse:",result)
    return result


class InputRunner:
    def __init__(self,actual,out,env,old,diagnostics_dir,reuse_A):
        self.actual=actual.set_index("sample_id",drop=False);self.out=Path(out);self.env=env
        self.old=old.set_index("sample_id");self.diagnostics_dir=Path(diagnostics_dir)
        self.reuse_A=reuse_A;self.errors=[];self.results={};self.save_errors()
        for key in INPUT_PROTOCOLS:
            (self.out/key/"ocr_inputs").mkdir(parents=True,exist_ok=True)
            (self.out/key/"cache").mkdir(exist_ok=True)
            base.write_json(self.out/key/"protocol.json",INPUT_PROTOCOLS[key])

    def save_errors(self):
        pd.DataFrame(self.errors,columns=["sample_id","protocol","attempt","stage","error"]).to_csv(
            self.out/"execution_errors.csv",index=False)

    def evaluate(self,sid,key):
        r=self.actual.loc[sid];p=INPUT_PROTOCOLS[key]
        prep=self.out/key/"ocr_inputs"/f"{sid}.png"
        row={"sample_id":sid,"protocol":key,"ground_truth":r.ground_truth,"image_path":r.image_path,
             "ocr_input_path":str(prep),"input_sha256":"","status":"error","error":"","raw_prediction":None,
             "preprocessing_seconds":0.,"ocr_seconds":0.,"attempts":0,"result_origin":"new_execution"}
        for attempt in [1,2]:
            stage="input";row["attempts"]=attempt
            try:
                digest=base.sha256(r.image_path);row["input_sha256"]=digest
                if digest!=r.input_sha256:raise RuntimeError("Original changed since validation; start a new validated run")
                cache_key=base.fingerprint({"input":digest,"gt":r.ground_truth,"protocol":p,"environment":self.env,
                    "implementation":INPUT_VERSION,"sample_id":sid,"key":key})
                cache=self.out/key/"cache"/f"{cache_key}.json"
                if cache.is_file() and prep.is_file():
                    saved=json.loads(cache.read_text(encoding="utf-8"))
                    if base.sha256(prep)==saved["ocr_input_sha256"]:
                        row.update(saved["row"]);row["result_origin"]="current_run_cache";break
                if key=="A" and self.reuse_A:
                    old=self.old.loc[sid]
                    shutil.copy2(recorded_path(self.diagnostics_dir,old.ocr_input_path),prep)
                    row.update(status="ok",error="",raw_prediction=old.raw_prediction,result_origin="previous_A",
                        preprocessing_seconds=float(old.preprocessing_seconds),ocr_seconds=float(old.ocr_seconds),attempts=0)
                    break
                stage="preprocessing";start=time.perf_counter()
                try:Image.fromarray(resize_then_prepare(base.rgb(r.image_path),p)).save(prep)
                finally:row["preprocessing_seconds"]+=time.perf_counter()-start
                stage="ocr";start=time.perf_counter()
                try:raw,stderr=base.call_tesseract(prep,self.env,p)
                finally:row["ocr_seconds"]+=time.perf_counter()-start
                row.update(status="ok",error="",raw_prediction=raw,stderr=stderr)
                base.write_json(cache,{"row":row,"ocr_input_sha256":base.sha256(prep)})
                break
            except Exception as exc:
                row["error"]=f"{type(exc).__name__}: {exc}"
                self.errors.append({"sample_id":sid,"protocol":key,"attempt":attempt,"stage":stage,"error":row["error"]})
                self.save_errors()
        row=score_row(row);self.results[(sid,key)]=row
        return row

    def checkpoint(self):
        frame=pd.DataFrame(self.results.values())
        for key,group in frame.groupby("protocol"):
            group.sort_values("sample_id").to_csv(self.out/key/"predictions.csv",index=False)

    def full(self):
        for key in INPUT_PROTOCOLS:
            for i,sid in enumerate(sorted(self.actual.index),1):
                prior=self.results.get((sid,key))
                if prior is None or prior["status"]=="ok":self.evaluate(sid,key)
                if i%25==0:self.checkpoint();print(f"{key}: {i}/499")
        self.checkpoint()
        all_predictions=pd.DataFrame(self.results.values()).sort_values(["protocol","sample_id"])
        if len(all_predictions)!=1996 or all_predictions.duplicated(["sample_id","protocol"]).any():
            raise RuntimeError("Expected 1996 unique predictions; do not change denominator")
        all_predictions.to_csv(self.out/"predictions.csv",index=False)
        return {key:all_predictions[all_predictions.protocol==key].copy() for key in INPUT_PROTOCOLS}


def inspect_tiff(tiff,preview,prepared,protocol):
    """Preserve TIFF; verify lossless display and compare independent PIL/OpenCV decoding."""
    tiff,preview=Path(tiff),Path(preview)
    with Image.open(tiff) as im:
        im.load();raw=np.array(im);rgb=np.array(im.convert("RGB"));mode=im.mode
        photometric=str(im.tag_v2.get(262,"unknown")) if hasattr(im,"tag_v2") else "unknown"
    Image.fromarray(rgb).save(preview)
    with Image.open(preview) as im:roundtrip=np.array(im.convert("RGB"))
    pixel_equal=bool(np.array_equal(rgb,roundtrip))
    cv_image=cv2.imread(str(tiff),cv2.IMREAD_UNCHANGED)
    cv_equal=None;decoder_error=""
    if cv_image is not None:
        if cv_image.ndim==2:cv_rgb=cv2.cvtColor(cv_image,cv2.COLOR_GRAY2RGB)
        elif cv_image.shape[2]==3:cv_rgb=cv2.cvtColor(cv_image,cv2.COLOR_BGR2RGB)
        elif cv_image.shape[2]==4:cv_rgb=cv2.cvtColor(cv_image,cv2.COLOR_BGRA2RGB)
        else:cv_rgb=cv_image
        cv_equal=bool(np.array_equal(cv_rgb,rgb))
        if not cv_equal:
            decoder_error="PIL and OpenCV decode differently; inspect original TIFF and both previews"
            if cv_rgb.dtype==np.uint8:Image.fromarray(cv_rgb).save(preview.with_name(preview.stem+"_opencv.png"))
    else:decoder_error="OpenCV could not decode TIFF; independent agreement unverified"
    values,counts=np.unique(raw,return_counts=True)
    audit={"tiff_path":str(tiff),"preview_path":str(preview),"tiff_sha256":base.sha256(tiff),
        "tiff_mode":mode,"raw_dtype":str(raw.dtype),"raw_shape":list(raw.shape),"photometric_tag":photometric,
        "raw_unique_values":values.tolist() if len(values)<=256 else ["more than 256 values"],
        "raw_value_counts":counts.tolist() if len(values)<=256 else [],
        "png_roundtrip_equal":pixel_equal,"pil_opencv_equal":cv_equal,"decoder_error":decoder_error,
        "display_verified":pixel_equal and cv_equal is True,"content_uniform":None,"content_unique_colors":None,
        "edge_black_fraction":float((np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]]).max(axis=1)==0).mean())}
    with Image.open(prepared) as im:input_size=im.size
    if (rgb.shape[1],rgb.shape[0])==input_size:
        b=protocol["border"]
        content=rgb[b:-b,b:-b] if b else rgb
        n=int(np.unique(content.reshape(-1,3),axis=0).shape[0])
        audit["content_uniform"]=n==1;audit["content_unique_colors"]=n
    return audit


def internal_probe(row,protocol,env,destination):
    """Diagnostic only: compare plain OCR with -c tessedit_write_images=1, same stdout mode."""
    folder=Path(destination);folder.mkdir(parents=True,exist_ok=True)
    result={"sample_id":row["sample_id"],"protocol":row["protocol"],"ground_truth":row["ground_truth"],
        "baseline_raw_prediction":row["raw_prediction"],"baseline_status":row["status"],
        "ordinary_status":"error","ordinary_raw_prediction":None,"ordinary_normalized_prediction":None,
        "export_ocr_status":"error","export_raw_prediction":None,"export_normalized_prediction":None,
        "raw_equal":None,"normalized_equal":None,"ordinary_vs_baseline_equal":None,
        "export_status":"unavailable","error":"","tiff_files":[],"tiff_path":"","preview_path":"",
        "display_verified":False,"content_uniform":None,"edge_black_fraction":None}
    prep=Path(row["ocr_input_path"])
    try:
        # Fresh evaluation results are already the corresponding plain call. Reused A/cache gets a fresh probe.
        if row["result_origin"]=="new_execution" and row["status"]=="ok":
            plain=row["raw_prediction"];plain_stderr=row.get("stderr","")
        else:plain,plain_stderr=base.call_tesseract(prep,env,protocol)
        result.update(ordinary_status="ok",ordinary_raw_prediction=plain,
                      ordinary_normalized_prediction=re.sub(r"\s+","",plain))
        result["ordinary_vs_baseline_equal"]=(plain==row["raw_prediction"]) if row["status"]=="ok" else None
        (folder/"ordinary_stdout.txt").write_text(plain,encoding="utf-8",newline="")
        (folder/"ordinary_stderr.txt").write_text(plain_stderr,encoding="utf-8")
    except Exception as exc:result["error"]="ordinary probe: "+str(exc)
    try:
        with tempfile.TemporaryDirectory(prefix="svhn_input_internal_") as temp:
            args=[env["tesseract_command"],str(prep.resolve()),"stdout","--tessdata-dir",env["tessdata_dir"],
                  "-l",protocol["language"],"--oem",str(protocol["oem"]),"--psm",str(protocol["psm"]),
                  "-c","tessedit_char_whitelist="+protocol["whitelist"],"-c","tessedit_write_images=1"]
            result["export_command"]=args
            p=subprocess.run(args,cwd=temp,capture_output=True,timeout=protocol["timeout_seconds"])
            stderr=p.stderr.decode("utf-8",errors="replace");raw=p.stdout.decode("utf-8",errors="replace")
            (folder/"export_stdout.txt").write_text(raw,encoding="utf-8",newline="")
            (folder/"export_stderr.txt").write_text(stderr,encoding="utf-8")
            if p.returncode:raise RuntimeError(f"Tesseract export exit {p.returncode}: {stderr}")
            normalized=re.sub(r"\s+","",raw)
            result.update(export_ocr_status="ok",export_raw_prediction=raw,export_normalized_prediction=normalized)
            if result["ordinary_status"]=="ok":
                result["raw_equal"]=raw==result["ordinary_raw_prediction"]
                result["normalized_equal"]=normalized==result["ordinary_normalized_prediction"]
            files=sorted(list(Path(temp).glob("*.tif"))+list(Path(temp).glob("*.tiff")))
            if not files:raise RuntimeError("No internal TIFF exported; no substitute binary image will be made")
            audits=[]
            for i,f in enumerate(files):
                target=folder/f"internal_{i}{f.suffix}";shutil.copy2(f,target)
                result["tiff_files"].append(str(target))
                audits.append(inspect_tiff(target,folder/f"internal_{i}_display.png",prep,protocol))
            base.write_json(folder/"tiff_audits.json",audits)
            result.update(audits[0]);result["display_verified"]=all(a["display_verified"] for a in audits)
            result["export_status"]="ok"
    except Exception as exc:result["error"]+="; internal export: "+f"{type(exc).__name__}: {exc}"
    base.write_json(folder/"probe.json",result)
    return result


def review_fixed30(runner,selection):
    rows=[];probes=[];manual=[]
    for sid in selection.sample_id:
        for key in INPUT_PROTOCOLS:
            row=runner.evaluate(sid,key);rows.append(row)
            probe=internal_probe(row,INPUT_PROTOCOLS[key],runner.env,runner.out/"review"/sid/key)
            probes.append(probe)
            manual.append({"sample_id":sid,"protocol":key,"ground_truth":row["ground_truth"],
                           **{k:"" for k in MANUAL_FIELDS}})
        runner.checkpoint()
        pd.DataFrame(rows).to_csv(runner.out/"fixed30_baseline_predictions.csv",index=False)
        pd.DataFrame(probes).to_csv(runner.out/"internal_audit.csv",index=False)
        print(f"Reviewed inputs/internal export: {sid}")
    frame=pd.DataFrame(probes)
    frame.to_csv(runner.out/"fixed30_predictions_and_export_comparison.csv",index=False)
    frame[(frame.ordinary_status!="ok")|(frame.export_ocr_status!="ok")|(frame.export_status!="ok")].to_csv(
        runner.out/"internal_export_errors.csv",index=False)
    review=pd.DataFrame(manual)
    if (runner.out/"review.csv").exists():
        prev=base.read_csv(runner.out/"review.csv").set_index(["sample_id","protocol"])
        for i,r in review.iterrows():
            if (r.sample_id,r.protocol) in prev.index:
                for k in MANUAL_FIELDS:review.at[i,k]=prev.loc[(r.sample_id,r.protocol),k]
    review.to_csv(runner.out/"review.csv",index=False)
    # If a fresh plain A call contradicts reused A, use current plain A for all 499 (same fixed settings).
    contradicted=frame.protocol.eq("A") & frame.ordinary_status.eq("ok") & frame.ordinary_vs_baseline_equal.eq(False)
    if runner.reuse_A and contradicted.any():
        runner.reuse_A=False
        for sid in runner.actual.index:runner.results.pop((sid,"A"),None)
        warnings.warn("Fresh ordinary A probes contradict old A; full stage reruns A under unchanged settings")
    base.write_json(runner.out/"A_reuse_after_probes.json",{"reuse":runner.reuse_A,"contradicting_probes":int(contradicted.sum())})
    make_contacts(runner,selection,pd.DataFrame(rows),frame)
    return frame


def make_contacts(runner,selection,rows,probes):
    by=rows.set_index(["sample_id","protocol"]);probe=probes.set_index(["sample_id","protocol"])
    folder=runner.out/"contacts";folder.mkdir(exist_ok=True)
    for page,start in enumerate(range(0,len(selection),3),1):
        ids=selection.sample_id.iloc[start:start+3].tolist()
        fig,axes=plt.subplots(len(ids),9,figsize=(25,3.6*len(ids)),squeeze=False)
        for axrow,sid in zip(axes,ids):
            original=runner.actual.loc[sid];axrow[0].imshow(base.rgb(original.image_path),interpolation="nearest")
            axrow[0].set_title(f"{sid} | GT={original.ground_truth}\nOriginal {original.width}x{original.height}",fontsize=9)
            for i,key in enumerate(INPUT_PROTOCOLS):
                r=by.loc[(sid,key)];p=probe.loc[(sid,key)]
                with Image.open(r.ocr_input_path) as im:axrow[1+i*2].imshow(np.array(im.convert("RGB")),interpolation="nearest")
                raw=repr(p.ordinary_raw_prediction) if p.ordinary_status=="ok" else "<ERROR>"
                norm=p.ordinary_normalized_prediction or "<EMPTY>" if p.ordinary_status=="ok" else "<ERROR>"
                axrow[1+i*2].set_title(f"{key} actual input\nraw={raw}\nnorm={norm}",fontsize=8,wrap=True)
                ax=axrow[2+i*2]
                if p.preview_path:
                    with Image.open(p.preview_path) as im:ax.imshow(np.array(im.convert("RGB")),interpolation="nearest")
                ax.set_title(f"{key} internal\ntext match={p.normalized_equal}\ndisplay checked={p.display_verified}",fontsize=8)
            for ax in axrow:ax.axis("off")
        fig.suptitle("Fixed 30: Original, actual inputs and Tesseract internal TIFF previews / no enhancement")
        fig.tight_layout(rect=(0,0,1,.97));fig.savefig(folder/f"fixed30_page_{page:02d}.png",dpi=150);plt.close(fig)


def summarize_inputs(results,probes,out):
    out=Path(out);summary=[];details=[];changes=[]
    final=pd.concat(results.values()).set_index(["sample_id","protocol"])
    probes=probes.copy()
    for index,row in probes.iterrows():
        p=final.loc[(row.sample_id,row.protocol)]
        comparable=row.ordinary_status=="ok" and p.status=="ok"
        probes.loc[index,"full_comparison_available"]=comparable
        probes.loc[index,"matches_full_raw"]=(row.ordinary_raw_prediction==p.raw_prediction) if comparable else None
        probes.loc[index,"matches_full_normalized"]=(row.ordinary_normalized_prediction==p.normalized_prediction) if comparable else None
    probes.to_csv(out/"review_vs_full_predictions.csv",index=False)
    a=metrics(results["A"])
    for key in INPUT_PROTOCOLS:
        m=metrics(results[key]);summary.append({"protocol":key,"input":INPUT_NAMES[key],**m,
            "vs_A_percentage_points":m["accuracy_percent"]-a["accuracy_percent"] if m["complete"] and a["complete"] else None})
        if key!="A":
            detail,change=paired_changes(results["A"],results[key],key);details.append(detail);changes.append(change)
    summary=pd.DataFrame(summary);changes=pd.DataFrame(changes)
    summary.to_csv(out/"summary.csv",index=False);changes.to_csv(out/"paired_changes.csv",index=False)
    pd.concat(details,ignore_index=True).to_csv(out/"paired_details.csv",index=False)
    contrasts=[]
    for before,after,factor in [("A","B","remove_border_RGB"),("C","D","remove_border_GRAY"),
                                ("A","C","RGB_to_GRAY_with_border"),("B","D","RGB_to_GRAY_no_border")]:
        detail,change=paired_changes(results[before],results[after],factor)
        bm,am=metrics(results[before]),metrics(results[after])
        contrasts.append({"before":before,"after":after,"factor":factor,**change,
            "changed_predictions":int((detail.pair_complete & detail.reference_prediction.ne(detail.comparison_prediction)).sum()),
            "accuracy_change_percentage_points":am["accuracy_percent"]-bm["accuracy_percent"] if am["complete"] and bm["complete"] else None})
    contrasts=pd.DataFrame(contrasts);contrasts.to_csv(out/"factor_contrasts.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,col,title in zip(axes,["accuracy_percent","empty_percent"],["Exact-match accuracy","Normal empty outputs"]):
        for i,r in summary.iterrows():
            if r.complete:
                ax.bar(i,r[col],color=["#4477aa","#66aa88","#ccaa55","#aa6688"][i])
                count=int(r.correct) if col=="accuracy_percent" else int(r.normal_empty_count)
                ax.text(i,r[col]+2,f"{r[col]:.2f}%\n{count}/499",ha="center",fontsize=9)
            else:ax.text(i,30,"INCOMPLETE",rotation=90)
        ax.set(xticks=range(4),xticklabels=list(INPUT_PROTOCOLS),ylim=(0,115),title=title,ylabel="Percent")
    fig.tight_layout();fig.savefig(out/"accuracy_and_empty.png",dpi=170);plt.close(fig)
    write_input_conclusions(summary,changes,contrasts,probes,out)
    return summary,changes,contrasts


def write_input_conclusions(summary,changes,contrasts,probes,out):
    lines=["SVHN 有限输入处理对照：同一499张 training crops（开发集）", "",
        "本轮 A=RGB+12白边，B=RGB无额外白边，C=GRAY+12白边，D=GRAY无额外白边。",
        "与上一轮高度/PSM对照的字母含义不同；本轮全部 height128、OEM1、PSM7、eng、数字白名单。",
        "处理顺序：RGB缩放 -> 可选 COLOR_RGB2GRAY -> 可选白边。无额外边框不代表裁剪。", "",
        "全量结果："]
    for r in summary.itertuples():
        if r.complete:lines.append(f"{r.protocol}：{int(r.correct)}/499 = {r.accuracy_percent:.2f}%；CER={r.corpus_cer:.6f}；空输出{r.normal_empty_count}/499。")
        else:lines.append(f"{r.protocol}：结果不完整，执行错误{r.execution_errors}；不报告完整accuracy/CER。")
    lines += ["", "1. 白边/颜色处理是否参与失败？"]
    for r in contrasts.itertuples():
        delta=f"{r.accuracy_change_percentage_points:+.2f}个百分点" if pd.notna(r.accuracy_change_percentage_points) else "未完整执行"
        lines.append(f"{r.before}→{r.after}（{r.factor}）：{delta}；修复{r.repaired}，损坏{r.damaged}，未解决配对{r.unresolved_pairs}。")
    for name,subset in [("去掉额外白边",contrasts[contrasts.factor.str.startswith("remove_border")]),
                        ("RGB转灰度",contrasts[contrasts.factor.str.startswith("RGB_to_GRAY")])]:
        if subset.repaired.sum()>0:
            lines.append(f"{name}在上述固定对照中修复了部分原本错误的样本，支持该输入因素参与这些样本的失败；同时必须计入被损坏的样本，不能泛化到所有错误。")
        elif subset.changed_predictions.sum()>0:
            lines.append(f"{name}改变了部分OCR输出，但这些对照未修复任何完整号码，尚无其改善整串识别的证据。")
        elif subset.unresolved_pairs.sum():
            lines.append(f"{name}的对照存在未完成配对，证据不完整。")
        else:lines.append(f"{name}的这些固定对照未改变任何正常OCR输出，本轮没有观察到它参与失败的输出证据。")
    lines += ["这些是固定两因素对照下的实际输入处理效应，不证明某个具体的 Tesseract 内部机制。",
              "还需结合固定30张内部图核对；30张来自上轮结果分层抽取，不能用其准确率代表499张。"]
    by=probes.set_index(["sample_id","protocol"])
    for before,after in [("A","B"),("A","C"),("C","D"),("B","D")]:
        eligible=0;contrast_restored=0;empty_to_correct=0
        for sid in probes.sample_id.unique():
            x,y=by.loc[(sid,before)],by.loc[(sid,after)]
            valid=bool(x.display_verified and y.display_verified and x.normalized_equal==True and y.normalized_equal==True
                       and x.matches_full_normalized==True and y.matches_full_normalized==True)
            if not valid:continue
            eligible+=1
            if x.content_uniform==True and y.content_uniform==False:contrast_restored+=1
            if x.ordinary_normalized_prediction=="" and y.ordinary_normalized_prediction==y.ground_truth:empty_to_correct+=1
        lines.append(f"固定30张 {before}→{after}：文本/显示核查通过的配对{eligible}；内部内容由单色变为非单色{contrast_restored}；普通OCR由空变正确{empty_to_correct}。")
    lines += ["单色内容表示导出图内没有空间对比；非单色不等于数字笔画正确。具体笔画/黑框观察填入 review.csv，不自动编造。",
              "", "2. 哪个固定协议整体更合适？"]
    if summary.complete.all():
        best=summary[summary.accuracy_percent==summary.accuracy_percent.max()]
        labels="、".join(best.protocol)
        lines.append(f"按预定的整串准确率优先标准，本轮整体更合适的候选为{labels}（{best.iloc[0].accuracy_percent:.2f}%）。同分时并列，不逐图选协议。")
        lines.append("CER与空输出率同时保留；这是该开发集上的选择证据，不是独立泛化验证。正式基线不自动更换。")
    else:lines.append("仍有执行错误，暂不确定整体更合适的协议。")
    unavailable=int(probes.export_status.ne("ok").sum())
    compared=probes.ordinary_status.eq("ok") & probes.export_ocr_status.eq("ok")
    raw_mismatch=int((compared & probes.raw_equal.eq(False)).sum())
    norm_mismatch=int((compared & probes.normalized_equal.eq(False)).sum())
    lines += ["", "3. 尚不能解释的问题与核查限制",
              f"内部图未成功导出{unavailable}项；普通/导出OCR已完成对比{int(compared.sum())}项，raw不一致{raw_mismatch}，归一化不一致{norm_mismatch}。",
              f"TIFF→PNG无损且PIL/OpenCV解码一致{int(probes.display_verified.eq(True).sum())}/{len(probes)}项；不一致项不可用展示图认定笔画消失。",
              f"诊断普通OCR与全量结果归一化一致{int(probes.matches_full_normalized.eq(True).sum())}/{len(probes)}项；其余项见 review_vs_full_predictions.csv。",
              "只有完成两种解码与PNG像素核对的项，才排除了本轮展示转换造成的丢笔画假象；这不定位Tesseract内部哪个阶段造成变化。",
              "上轮已存在倾斜、自然退化和未知裁剪历史；本轮不改GT，也不能保证解释所有残余错误。",
              "输入处理与空白边可能有交互；不能将A→D的变化全部归因于其中一个因素。",
              "到此停止：没有新一轮搜索、增强、反色、恢复或训练，也不自动更换正式基线。"]
    text="\n".join(lines)+"\n";(Path(out)/"analysis_zh.txt").write_text(text,encoding="utf-8");print(text)


def save_input_notebook(out,path=""):
    base.save_notebook_copy(out,path)
    p=Path(out)/"svhn_controlled_baseline_colab.ipynb"
    if p.exists():p.replace(Path(out)/"svhn_input_processing_colab.ipynb")
