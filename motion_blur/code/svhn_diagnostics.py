"""Staged SVHN development diagnostics. No restoration, training or protocol selection."""
from pathlib import Path
from datetime import datetime, timezone
import json
import re
import shutil
import subprocess
import tempfile
import time
import warnings
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import svhn_controlled as base

N = 499
SEED = 253
DIAGNOSTIC_VERSION = "svhn-diagnostics-v1"
PROTOCOLS = {"A":dict(base.OCR), "B":{**base.OCR,"height":64},
             "C":{**base.OCR,"psm":8}, "D":{**base.OCR,"psm":13}}
HEIGHT_GROUPS = ["<32","32-63",">=64"]
ENV_KEYS = ["python","OpenCV","NumPy","Pillow","tesseract_version",
            "tesseract_binary_sha256","traineddata_sha256"]
REVIEW_FIELDS = ["crop_problem","human_readability","complex_background","tilt_or_multiline",
                 "internal_stroke_loss","notes","reviewed_by","reviewed_at"]


def height_group(h):
    return "<32" if int(h)<32 else "32-63" if int(h)<64 else ">=64"


def validated_history(dataset_dir, baseline_dir, out):
    """Only explicit paths; no discovery, substitution or historical-version enforcement."""
    dataset_dir,baseline_dir,out = map(Path,(dataset_dir,baseline_dir,out))
    manifest=base.read_csv(dataset_dir/"manifest.csv")
    old=base.read_csv(baseline_dir/"predictions.csv")
    config=json.loads((baseline_dir/"config.json").read_text(encoding="utf-8"))
    required={"sample_id","ground_truth","original_path","synthetic_blur_path"}
    if not required.issubset(manifest):
        raise ValueError(f"manifest.csv missing: {required-set(manifest)}")
    if len(manifest)!=N or manifest.sample_id.nunique()!=N:
        raise ValueError(f"Expected 499 unique samples, found {len(manifest)} rows / {manifest.sample_id.nunique()} IDs")
    if not manifest.sample_id.str.fullmatch(r"[A-Za-z0-9_-]+").all():
        raise ValueError("Invalid/empty sample_id")
    if not manifest.ground_truth.str.fullmatch(r"[0-9]+").all():
        raise ValueError("Labels must be nonempty digit strings, including leading zeros")
    needed={"sample_id","ground_truth","condition","raw_prediction","normalized_prediction",
            "status","image_path","ocr_input_path","input_sha256"}
    if not needed.issubset(old):
        raise ValueError(f"predictions.csv missing: {needed-set(old)}")
    if len(old)!=998 or old.duplicated(["sample_id","condition"]).any():
        raise ValueError("Historical predictions require 998 unique sample/condition rows")
    for condition in ["Original","Synthetic Blur"]:
        group=old[old.condition==condition]
        joined=manifest[["sample_id","ground_truth"]].merge(group,on="sample_id",suffixes=("_manifest","_prediction"),validate="one_to_one")
        if len(joined)!=N or not joined.ground_truth_manifest.eq(joined.ground_truth_prediction).all():
            joined.to_csv(out/"label_mapping_issue.csv",index=False)
            raise ValueError("Sample/label mapping mismatch. Review label_mapping_issue.csv; never correct labels from OCR")
    rows,issues=[],[]
    for r in manifest.sort_values("sample_id").to_dict("records"):
        try:
            op=base.safe_relative(dataset_dir,r["original_path"])
            bp=base.safe_relative(dataset_dir,r["synthetic_blur_path"])
            a,b=base.rgb(op),base.rgb(bp)
            if a.shape!=b.shape:
                raise ValueError("Original/9x9 dimensions differ")
            h,w=a.shape[:2]
            rows.append({**r,"original_absolute_path":str(op),"blur9_absolute_path":str(bp),
                         "width":w,"height":h,"aspect_ratio":w/h,"gt_length":len(r["ground_truth"]),
                         "height_group":height_group(h),"current_original_sha256":base.sha256(op),
                         "current_blur9_sha256":base.sha256(bp)})
        except Exception as exc:
            issues.append({"sample_id":r["sample_id"],"error":f"{type(exc).__name__}: {exc}"})
    pd.DataFrame(issues,columns=["sample_id","error"]).to_csv(out/"input_errors.csv",index=False)
    if issues:
        raise RuntimeError(f"Unreadable/mismatched images: {len(issues)}. See input_errors.csv; no samples removed")
    actual=pd.DataFrame(rows)
    actual.to_csv(out/"input_manifest.csv",index=False)
    duplicate=actual[actual.duplicated("current_original_sha256",keep=False)]
    duplicate[["sample_id","current_original_sha256"]].to_csv(out/"duplicate_content.csv",index=False)
    if len(duplicate): warnings.warn("Duplicate content recorded; all 499 samples retained")
    base.write_json(out/"input_field_names.json",{"manifest":list(manifest.columns),"predictions":list(old.columns),"config":list(config)})
    return actual,old,config


def metrics(frame):
    n=len(frame)
    ok=frame.status.eq("ok")
    success=frame[ok]
    correct=int(success.correct.eq(True).sum())
    empty=int(success.empty_output.eq(True).sum())
    complete=bool(ok.all())
    return {"N":n,"completed":int(ok.sum()),"execution_errors":int((~ok).sum()),"complete":complete,
            "confirmed_correct":correct,"correct":correct if complete else None,
            "accuracy_percent":100*correct/n if complete and n else None,
            "total_gt_characters":int(frame.gt_length.sum()),
            "corpus_cer":float(success.edit_distance.sum())/int(frame.gt_length.sum()) if complete and n else None,
            "normal_empty_count":empty,"empty_percent":100*empty/n if n else None}


def score_row(row):
    row=dict(row)
    row["gt_length"]=len(row["ground_truth"])
    if row["status"]=="ok":
        row["normalized_prediction"]=re.sub(r"\s+","",row["raw_prediction"])
        pred=row["normalized_prediction"]
        row.update(correct=pred==row["ground_truth"],empty_output=pred=="",
                   edit_distance=base.edit_distance(row["ground_truth"],pred))
    else:
        row.update(normalized_prediction=None,correct=None,empty_output=None,edit_distance=None)
    return row


def old_condition_table(old,condition):
    return pd.DataFrame([score_row(r) for r in old[old.condition==condition].to_dict("records")])


def original_statistics(actual,original,out,prefix="original_A"):
    out=Path(out);(out/"tables").mkdir(parents=True,exist_ok=True);(out/"figures").mkdir(exist_ok=True)
    numeric=actual[["width","height","aspect_ratio","gt_length"]].astype(float)
    numeric.describe(percentiles=[.1,.25,.5,.75,.9]).to_csv(out/"tables/source_distributions.csv")
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,col in zip(axes.flat,numeric):
        ax.hist(numeric[col],bins=np.arange(.5,numeric[col].max()+1.5) if col=="gt_length" else 24,
                color="#3b82b6",edgecolor="white")
        ax.set(xlabel=col,ylabel="Samples",title=f"Native {col}" if col!="gt_length" else "GT character count")
    fig.tight_layout();fig.savefig(out/"figures/source_distributions.png",dpi=160);plt.close(fig)
    joined=original.merge(actual[["sample_id","height_group","height","width","aspect_ratio"]],on="sample_id",validate="one_to_one")
    tables={}
    for field in ["height_group","gt_length"]:
        keys=HEIGHT_GROUPS if field=="height_group" else sorted(joined.gt_length.unique())
        rows=[{"group":key,**metrics(joined[joined[field]==key])} for key in keys]
        tables[field]=pd.DataFrame(rows)
        tables[field].to_csv(out/f"tables/{prefix}_by_{field}.csv",index=False)
    return tables


def reuse_check(actual,old,old_config,env,baseline_dir,condition,out):
    """A reuse audit, not a rule that blocks valid inputs or installs older packages."""
    reasons=[];checks=[]
    if old_config.get("ocr")!=PROTOCOLS["A"]: reasons.append("OCR protocol differs")
    prev=old_config.get("environment",{})
    for key in ENV_KEYS:
        if not prev.get(key) or prev[key]!=env.get(key): reasons.append(f"environment differs: {key}")
    by_id=old[old.condition==condition].set_index("sample_id")
    kind="original" if condition=="Original" else "blur9"
    for r in actual.to_dict("records"):
        p=by_id.loc[r["sample_id"]]
        image_path=Path(r[f"{kind}_absolute_path"])
        issues=[]
        if p.status!="ok": issues.append("previous execution error")
        if p.input_sha256!=r[f"current_{kind}_sha256"]: issues.append("image content changed")
        if p.ground_truth!=r["ground_truth"]: issues.append("label mismatch")
        if p.normalized_prediction!=re.sub(r"\s+","",p.raw_prediction): issues.append("old normalization differs")
        try:
            prepared_path=base.safe_relative(baseline_dir,p.ocr_input_path)
            expected=base.prepare_ocr(base.rgb(image_path),PROTOCOLS["A"])
            actual_input=base.rgb(prepared_path)
            with Image.open(prepared_path) as im:
                if im.mode!="RGB":issues.append("saved OCR input is not RGB")
            if not np.array_equal(expected,actual_input):
                issues.append("saved OCR pixels differ from current A preparation")
        except Exception as exc:
            issues.append(f"saved OCR input unavailable: {type(exc).__name__}: {exc}")
        checks.append({"sample_id":r["sample_id"],"condition":condition,"issues":"; ".join(issues)})
    audit=pd.DataFrame(checks);audit.to_csv(Path(out)/f"reuse_input_check_{kind}.csv",index=False)
    if audit.issues.ne("").any(): reasons.append("per-image reuse checks failed; see audit CSV")
    decision={"condition":condition,"reuse":not reasons,"reasons":reasons,
              "environment_keys_compared":ENV_KEYS,"input_issue_count":int(audit.issues.ne("").sum())}
    base.write_json(Path(out)/f"reuse_decision_{kind}.json",decision)
    print(condition,": reuse previous OCR" if decision["reuse"] else ": run current A; "+"; ".join(reasons))
    return decision


def input_table(actual,kind):
    return pd.DataFrame({"sample_id":actual.sample_id,"ground_truth":actual.ground_truth,
                         "image_path":actual[f"{kind}_absolute_path"]})


class DiagnosticRunner:
    def __init__(self,out,env):
        self.out,self.env=Path(out),env
        self.errors=[]
        self.save_errors()

    def save_errors(self):
        pd.DataFrame(self.errors,columns=["tag","sample_id","attempt","stage","error"]).to_csv(
            self.out/"execution_errors.csv",index=False)

    def run(self,tag,inputs,protocol,reuse=None,baseline_dir=None):
        if len(inputs)!=N or inputs.sample_id.nunique()!=N:
            raise ValueError("Expected 499 samples; do not change denominator")
        folder=self.out/tag
        (folder/"ocr_inputs").mkdir(parents=True,exist_ok=True)
        (folder/"cache").mkdir(exist_ok=True)
        base.write_json(folder/"protocol.json",protocol)
        old_by_id=reuse.set_index("sample_id") if reuse is not None else None
        results=[]
        for i,r in enumerate(inputs.sort_values("sample_id").to_dict("records"),1):
            sid=r["sample_id"];source=Path(r["image_path"])
            prep=folder/"ocr_inputs"/f"{sid}.png"
            row={**r,"tag":tag,"status":"error","error":"","raw_prediction":None,
                 "ocr_input_path":str(prep),"preprocessing_seconds":0.,"ocr_seconds":0.,
                 "new_preprocessing_seconds":0.,"new_ocr_seconds":0.,"attempts":0,"input_sha256":"",
                 "reuse_origin":"current_execution","stderr":""}
            for attempt in [1,2]:
                stage="read_input"
                row["attempts"]=attempt
                try:
                    digest=base.sha256(source);row["input_sha256"]=digest
                    key=base.fingerprint({"input":digest,"ground_truth":r["ground_truth"],"protocol":protocol,"environment":self.env,
                                          "version":DIAGNOSTIC_VERSION,"sample_id":sid,"tag":tag})
                    cache=folder/"cache"/f"{key}.json"
                    if cache.is_file() and prep.is_file():
                        saved=json.loads(cache.read_text(encoding="utf-8"))
                        if saved["ocr_input_sha256"]==base.sha256(prep):
                            row.update(saved["result"])
                            row.update(r)
                            row["ocr_input_path"]=str(prep)
                            row.update(reuse_origin="current_run_cache",new_preprocessing_seconds=0.,new_ocr_seconds=0.)
                            break
                    if old_by_id is not None:
                        p=old_by_id.loc[sid]
                        # The decision was made for this exact old input hash. Recheck after stage boundaries.
                        if digest!=p.input_sha256:
                            raise RuntimeError("Input changed after reuse decision; repeat validation/decision")
                        shutil.copy2(base.safe_relative(baseline_dir,p.ocr_input_path),prep)
                        row.update(status="ok",raw_prediction=p.raw_prediction,error="",reuse_origin="previous_baseline",
                                   preprocessing_seconds=float(p.preprocessing_seconds),ocr_seconds=float(p.ocr_seconds),
                                   source_prediction_run=str(baseline_dir),attempts=0)
                        break
                    stage="preprocessing";start=time.perf_counter()
                    try: Image.fromarray(base.prepare_ocr(base.rgb(source),protocol)).save(prep)
                    finally: row["preprocessing_seconds"]+=time.perf_counter()-start
                    stage="ocr";start=time.perf_counter()
                    try: raw,stderr=base.call_tesseract(prep,self.env,protocol)
                    finally: row["ocr_seconds"]+=time.perf_counter()-start
                    row.update(status="ok",error="",raw_prediction=raw,stderr=stderr,
                               new_preprocessing_seconds=row["preprocessing_seconds"],new_ocr_seconds=row["ocr_seconds"])
                    base.write_json(cache,{"ocr_input_sha256":base.sha256(prep),"result":row})
                    break
                except Exception as exc:
                    row["error"]=f"{type(exc).__name__}: {exc}"
                    self.errors.append({"tag":tag,"sample_id":sid,"attempt":attempt,"stage":stage,"error":row["error"]})
                    self.save_errors()
            results.append(score_row(row))
            if i%25==0:
                pd.DataFrame(results).to_csv(folder/"predictions.csv",index=False)
                print(f"{tag}: {i}/499")
        result=pd.DataFrame(results)
        result.to_csv(folder/"predictions.csv",index=False)
        base.write_json(folder/"status.json",{"complete":bool(result.status.eq("ok").all()),"rows":len(result)})
        return result


def paired_changes(reference,comparison,name):
    a=reference.set_index("sample_id");b=comparison.set_index("sample_id")
    if set(a.index)!=set(b.index):raise ValueError("Paired sample IDs differ")
    rows=[]
    for sid in sorted(a.index):
        x,y=a.loc[sid],b.loc[sid]
        if x.ground_truth!=y.ground_truth:raise ValueError("Paired labels differ")
        ok=x.status=="ok" and y.status=="ok"
        rows.append({"sample_id":sid,"comparison":name,"ground_truth":x.ground_truth,
                     "reference_prediction":x.normalized_prediction,"comparison_prediction":y.normalized_prediction,
                     "pair_complete":ok,"reference_status":x.status,"comparison_status":y.status,
                     "repaired":bool(ok and not x.correct and y.correct),
                     "damaged":bool(ok and x.correct and not y.correct),
                     "empty_to_correct":bool(ok and x.empty_output and y.correct),
                     "empty_to_wrong":bool(ok and x.empty_output and not y.empty_output and not y.correct),
                     "correct_to_empty":bool(ok and x.correct and y.empty_output)})
    detail=pd.DataFrame(rows)
    summary={"comparison":name,"N":len(detail),"paired_completed":int(detail.pair_complete.sum()),
             "unresolved_pairs":int((~detail.pair_complete).sum())}
    for col in ["repaired","damaged","empty_to_correct","empty_to_wrong","correct_to_empty"]:
        summary[col]=int(detail[col].sum())
    return detail,summary


def protocol_analysis(results,out):
    out=Path(out);(out/"tables").mkdir(exist_ok=True)
    summaries=[];pairs=[];changes=[]
    a=metrics(results["A"])
    for key in ["A","B","C","D"]:
        m=metrics(results[key]);delta=m["accuracy_percent"]-a["accuracy_percent"] if m["complete"] and a["complete"] else None
        summaries.append({"protocol":key,"height":PROTOCOLS[key]["height"],"psm":PROTOCOLS[key]["psm"],
                          **m,"vs_A_percentage_points":delta})
        if key!="A":
            detail,summary=paired_changes(results["A"],results[key],key)
            pairs.append(detail);changes.append(summary)
    summary=pd.DataFrame(summaries);change=pd.DataFrame(changes)
    summary.to_csv(out/"tables/protocol_summary.csv",index=False)
    change.to_csv(out/"tables/protocol_paired_changes.csv",index=False)
    pd.concat(pairs,ignore_index=True).to_csv(out/"tables/protocol_paired_details.csv",index=False)
    pd.concat([f.assign(protocol=k) for k,f in results.items()],ignore_index=True).to_csv(out/"protocol_predictions.csv",index=False)
    return summary,change


def fixed_review_selection(original):
    rng=np.random.default_rng(SEED)
    groups={"empty":original.status.eq("ok") & original.empty_output.eq(True),
            "nonempty_wrong":original.status.eq("ok") & original.empty_output.eq(False) & original.correct.eq(False),
            "correct":original.status.eq("ok") & original.correct.eq(True)}
    parts=[]
    for category,mask in groups.items():
        pool=original.loc[mask].sort_values("sample_id")
        selected=pool.iloc[rng.choice(len(pool),size=min(10,len(pool)),replace=False)].sort_values("sample_id")
        parts.append(selected.assign(review_category=category))
    return pd.concat(parts,ignore_index=True)


def export_internal(prepared,destination,env,protocol):
    """Only Tesseract's own image output. No substitute thresholding."""
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    record={"status":"unavailable","reason":"","files":[],"raw_prediction":None}
    try:
        with tempfile.TemporaryDirectory(prefix="svhn_tess_internal_") as temp:
            tmp=Path(temp)
            args=[env["tesseract_command"],str(Path(prepared).resolve()),str(tmp/"out"),
                  "--tessdata-dir",env["tessdata_dir"],"-l",protocol["language"],
                  "--oem",str(protocol["oem"]),"--psm",str(protocol["psm"]),
                  "-c","tessedit_char_whitelist="+protocol["whitelist"],"-c","tessedit_write_images=1"]
            record["command"]=args
            p=subprocess.run(args,cwd=tmp,capture_output=True,timeout=protocol["timeout_seconds"])
            record["stderr"]=p.stderr.decode("utf-8",errors="replace")
            if p.returncode:raise RuntimeError(f"exit {p.returncode}: {record['stderr']}")
            output=tmp/"out.txt"
            if output.exists():record["raw_prediction"]=output.read_bytes().decode("utf-8",errors="replace")
            files=sorted(list(tmp.glob("*.tif"))+list(tmp.glob("*.tiff")))
            if not files:raise RuntimeError("Tesseract returned no TIFF internal image; this build may not export it")
            for i,f in enumerate(files):
                target=destination/f"internal_{i}{f.suffix}"
                shutil.copy2(f,target)
                with Image.open(target) as im:im.load()
                record["files"].append(str(target))
            record["status"]="ok"
    except Exception as exc:
        record["reason"]=f"{type(exc).__name__}: {exc}"
    base.write_json(destination/"export_status.json",record)
    return record


def review_contacts(selection,actual,env,out):
    out=Path(out);review_dir=out/"review";review_dir.mkdir(exist_ok=True)
    info=actual.set_index("sample_id");records=[]
    for r in selection.to_dict("records"):
        sid=r["sample_id"];folder=review_dir/sid;folder.mkdir(exist_ok=True)
        orig=folder/"original.png";prepared=folder/"actual_ocr_input.png"
        shutil.copy2(info.loc[sid,"original_absolute_path"],orig)
        shutil.copy2(r["ocr_input_path"],prepared)
        internal=export_internal(prepared,folder,env,PROTOCOLS["A"])
        if internal["raw_prediction"] is not None:
            internal["matches_A_normalized"]=re.sub(r"\s+","",internal["raw_prediction"])==r["normalized_prediction"]
            base.write_json(folder/"export_status.json",internal)
        records.append({"sample_id":sid,"category":r["review_category"],"ground_truth":r["ground_truth"],
                        "width":int(info.loc[sid,"width"]),"height":int(info.loc[sid,"height"]),
                        "raw_prediction":r["raw_prediction"],"normalized_prediction":r["normalized_prediction"],
                        "original_path":str(orig),"ocr_input_path":str(prepared),
                        "internal_path":internal["files"][0] if internal["files"] else "",
                        "internal_status":internal["status"],"internal_export_reason":internal["reason"],
                        **{f:"" for f in REVIEW_FIELDS}})
    review=pd.DataFrame(records,columns=["sample_id","category","ground_truth","width","height","raw_prediction",
        "normalized_prediction","original_path","ocr_input_path","internal_path","internal_status","internal_export_reason"]+REVIEW_FIELDS)
    if (out/"review.csv").exists():
        previous=base.read_csv(out/"review.csv").set_index("sample_id")
        for i,r in review.iterrows():
            if r.sample_id in previous.index:
                for field in REVIEW_FIELDS:review.at[i,field]=previous.loc[r.sample_id,field]
    review.to_csv(out/"review.csv",index=False)
    selection[["sample_id","review_category"]].to_csv(out/"fixed_review_selection.csv",index=False)
    for category,group in review.groupby("category",sort=False):
        for page,start in enumerate(range(0,len(group),5),1):
            chunk=group.iloc[start:start+5]
            fig,axes=plt.subplots(len(chunk),3,figsize=(15,3.8*len(chunk)),squeeze=False)
            for axes_row,(_,r) in zip(axes,chunk.iterrows()):
                paths=[r.original_path,r.ocr_input_path,r.internal_path]
                titles=[f"{r.sample_id} | GT={r.ground_truth} | native {r.width}x{r.height}",
                        f"Actual A input | raw={r.raw_prediction!r}\nnormalized={r.normalized_prediction or '<EMPTY>'}",
                        "Tesseract internal" if r.internal_path else "INTERNAL UNAVAILABLE (see review.csv)"]
                for ax,path,title in zip(axes_row,paths,titles):
                    if path:
                        with Image.open(path) as im:ax.imshow(np.array(im.convert("RGB")),interpolation="nearest")
                    ax.set_title(title,fontsize=10,wrap=True);ax.axis("off")
            fig.suptitle(f"A review: {category} | seed=253 | display fit only, no enhancement",fontsize=13)
            fig.tight_layout(rect=(0,0,1,.98));fig.savefig(review_dir/f"contact_{category}_{page}.png",dpi=140);plt.close(fig)
    return review


def sized_kernel(k):
    kernel=np.zeros((k,k),np.float64);kernel[k//2,:]=1
    matrix=cv2.getRotationMatrix2D(((k-1)/2,(k-1)/2),18,1)
    kernel=cv2.warpAffine(kernel,matrix,(k,k),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    kernel/=kernel.sum()
    if not np.isfinite(kernel).all() or (kernel<0).any() or not np.isclose(kernel.sum(),1):raise ValueError("Invalid kernel")
    return kernel


def generate_strengths(actual,dataset_dir,new_dir):
    dataset_dir,new_dir=Path(dataset_dir),Path(new_dir)
    new_dir.mkdir(parents=True,exist_ok=False)
    (new_dir/"kernels").mkdir()
    old_config=json.loads((dataset_dir/"degradation_config.json").read_text(encoding="utf-8"))
    old_env=json.loads((dataset_dir/"generation_environment.json").read_text(encoding="utf-8"))
    kernels={3:sized_kernel(3),5:sized_kernel(5),9:np.load(dataset_dir/"motion_kernel.npy",allow_pickle=False)}
    shutil.copy2(dataset_dir/"motion_kernel.npy",new_dir/"kernels/kernel_9.npy")
    for k,kernel in kernels.items():
        if k!=9:np.save(new_dir/f"kernels/kernel_{k}.npy",kernel)
        np.savetxt(new_dir/f"kernels/kernel_{k}.csv",kernel,delimiter=",",fmt="%.18e")
        fig,ax=plt.subplots(figsize=(4,3));im=ax.imshow(kernel,cmap="viridis",interpolation="nearest")
        ax.set_title(f"Actual {k}x{k} kernel, OpenCV +18 deg");fig.colorbar(im,ax=ax)
        fig.tight_layout();fig.savefig(new_dir/f"kernels/kernel_{k}.png",dpi=150);plt.close(fig)
    for k in [3,5]:(new_dir/f"blur{k}").mkdir()
    rows=[]
    for r in actual.to_dict("records"):
        a=base.rgb(r["original_absolute_path"])
        if base.sha256(r["original_absolute_path"])!=r["current_original_sha256"]:
            raise RuntimeError("Original changed after validation; restart into a new run")
        row={"sample_id":r["sample_id"],"ground_truth":r["ground_truth"],"width":r["width"],"height":r["height"],
             "original_path":r["original_absolute_path"],"blur9_path":r["blur9_absolute_path"],
             "original_sha256":r["current_original_sha256"],"blur9_sha256":base.sha256(r["blur9_absolute_path"])}
        for k in [3,5]:
            rel=f"blur{k}/{r['sample_id']}.png";p=new_dir/rel
            Image.fromarray(base.synthetic_blur(a,kernels[k])).save(p)
            b=base.rgb(p)
            if b.shape!=a.shape:raise RuntimeError("Generated dimensions mismatch")
            row[f"blur{k}_path"]=rel;row[f"blur{k}_sha256"]=base.sha256(p)
        for k in [3,5,9]:row[f"kernel{k}_over_height"]=k/r["height"]
        rows.append(row)
    manifest=pd.DataFrame(rows);manifest.to_csv(new_dir/"manifest.csv",index=False)
    base.write_json(new_dir/"generation_environment.json",base.generation_environment())
    base.write_json(new_dir/"degradation_config.json",{
        "new_conditions":[3,5],"reused_condition":9,"angle":18,"rotation":"OpenCV getRotationMatrix2D",
        "initial_kernel":"float64 zeros; central row 1; center ((k-1)/2,(k-1)/2)",
        "warpAffine":"INTER_LINEAR, BORDER_CONSTANT=0, (k,k); normalize by sum",
        "filter":"native RGB uint8 -> float64 filter2D ddepth=-1, anchor=(-1,-1), BORDER_REFLECT_101",
        "quantization":"clip [0,255], np.rint (ties to even), uint8 PNG; OCR resize follows",
        "actual_kernel_matrices":{str(k):v.tolist() for k,v in kernels.items()},
        "original_9x9_config":old_config,"original_9x9_generation_environment":old_env,
        "source_dataset":str(dataset_dir),"additional_degradations":[],
        "note":"filter2D is correlation; discrete 3x3 direction is coarse; no physical distance/speed calibration"})
    (new_dir/"README.txt").write_text(
        "499 SVHN training crops; development experiment. No clean-ground-truth claim.\n"
        "manifest.csv: Original and blur9 paths are absolute references to the existing dataset; blur3/blur5 paths are relative here.\n"
        "Existing 9x9 PNGs are reused, not regenerated. Original files are not cropped again.\n"
        "New 3x3/5x5 are native-size float64 correlation -> clip/rint/uint8. OCR resizing happens afterward.\n"
        "Kernel size/image height is recorded. Discrete size changes are not calibrated phone travel or speed; 3x3 direction is coarse.\n"
        "Future restoration comparisons should read this exact manifest and these same files; do not replace them with OCR inputs.\n",
        encoding="utf-8")
    tables={"Original":input_table(actual,"original"),"blur9":input_table(actual,"blur9")}
    for k in [3,5]:
        tables[f"blur{k}"]=pd.DataFrame({"sample_id":manifest.sample_id,"ground_truth":manifest.ground_truth,
                                        "image_path":manifest[f"blur{k}_path"].map(lambda p:str(new_dir/p))})
    return manifest,tables


def strength_analysis(results,actual,selection,out):
    out=Path(out);summary=[];grouped=[];pair_summaries=[];pair_details=[]
    reference=metrics(results["Original"])
    for label in ["Original","blur3","blur5","blur9"]:
        f=results[label];m=metrics(f)
        delta=m["accuracy_percent"]-reference["accuracy_percent"] if m["complete"] and reference["complete"] else None
        summary.append({"condition":label,**m,"vs_Original_percentage_points":delta})
        joined=f.merge(actual[["sample_id","height_group"]],on="sample_id",validate="one_to_one")
        for group in HEIGHT_GROUPS:
            grouped.append({"condition":label,"height_group":group,**metrics(joined[joined.height_group==group])})
        if label!="Original":
            detail,change=paired_changes(results["Original"],f,label)
            pair_details.append(detail);pair_summaries.append(change)
    summary=pd.DataFrame(summary)
    summary.to_csv(out/"tables/strength_summary.csv",index=False)
    pd.DataFrame(grouped).to_csv(out/"tables/strength_by_height.csv",index=False)
    pd.DataFrame(pair_summaries).to_csv(out/"tables/strength_paired_changes.csv",index=False)
    pd.concat(pair_details,ignore_index=True).to_csv(out/"tables/strength_paired_details.csv",index=False)
    pd.concat([f.assign(condition=k) for k,f in results.items()],ignore_index=True).to_csv(out/"strength_predictions.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,field,title in zip(axes,["accuracy_percent","empty_percent"],["Exact-match accuracy","Normal empty output rate"]):
        for i,r in summary.iterrows():
            if r.complete:
                ax.bar(i,r[field],color=["#4678a8","#7aa685","#d9ac55","#bf6666"][i])
                count=int(r.correct) if field=="accuracy_percent" else r.normal_empty_count
                ax.text(i,r[field]+1.5,f"{r[field]:.2f}%\n{count}/499",ha="center",fontsize=9)
            else:ax.text(i,35,"INCOMPLETE",rotation=90,ha="center")
        ax.set(xticks=range(4),xticklabels=["Original","3x3","5x5","9x9"],ylim=(0,113),title=title,ylabel="Percent")
    fig.suptitle("Fixed protocol A: height 128 / PSM 7");fig.tight_layout()
    fig.savefig(out/"figures/strength_accuracy_empty.png",dpi=170);plt.close(fig)
    by={k:v.set_index("sample_id") for k,v in results.items()};ids=selection.sample_id.tolist()
    for page,start in enumerate(range(0,len(ids),5),1):
        subset=ids[start:start+5];fig,axes=plt.subplots(len(subset),4,figsize=(16,3.3*len(subset)),squeeze=False)
        for axes_row,sid in zip(axes,subset):
            for ax,label in zip(axes_row,["Original","blur3","blur5","blur9"]):
                r=by[label].loc[sid];ax.imshow(base.rgb(r.image_path),interpolation="nearest");ax.axis("off")
                pred=r.normalized_prediction or "<EMPTY>" if r.status=="ok" else "<EXECUTION ERROR>"
                ax.set_title(f"{sid} GT={r.ground_truth} | {label}\nA OCR: {pred}",fontsize=10)
        fig.suptitle("Same fixed review samples / native PNGs / no enhancement")
        fig.tight_layout(rect=(0,0,1,.98));fig.savefig(out/f"figures/strength_cases_{page}.png",dpi=140);plt.close(fig)
    return summary


def chinese_analysis(protocol_summary,changes,strength_summary,review,out):
    out=Path(out)
    a=protocol_summary.set_index("protocol").loc["A"]
    s=strength_summary.set_index("condition");nine=s.loc["blur9"]
    filled=review[REVIEW_FIELDS].fillna("").ne("").any(axis=1) if len(review) else pd.Series(dtype=bool)
    lines=["SVHN 开发集诊断（全部 499 张 training crops）", "",
        "1. Original 低准确率：直接观察与限制",
        f"A：确认正确 {a.confirmed_correct}/499；正常空输出 {a.normal_empty_count}/499；执行错误 {a.execution_errors}。",
        "Original 未加入合成核，不能用 9×9 核解释其原有低分。",
        "图片/标签通过 ID 对应检查并保留前导零；这只能证明记录一致，不能证明所有语义标签和裁剪均正确。",
        "原始 GT bbox 与裁剪/缩放历史未完全核实；不会将源图坐标再次应用到 crop PNG。",
        f"人工 review 有内容的行数：{int(filled.sum())}/{len(review)}。",
        "未填写的 review 字段代表尚未检查，不是没有问题。" ]
    if len(review) and filled.any():
        for r in review.loc[filled].to_dict("records"):
            notes="；".join(f"{k}={r[k]}" for k in REVIEW_FIELDS if pd.notna(r[k]) and str(r[k]))
            lines.append(f"人工记录 {r['sample_id']}：{notes}")
    else:lines.append("尚无人工检查结论；不能声称已确认切字、相邻号码、多行或内部笔画丢失。")
    lines += ["", "2. 仍是猜测的因素",
              "小尺寸、复杂背景、倾斜、裁剪边缘、既有自然退化和内部处理可能有关，但仅凭分组成绩不能判定因果。",
              "高度/标签长度分组仅报告相关性；缺少原始源图和精确 bbox 时，无法完整验证裁剪历史。",
              "reuse_input_check 文件记录旧实际 OCR 输入与当前 A 准备的差异；环境变化也可造成差异，须结合 reuse_decision 判断，不能直接称旧代码有 bug。",
              "", "3. 缩放或 PSM 改变是否改善识别？"]
    for r in protocol_summary.itertuples():
        if r.protocol=="A":continue
        c=changes[changes.comparison==r.protocol].iloc[0]
        delta=f"{r.vs_A_percentage_points:+.2f} 个百分点" if r.complete and a.complete else "不完整，差值不可报告"
        lines.append(f"{r.protocol}（height={r.height}, PSM={r.psm}）：{delta}；修复 {c.repaired}、损坏 {c.damaged}；"
                     f"空→正确 {c.empty_to_correct}、空→非空错误 {c.empty_to_wrong}、正确→空 {c.correct_to_empty}。")
    lines += ["这些配对变化说明改善来自哪些样本转变，不代表已证明底层原因。空输出减少不等于正确率提高。",
              "四协议均是预先规定的开发集对照；不逐图选择，不自动替换正式 A 协议。",
              "", "4. 9×9 是否让多数样本进入严重失效状态？"]
    if nine.complete and a.complete:
        lines.append(f"9×9 在 A 下正确 {int(nine.correct)}/499，空输出 {nine.normal_empty_count}/499（{nine.empty_percent:.2f}%），"
                     f"相对 Original {nine.vs_Original_percentage_points:+.2f} 个百分点。")
        lines.append("超过半数样本为空输出，可称该 OCR 协议下严重失效；这不等于图像不可恢复。" if nine.empty_percent>50 else
                     "空输出未超过半数，不能仅据此声称多数样本严重失效。")
        lines.append("须同时考虑 Original 本已失败的样本；不是所有 9×9 失败都由新增模糊导致。")
    else:lines.append("仍有执行错误，不能给出完整定量结论。")
    lines += ["", "5. 后续恢复实验保留什么？",
              "保留 Original 作参照，保留 3×3、5×5、9×9 全部数据和成绩，避免只报最佳档位。",
              "3×3/5×5 可用于观察较弱退化区间，是否提供中间难度需结合本次表中准确率、空输出率和按高度分组结果。",
              "9×9 可保留为压力条件，但在大量空输出时不宜作为唯一恢复评估条件。",
              "离散 3×3 的方向表达粗糙；核尺寸/图高是相对强度描述，不能换算成真实手机运动距离或速度。",
              "本 notebook 到诊断和基线结束，不训练、不恢复、不根据对照结果变更正式 OCR。"]
    text="\n".join(lines)+"\n";(out/"analysis_zh.txt").write_text(text,encoding="utf-8");print(text)


def save_diagnostic_copy(out,local_path=""):
    base.save_notebook_copy(out,local_path)
    old=Path(out)/"svhn_controlled_baseline_colab.ipynb"
    if old.is_file():old.replace(Path(out)/"svhn_original_diagnostics_colab.ipynb")
