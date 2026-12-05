"""Frozen D baselines and known-kernel Wiener on synthetic motion blur only."""
from pathlib import Path
from datetime import datetime, timezone
import json
import re
import hashlib
import shutil
import time
import warnings
import importlib.metadata
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import svhn_controlled as base
from svhn_input_processing import resize_then_prepare
from svhn_diagnostics import metrics, score_row, paired_changes, ENV_KEYS

PROTOCOL_NAME="D_gray_h128_psm7_no_border"
D_PROTOCOL={**base.OCR,"color":"GRAY","border":0,"border_value":255}
A_PROTOCOL=dict(base.OCR)
K_CANDIDATES=[0.001,0.003,0.01,0.03,0.1]
RESTORATION={"name":"Known-kernel Wiener on synthetic motion blur","implementation":"wiener-correlation-v1",
    "formula":"conj(H)/(abs(H)**2+K)*Y","dtype":"float64 RGB [0,1]",
    "correlation_to_convolution":"flip saved filter2D kernel on both axes",
    "psf_to_otf":"top-left embed flipped PSF; roll by -(height//2), -(width//2); fft2",
    "padding":32,"padding_mode":"cv2.BORDER_REFLECT_101 on observed blurred RGB",
    "fft_shape":"exact padded image shape (height+64,width+64)",
    "crop":"[32:32+height,32:32+width] after inverse FFT",
    "quantization":"clip [0,1], np.rint(value*255), uint8 RGB PNG",
    "boundary_limit":"reflect-padding mitigates but does not equate periodic FFT inversion with original REFLECT_101 correlation",
    "extra_processing":[],"K_candidates":K_CANDIDATES}
QUALITY={"data_range":1.0,"color":"RGB float64 [0,1], no luminance conversion",
         "PSNR":"MSE over all RGB elements; per-image PSNR, then arithmetic mean",
         "SSIM":{"channel_axis":-1,"win_size":7,"gaussian_weights":False,"use_sample_covariance":False},
         "reference":"received pixel-aligned Original crop, not guaranteed pristine","campus_metrics":False}


def read_json(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def resolve_file(root,value):
    p=Path(str(value))
    return p if p.is_absolute() else base.safe_relative(root,value)


def source_inputs(original_root,strength_root,campus_run,out,campus_override=""):
    original_root,strength_root,campus_run,out=map(Path,(original_root,strength_root,campus_run,out))
    source=base.read_csv(original_root/"manifest.csv");wide=base.read_csv(strength_root/"manifest.csv")
    for label,df in [("Original",source),("strengths",wide)]:
        if len(df)!=499 or df.sample_id.nunique()!=499:raise ValueError(f"{label}: require 499 unique IDs")
        if not df.sample_id.str.fullmatch(r"[A-Za-z0-9_-]+").all():raise ValueError(f"{label}: invalid ID")
        if not df.ground_truth.str.fullmatch(r"[0-9]+").all():raise ValueError(f"{label}: non-digit/empty GT")
    mapping=source[["sample_id","ground_truth"]].merge(wide,on="sample_id",suffixes=("_source",""),validate="one_to_one")
    if len(mapping)!=499 or not mapping.ground_truth.eq(mapping.ground_truth_source).all():
        raise ValueError("Original/strength manifests disagree on IDs/GT; do not change cohorts")
    campus_config=read_json(campus_run/"config.json")
    declared=campus_override or campus_config.get("dataset_root","")
    if not declared:raise ValueError("Campus config lacks dataset_root; explicitly set CAMPUS_DATASET_OVERRIDE")
    campus_root=Path(declared)
    cm=base.read_csv(campus_run/"input_manifest.csv")
    cp=base.read_csv(campus_run/"predictions.csv")
    if len(cm)!=122 or cm.pair_id.nunique()!=61 or cm.duplicated(["pair_id","condition"]).any():
        raise ValueError("Campus requires 61 unique pairs / 122 rows")
    if not cm.pair_id.str.fullmatch(r"[A-Za-z0-9_-]+").all():raise ValueError("Invalid campus pair ID")
    if set(cm.condition)!={"reference","blur"} or not cm.groupby("pair_id").size().eq(2).all():
        raise ValueError("Campus each pair requires reference and blur")
    if not cm.ground_truth.str.fullmatch(r"[0-9]+").all() or not cm.groupby("pair_id").ground_truth.nunique().eq(1).all():
        raise ValueError("Invalid or inconsistent campus GT")
    joined=cm[["pair_id","condition","ground_truth"]].merge(cp,on=["pair_id","condition"],suffixes=("_m",""),validate="one_to_one")
    if len(joined)!=122 or not joined.ground_truth.eq(joined.ground_truth_m).all():raise ValueError("Campus old prediction mapping differs")
    rows=[];issues=[];metadata_notes=[]
    for r in wide.sort_values("sample_id").to_dict("records"):
        expected_shape=None
        for condition,k,field in [("original",0,"original_path"),("blur3",3,"blur3_path"),("blur5",5,"blur5_path"),("blur9",9,"blur9_path")]:
            try:
                path=resolve_file(strength_root,r[field]);a=base.rgb(path);h,w=a.shape[:2]
                if expected_shape is None:expected_shape=a.shape
                if a.shape!=expected_shape:raise ValueError("SVHN native sizes not aligned")
                if min(h,w)<7:raise ValueError("Fixed SSIM win_size=7 does not fit image; report rather than silently drop")
                historical_hash=r.get("original_sha256" if k==0 else f"blur{k}_sha256","")
                digest=base.sha256(path)
                if historical_hash and historical_hash!=digest:
                    metadata_notes.append({"dataset":"svhn","sample_id":r["sample_id"],"condition":condition,"note":"historical hash differs; current input recorded, cache cannot reuse changed input"})
                if (w,h)!=(int(r["width"]),int(r["height"])):
                    metadata_notes.append({"dataset":"svhn","sample_id":r["sample_id"],"condition":condition,"note":"historical dimensions differ; actual dimensions recorded"})
                rows.append({"dataset":"svhn","sample_id":r["sample_id"],"ground_truth":r["ground_truth"],
                    "condition":condition,"kernel_size":k,"kernel_over_height":k/h,"image_path":str(path),"input_sha256":digest,
                    "width":w,"height":h,"data_kind":"received_crop" if k==0 else "synthetic_motion_blur"})
            except Exception as e:issues.append({"dataset":"svhn","sample_id":r["sample_id"],"condition":condition,"error":str(e)})
    for r in cm.to_dict("records"):
        try:
            path=resolve_file(campus_root,r["image_path"]);a=base.rgb(path);h,w=a.shape[:2]
            digest=base.sha256(path)
            if r.get("sha256",digest)!=digest or (w,h)!=(int(r["width"]),int(r["height"])):
                metadata_notes.append({"dataset":"campus","sample_id":r["pair_id"],"condition":r["condition"],"note":"historical hash/dimensions differ; actual input recorded, reuse audited separately"})
            rows.append({"dataset":"campus","sample_id":r["pair_id"],"pair_id":r["pair_id"],"condition":r["condition"],
                "ground_truth":r["ground_truth"],"image_path":str(path),"input_sha256":digest,
                "width":w,"height":h,"kernel_size":0,"data_kind":"real_reference" if r["condition"]=="reference" else "real_motion_blur"})
        except Exception as e:issues.append({"dataset":"campus","sample_id":r["pair_id"],"condition":r["condition"],"error":str(e)})
    pd.DataFrame(issues,columns=["dataset","sample_id","condition","error"]).to_csv(out/"input_errors.csv",index=False)
    pd.DataFrame(metadata_notes,columns=["dataset","sample_id","condition","note"]).to_csv(out/"historical_metadata_notes.csv",index=False)
    if metadata_notes:print(f"Historical metadata notes: {len(metadata_notes)}; see historical_metadata_notes.csv")
    actual=pd.DataFrame(rows);actual.to_csv(out/"input_manifest.csv",index=False)
    actual[actual.duplicated(["dataset","condition","input_sha256"],keep=False)].to_csv(out/"duplicate_content.csv",index=False)
    if issues:raise RuntimeError(f"Input problems saved ({len(issues)}). No replacements or exclusions")
    base.write_json(out/"data_sources.json",{"original_dataset":str(original_root),"strength_dataset":str(strength_root),
        "campus_baseline":str(campus_run),"campus_dataset_from_config":str(campus_root),
        "svhn_manifest_fields":list(wide.columns),"campus_manifest_fields":list(cm.columns),
        "campus_quality_exclusions":[],"campus_version_recorded":campus_config.get("dataset_version"),
        "svhn_scope":"previously used training-set development cohort","campus_scope":"previously used pilot ROI photos"})
    return actual,source,cm,cp,campus_config


def frozen_split(cohort,out,group_csv=""):
    ids=sorted(cohort.sample_id.unique());groups={sid:sid for sid in ids}
    if group_csv:
        g=base.read_csv(group_csv)
        if len(g)!=len(ids) or g.sample_id.nunique()!=len(ids) or set(g.sample_id)!=set(ids) or g.source_group.eq("").any():
            raise ValueError("SOURCE_GROUPS_CSV must map every sample_id once to a nonempty source_group")
        groups=g.set_index("sample_id").source_group.to_dict()
    by_group={}
    for sid in ids:by_group.setdefault(groups[sid],[]).append(sid)
    order=np.random.default_rng(253).permutation(sorted(by_group))
    dev=set()
    for group in order:
        if len(dev)>=100:break
        dev.update(by_group[group])
    if not dev or len(dev)==len(ids):raise ValueError("Grouping leaves no nonempty holdout; report source grouping before proceeding")
    split=pd.DataFrame([{"sample_id":sid,"source_group":groups[sid],
                         "split":"K_selection" if sid in dev else "K_holdout"} for sid in ids])
    out=Path(out);path=out/"split.csv"
    if path.exists() and not base.read_csv(path).equals(split):raise RuntimeError("Existing split differs; never overwrite it")
    if not path.exists():split.to_csv(path,index=False)
    if not group_csv and (len(dev)!=100 or len(ids)-len(dev)!=399):raise ValueError("Expected fixed 100/399 split")
    base.write_json(out/"split_config.json",{"seed":253,"selection_target":100,"selection_actual":len(dev),
        "holdout_actual":len(ids)-len(dev),"group_source":str(group_csv) or "sample_id (distinct provided source image IDs)",
        "grouping_count_change":len(dev)!=100,"limitation":"Holdout only for this Wiener K selection; OCR protocol was selected on this whole cohort"})
    chosen=sorted(np.random.default_rng(253).choice(ids,min(6,len(ids)),replace=False).tolist())
    cases=pd.DataFrame({"sample_id":chosen,"selection":"predefined seed=253, before K comparison"})
    case_path=out/"fixed_case_ids.csv"
    if not case_path.exists():cases.to_csv(case_path,index=False)
    return split


def load_actual_kernels(paths,out):
    kernels={};records=[];folder=Path(out)/"actual_kernels";folder.mkdir(exist_ok=True)
    for k,path in paths.items():
        path=Path(path);a=np.load(path,allow_pickle=False)
        if a.shape!=(k,k) or not np.isfinite(a).all() or (a<0).any() or not np.isclose(a.sum(),1,atol=1e-12):
            raise ValueError(f"Invalid saved PSF: {path}")
        kernels[k]=a.astype(np.float64)
        shutil.copy2(path,folder/f"kernel_{k}.npy")
        records.append({"kernel_size":k,"source_path":str(path),"sha256":base.sha256(path),"matrix":a.tolist()})
    base.write_json(folder/"kernel_sources.json",records)
    return kernels


def correlation_otf(kernel,shape):
    """flip(correlation PSF) is the convolution impulse response, centered at the FFT origin."""
    kh,kw=kernel.shape
    if kh%2!=1 or kw%2!=1 or shape[0]<kh or shape[1]<kw:raise ValueError("Need odd PSF fitting FFT size")
    impulse=np.zeros(shape,dtype=np.float64)
    impulse[:kh,:kw]=kernel[::-1,::-1]
    impulse=np.roll(impulse,(-(kh//2),-(kw//2)),axis=(0,1))
    return np.fft.fft2(impulse)


def wiener_float(observed,kernel,K,pad=32):
    if K<=0 or not np.isfinite(K):raise ValueError("K must be positive and finite")
    y=np.asarray(observed,dtype=np.float64)
    if y.ndim!=3 or y.shape[2]!=3 or not np.isfinite(y).all():raise ValueError("Need finite RGB")
    h,w=y.shape[:2]
    extended=cv2.copyMakeBorder(y,pad,pad,pad,pad,cv2.BORDER_REFLECT_101)
    H=correlation_otf(kernel,extended.shape[:2])
    Y=np.fft.fft2(extended,axes=(0,1))
    result=np.fft.ifft2((H.conj()/(np.abs(H)**2+K))[...,None]*Y,axes=(0,1)).real
    result=result[pad:pad+h,pad:pad+w]
    if result.shape!=y.shape or not np.isfinite(result).all():raise RuntimeError("Invalid Wiener output")
    return result


def wiener_png_array(rgb,kernel,K):
    result=wiener_float(rgb.astype(np.float64)/255,kernel,K,RESTORATION["padding"])
    return np.rint(np.clip(result,0,1)*255).astype(np.uint8)


def implementation_checks(kernels,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(253);x=rng.random((39,45,3));delta=np.zeros((3,3));delta[1,1]=1
    K=.03;got=wiener_float(x,delta,K)
    delta_error=float(np.max(np.abs(got-x/(1+K))))
    if delta_error>1e-12:raise AssertionError("Delta PSF shift/amplitude check failed")
    asymmetric=np.array([[0,.13,0],[0,.61,.26],[0,0,0]],dtype=np.float64)
    forward_errors={}
    for name,kernel in [("asymmetric",asymmetric)]+[(str(k),v) for k,v in kernels.items()]:
        pad=RESTORATION["padding"];xp=cv2.copyMakeBorder(x,pad,pad,pad,pad,cv2.BORDER_REFLECT_101)
        yf=np.fft.ifft2(np.fft.fft2(xp,axes=(0,1))*correlation_otf(kernel,xp.shape[:2])[...,None],axes=(0,1)).real
        yc=cv2.filter2D(x,-1,kernel,anchor=(-1,-1),borderType=cv2.BORDER_REFLECT_101)
        error=float(np.max(np.abs(yf[pad:pad+x.shape[0],pad:pad+x.shape[1]]-yc)))
        if error>1e-12:raise AssertionError(f"Correlation direction/center mismatch: {name}")
        forward_errors[name]=error
    # Distinct edge pattern on the left: test severe wrap to the remote right edge without searching padding.
    chart=np.zeros((96,144,3),dtype=np.float64);chart[18:78,0:5]=.8;chart[34:62,40:55]=.6
    edge_checks={};fig,axes=plt.subplots(3,3,figsize=(10,7))
    for axes_row,(k,kernel) in zip(axes,kernels.items()):
        y=cv2.filter2D(chart,-1,kernel,anchor=(-1,-1),borderType=cv2.BORDER_REFLECT_101)
        restored=wiener_float(y,kernel,.03)
        leakage=float(np.max(np.abs(restored[:,-8:])))
        if leakage>.02:raise AssertionError(f"Severe opposite-edge wrap at k={k}: {leakage}")
        encoded=np.rint(np.clip(restored,0,1)*255).astype(np.uint8)
        if encoded.shape!=chart.shape or encoded.min()<0 or encoded.max()>255:raise AssertionError("Range/size check failed")
        edge_checks[str(k)]={"opposite_edge_max_abs":leakage,"fixed_tolerance":.02}
        for ax,im,title in zip(axes_row,[chart,y,encoded.astype(float)/255],["Synthetic check chart",f"filter2D {k}x{k}","Wiener K=.03 / pad32"]):
            ax.imshow(np.clip(im,0,1),vmin=0,vmax=1);ax.set_title(title,fontsize=9);ax.axis("off")
    fig.tight_layout();fig.savefig(out/"implementation_checks.png",dpi=160);plt.close(fig)
    report={"status":"passed","delta_max_error":delta_error,"delta_expected_amplitude":"1/(1+K)",
            "forward_fft_vs_filter2D_max_errors":forward_errors,"edge_checks":edge_checks,
            "uses_real_OCR":False,"OCR_improvement_is_not_a_test":True}
    base.write_json(out/"implementation_checks.json",report)
    return report


def pixel_quality(original,image):
    a=base.rgb(original).astype(np.float64)/255;b=base.rgb(image).astype(np.float64)/255
    if a.shape!=b.shape:raise ValueError("PSNR/SSIM require aligned, equal-sized RGB images")
    with np.errstate(divide="ignore"):
        psnr=float(peak_signal_noise_ratio(a,b,data_range=1.0))
    ssim=float(structural_similarity(a,b,data_range=1.0,channel_axis=-1,win_size=7,
                                    gaussian_weights=False,use_sample_covariance=False))
    return {"psnr_db":psnr,"ssim":ssim,"psnr_is_infinite":bool(np.isinf(psnr))}


def normalized_environment(env):
    aliases={"OpenCV":"cv2","NumPy":"numpy","Pillow":"pillow"}
    return {k:env.get(k,env.get(aliases.get(k,""),"")) for k in ENV_KEYS}


def reuse_decision(inputs,old,old_env,current_env,protocol_matches,old_root,out,name):
    reasons=[];audit=[]
    if not protocol_matches:reasons.append("protocol not identical")
    if normalized_environment(old_env)!=normalized_environment(current_env):reasons.append("OCR environment differs")
    previous=old.set_index("sample_id")
    protocol=D_PROTOCOL if name=="svhn_original_D" else A_PROTOCOL
    for r in inputs.itertuples():
        issues=[]
        try:
            p=previous.loc[r.sample_id]
            if p.ground_truth!=r.ground_truth:issues.append("GT mismatch")
            if p.status!="ok":issues.append("previous OCR error")
            if p.input_sha256!=r.input_sha256:issues.append("current input differs")
            if p.normalized_prediction!=re.sub(r"\s+","",p.raw_prediction):issues.append("normalization differs")
            with Image.open(resolve_file(old_root,p.ocr_input_path)) as im:
                im.load();a=np.array(im)
                if im.mode!=("L" if protocol["color"]=="GRAY" else "RGB"):issues.append("saved mode differs")
            expected=resize_then_prepare(base.rgb(r.image_path),protocol)
            if not np.array_equal(a,expected):issues.append("saved OCR pixels differ")
        except Exception as exc:issues.append(str(exc))
        audit.append({"sample_id":r.sample_id,"issues":"; ".join(issues)})
    audit=pd.DataFrame(audit);audit.to_csv(Path(out)/f"reuse_audit_{name}.csv",index=False)
    if audit.issues.ne("").any():reasons.append("per-image checks differ")
    result={"reuse":not reasons,"reasons":reasons}
    base.write_json(Path(out)/f"reuse_decision_{name}.json",result)
    print(name,result)
    return result["reuse"]


class ExperimentRunner:
    def __init__(self,out,env):
        self.out=Path(out);self.env=env
        self.errors=base.read_csv(self.out/"execution_errors.csv").to_dict("records") if (self.out/"execution_errors.csv").is_file() else []
        for folder in ["cache/ocr","cache/restoration","tables","figures"]:(self.out/folder).mkdir(parents=True,exist_ok=True)
        self.save_errors()

    def save_errors(self):
        pd.DataFrame(self.errors,columns=["dataset","sample_id","condition","stage","attempt","error"]).to_csv(self.out/"execution_errors.csv",index=False)

    def error(self,r,stage,attempt,e):
        self.errors.append({"dataset":r["dataset"],"sample_id":r["sample_id"],"condition":r["condition"],
                            "stage":stage,"attempt":attempt,"error":f"{type(e).__name__}: {e}"})
        self.save_errors()

    def predict(self,inputs,tag,protocol=D_PROTOCOL,reuse=None,old_root=None):
        folder=self.out/tag;folder.mkdir(parents=True,exist_ok=True);(folder/"ocr_inputs").mkdir(exist_ok=True)
        old=reuse.set_index("sample_id") if reuse is not None else None
        results=[]
        for i,r in enumerate(inputs.sort_values("sample_id").to_dict("records"),1):
            prep=folder/"ocr_inputs"/f"{r['sample_id']}.png"
            row={**r,"protocol":PROTOCOL_NAME if protocol==D_PROTOCOL else "A_RGB_h128_psm7_border12",
                 "ocr_input_path":str(prep),"raw_prediction":None,"status":"error","error":"",
                 "preprocessing_seconds":0.,"ocr_seconds":0.,"new_ocr_seconds":0.,"new_preprocessing_seconds":0.,
                 "result_origin":"current_execution","attempts":0}
            if r.get("restoration_status","ok")!="ok":
                row["error"]=r.get("restoration_error","Restoration failed; no fallback to blur/original")
                results.append(score_row(row));continue
            for attempt in [1,2]:
                stage="input";row["attempts"]=attempt
                try:
                    digest=base.sha256(r["image_path"])
                    if digest!=r["input_sha256"]:raise RuntimeError("Input changed after validation; start a new run")
                    key=base.fingerprint({"dataset":r["dataset"],"sample_id":r["sample_id"],"GT":r["ground_truth"],
                        "input":digest,"protocol":protocol,"env":self.env,"implementation":"D-wiener-OCR-v1",
                        "restoration_binding":r.get("restoration_binding","")})
                    cached=self.out/"cache/ocr"/f"{key}.json"
                    if cached.is_file():
                        data=read_json(cached);saved=Path(data["saved_input"])
                        if saved.is_file() and base.sha256(saved)==data["prepared_sha256"]:
                            if saved.resolve()!=prep.resolve():shutil.copy2(saved,prep)
                            row.update(data["ocr"]);row["result_origin"]="current_run_cache";break
                    if old is not None:
                        p=old.loc[r["sample_id"]]
                        shutil.copy2(resolve_file(old_root,p.ocr_input_path),prep)
                        row.update(status="ok",error="",raw_prediction=p.raw_prediction,result_origin="previous_run",
                                   preprocessing_seconds=float(p.preprocessing_seconds),ocr_seconds=float(p.ocr_seconds),attempts=0)
                        break
                    stage="preprocessing";start=time.perf_counter()
                    try:Image.fromarray(resize_then_prepare(base.rgb(r["image_path"]),protocol)).save(prep)
                    finally:row["preprocessing_seconds"]+=time.perf_counter()-start
                    stage="OCR";start=time.perf_counter()
                    try:raw,stderr=base.call_tesseract(prep,self.env,protocol)
                    finally:row["ocr_seconds"]+=time.perf_counter()-start
                    row.update(status="ok",error="",raw_prediction=raw,stderr=stderr)
                    fields=["status","error","raw_prediction","stderr","preprocessing_seconds","ocr_seconds","attempts"]
                    base.write_json(cached,{"saved_input":str(prep),"prepared_sha256":base.sha256(prep),"ocr":{k:row[k] for k in fields}})
                    break
                except Exception as exc:
                    row["status"]="error"
                    row["error"]=f"{type(exc).__name__}: {exc}";self.error(r,stage,attempt,exc)
            if row["result_origin"]=="current_execution":
                row["new_ocr_seconds"]=row["ocr_seconds"];row["new_preprocessing_seconds"]=row["preprocessing_seconds"]
            results.append(score_row(row))
            if i%25==0:pd.DataFrame(results).to_csv(folder/"predictions.csv",index=False);print(f"{tag}: {i}/{len(inputs)}")
        result=pd.DataFrame(results)
        if len(result)!=len(inputs) or result.sample_id.nunique()!=len(inputs):raise RuntimeError("Lost/duplicate prediction rows")
        result.to_csv(folder/"predictions.csv",index=False)
        return result

    def restore(self,inputs,originals,kernel,K,tag):
        folder=self.out/tag;folder.mkdir(parents=True,exist_ok=True)
        records=[];orig=originals.set_index("sample_id")
        for r in inputs.sort_values("sample_id").to_dict("records"):
            target=folder/f"{r['sample_id']}.png";reference=orig.loc[r["sample_id"]]
            row={**r,"image_path":str(target),"blur_image_path":r["image_path"],"condition":"wiener",
                "K":float(K),"restoration_status":"error","restoration_error":"","restoration_seconds":0.,
                "new_restoration_seconds":0.,"restoration_cache_hit":False,"psnr_db":None,"ssim":None}
            key=base.fingerprint({"blur_sha":r["input_sha256"],"reference_sha":reference.input_sha256,
                "kernel":kernel.tolist(),"K":float(K),"restoration":RESTORATION,"quality":QUALITY,
                "versions":{k:self.env.get(k) for k in ["OpenCV","NumPy","Pillow","scikit-image"]}})
            row["restoration_binding"]=key;cache=self.out/"cache/restoration"/f"{key}.json"
            for attempt in [1,2]:
                try:
                    if base.sha256(r["image_path"])!=r["input_sha256"] or base.sha256(reference.image_path)!=reference.input_sha256:
                        raise RuntimeError("Source changed after validation")
                    if cache.is_file():
                        saved=read_json(cache);p=Path(saved["image_path"])
                        if p.is_file() and base.sha256(p)==saved["input_sha256"]:
                            if p.resolve()!=target.resolve():shutil.copy2(p,target)
                            row.update({k:saved[k] for k in ["input_sha256","restoration_seconds","psnr_db","ssim","psnr_is_infinite"]})
                            row.update(restoration_status="ok",restoration_error="",restoration_cache_hit=True);break
                    started=time.perf_counter()
                    array=wiener_png_array(base.rgb(r["image_path"]),kernel,K)
                    row["restoration_seconds"]=time.perf_counter()-started
                    row["new_restoration_seconds"]=row["restoration_seconds"]
                    Image.fromarray(array).save(target)
                    if base.rgb(target).shape!=base.rgb(reference.image_path).shape:raise RuntimeError("Restored native size differs")
                    row.update(restoration_status="ok",restoration_error="",input_sha256=base.sha256(target),
                               **pixel_quality(reference.image_path,target))
                    # JSON's infinite PSNR is represented explicitly, restored on cache read below.
                    cache_record={k:row[k] for k in ["image_path","input_sha256","restoration_seconds","psnr_db","ssim","psnr_is_infinite"]}
                    if np.isinf(cache_record["psnr_db"]):cache_record["psnr_db"]="Infinity"
                    base.write_json(cache,cache_record);break
                except Exception as exc:
                    row.update(restoration_status="error",restoration_error=str(exc));self.error(r,"restoration",attempt,exc)
            if row.get("psnr_db")=="Infinity":row["psnr_db"]=float("inf")
            records.append(row)
        result=pd.DataFrame(records);result.to_csv(folder/"restoration_manifest.csv",index=False)
        return result


def assert_split_access(inputs,split,expected):
    allowed=set(split[split.split==expected].sample_id)
    if set(inputs.sample_id)!=allowed:raise ValueError(f"Wrong cohort for {expected}; refuse leakage or exclusions")


def choose_K(runner,svhn,split,kernels,binding):
    out=runner.out;frozen=out/"frozen_K.json"
    if frozen.exists():
        saved=read_json(frozen)
        if saved["binding"]!=binding:raise RuntimeError("Frozen K binding changed; use a new run")
        return float(saved["K"])
    dev=set(split[split.split=="K_selection"].sample_id)
    original=svhn[(svhn.condition=="original") & svhn.sample_id.isin(dev)]
    aggregate=[];by_kernel=[]
    for K in K_CANDIDATES:
        parts=[];label=str(K).replace(".","p")
        for k in [3,5,9]:
            inputs=svhn[(svhn.condition==f"blur{k}") & svhn.sample_id.isin(dev)]
            assert_split_access(inputs,split,"K_selection")
            restored=runner.restore(inputs,original,kernels[k],K,f"K_selection/K_{label}/kernel_{k}/restored")
            predictions=runner.predict(restored,f"K_selection/K_{label}/kernel_{k}")
            parts.append(predictions);by_kernel.append({"K":K,"kernel_size":k,**metrics(predictions)})
        all_rows=pd.concat(parts,ignore_index=True);m=metrics(all_rows)
        aggregate.append({"K":K,**m,"sum_edit_distance":int(all_rows.edit_distance.sum()) if m["complete"] else None,
                          "selection_scope":"only K_selection across all three kernels"})
        pd.DataFrame(aggregate).to_csv(out/"tables/K_candidates.csv",index=False)
        pd.DataFrame(by_kernel).to_csv(out/"tables/K_candidates_by_kernel.csv",index=False)
    candidates=pd.DataFrame(aggregate)
    if not candidates.complete.all():
        base.write_json(out/"selection_status.json",{"status":"incomplete","reason":"Some candidate execution errors; no K chosen"})
        raise RuntimeError("K candidates incomplete; inspect execution_errors.csv. No selection on a reduced denominator")
    ranked=candidates.sort_values(["correct","corpus_cer","K"],ascending=[False,True,False])
    winner=ranked.iloc[0]
    base.write_json(frozen,{"K":float(winner.K),"binding":binding,"frozen_utc":datetime.now(timezone.utc).isoformat(),
        "selection_N_images":len(dev),"pooled_predictions":int(winner.N),"pooled_correct":int(winner.correct),
        "pooled_CER":float(winner.corpus_cer),"tie_break":"max exact count, min corpus CER, larger K",
        "holdout_not_used":True,"candidates":K_CANDIDATES})
    return float(winner.K)


def evaluate_frozen(runner,svhn,split,kernels,binding):
    saved=read_json(runner.out/"frozen_K.json")
    if saved["binding"]!=binding:raise RuntimeError("Frozen selection context differs")
    K=float(saved["K"]);results={}
    for group in ["K_selection","K_holdout"]:
        ids=set(split[split.split==group].sample_id)
        originals=svhn[(svhn.condition=="original") & svhn.sample_id.isin(ids)]
        for k in [3,5,9]:
            inputs=svhn[(svhn.condition==f"blur{k}") & svhn.sample_id.isin(ids)]
            assert_split_access(inputs,split,group)
            restored=runner.restore(inputs,originals,kernels[k],K,f"frozen/kernel_{k}/restored")
            pred=runner.predict(restored,f"frozen/{group}/kernel_{k}")
            results[(group,k)]=pred
    combined={k:pd.concat([results[(g,k)] for g in ["K_selection","K_holdout"]],ignore_index=True) for k in [3,5,9]}
    for k,df in combined.items():
        df.to_csv(runner.out/f"frozen/kernel_{k}/predictions.csv",index=False)
        df.to_csv(runner.out/f"frozen/kernel_{k}/restored/restoration_manifest.csv",index=False)
    return combined


def baseline_tables(results,out):
    summary=[];changes=[];details=[]
    for name,df in results.items():
        summary.append({"condition":name,**metrics(df),"ocr_seconds_total":float(df.ocr_seconds.sum()),
                        "new_ocr_seconds_total":float(df.new_ocr_seconds.sum()),
                        "preprocessing_seconds_total":float(df.preprocessing_seconds.sum())})
    for condition in ["reference","blur"]:
        a=results[f"campus_{condition}_A"];d=results[f"campus_{condition}_D"]
        detail,change=paired_changes(a,d,f"campus_{condition}_A_to_D")
        am,dm=metrics(a),metrics(d)
        change["D_minus_A_percentage_points"]=dm["accuracy_percent"]-am["accuracy_percent"] if am["complete"] and dm["complete"] else None
        changes.append(change);details.append(detail)
    pd.DataFrame(summary).to_csv(Path(out)/"tables/baseline_summary.csv",index=False)
    pd.DataFrame(changes).to_csv(Path(out)/"tables/campus_A_D_changes.csv",index=False)
    pd.concat(details,ignore_index=True).to_csv(Path(out)/"tables/campus_A_D_paired.csv",index=False)
    for name in ["blur3","blur5","blur9"]:
        detail,change=paired_changes(results["svhn_original_D"],results[f"svhn_{name}_D"],f"original_to_{name}")
        detail.to_csv(Path(out)/f"tables/svhn_original_vs_{name}_D.csv",index=False)
        pd.DataFrame([change]).to_csv(Path(out)/f"tables/svhn_original_vs_{name}_D_changes.csv",index=False)
    detail,change=paired_changes(results["campus_reference_D"],results["campus_blur_D"],"campus_reference_to_real_blur_D")
    detail.to_csv(Path(out)/"tables/campus_D_reference_vs_blur.csv",index=False)
    pd.DataFrame([change]).to_csv(Path(out)/"tables/campus_D_reference_vs_blur_changes.csv",index=False)
    return pd.DataFrame(summary),pd.DataFrame(changes)


def restoration_tables(baselines,restored,svhn,split,out):
    out=Path(out);rows=[];quality_rows=[];paired=[];baseline_quality=[]
    originals=svhn[svhn.condition=="original"].set_index("sample_id")
    for k in [3,5,9]:
        for r in svhn[svhn.condition==f"blur{k}"].itertuples():
            baseline_quality.append({"sample_id":r.sample_id,"kernel_size":k,**pixel_quality(originals.loc[r.sample_id,"image_path"],r.image_path)})
    quality=pd.DataFrame(baseline_quality);quality.to_csv(out/"blur_pixel_metrics.csv",index=False)
    for group in ["K_selection","K_holdout","all_development"]:
        ids=set(split.sample_id if group=="all_development" else split[split.split==group].sample_id)
        for k in [3,5,9]:
            a=baselines["svhn_original_D"];a=a[a.sample_id.isin(ids)]
            b=baselines[f"svhn_blur{k}_D"];b=b[b.sample_id.isin(ids)]
            w=restored[k];w=w[w.sample_id.isin(ids)]
            for frame in [a,b,w]:
                if set(frame.sample_id)!=ids or len(frame)!=len(ids):raise ValueError("Summary cohorts do not match")
            am,bm,wm=metrics(a),metrics(b),metrics(w)
            detail,change=paired_changes(b,w,f"{group}_kernel{k}");detail["split"]=group;detail["kernel_size"]=k;paired.append(detail)
            rows.append({"split":group,"kernel_size":k,"N":len(ids),
                "original_correct":am["correct"],"original_accuracy_percent":am["accuracy_percent"],"original_CER":am["corpus_cer"],
                "blur_correct":bm["correct"],"blur_accuracy_percent":bm["accuracy_percent"],"blur_CER":bm["corpus_cer"],
                "wiener_correct":wm["correct"],"wiener_accuracy_percent":wm["accuracy_percent"],"wiener_CER":wm["corpus_cer"],
                "wiener_minus_blur_percentage_points":wm["accuracy_percent"]-bm["accuracy_percent"] if wm["complete"] and bm["complete"] else None,
                "repaired":change["repaired"],"damaged":change["damaged"],"unresolved_pairs":change["unresolved_pairs"],
                "original_empty":am["normal_empty_count"],"blur_empty":bm["normal_empty_count"],"wiener_empty":wm["normal_empty_count"],
                "original_empty_percent":am["empty_percent"],"blur_empty_percent":bm["empty_percent"],"wiener_empty_percent":wm["empty_percent"],
                "original_execution_errors":am["execution_errors"],"blur_execution_errors":bm["execution_errors"],"wiener_execution_errors":wm["execution_errors"],
                "restoration_seconds":float(w.restoration_seconds.sum()),"new_restoration_seconds":float(w.new_restoration_seconds.sum()),
                "wiener_ocr_seconds":float(w.ocr_seconds.sum()),"new_wiener_ocr_seconds":float(w.new_ocr_seconds.sum())})
            q=quality[(quality.kernel_size==k)&quality.sample_id.isin(ids)]
            ok=w.restoration_status.eq("ok")
            quality_rows.append({"split":group,"kernel_size":k,"N":len(ids),"restoration_completed":int(ok.sum()),
                "blur_mean_PSNR_dB":float(q.psnr_db.mean()),"blur_mean_SSIM":float(q.ssim.mean()),
                "wiener_mean_PSNR_dB":float(w.psnr_db.mean()) if ok.all() else None,
                "wiener_mean_SSIM":float(w.ssim.mean()) if ok.all() else None,
                "blur_infinite_PSNR":int(np.isinf(q.psnr_db).sum()),
                "wiener_infinite_PSNR":int(np.isinf(pd.to_numeric(w.psnr_db,errors="coerce")).sum())})
    summary=pd.DataFrame(rows);qs=pd.DataFrame(quality_rows);pairs=pd.concat(paired,ignore_index=True)
    summary.to_csv(out/"tables/wiener_summary.csv",index=False);qs.to_csv(out/"tables/pixel_quality_summary.csv",index=False)
    pairs.to_csv(out/"paired_results.csv",index=False)
    for group in summary.split.unique():
        g=summary[summary.split==group];fig,ax=plt.subplots(figsize=(8,5));x=np.arange(3)
        for shift,column,label in [(-.25,"original_accuracy_percent","Original D"),(0,"blur_accuracy_percent","Blur D"),(.25,"wiener_accuracy_percent","Wiener D")]:
            ax.bar(x+shift,g[column].astype(float),width=.25,label=label)
        ax.set(xticks=x,xticklabels=["3x3","5x5","9x9"],ylabel="Exact-match (%)",title=f"{group} | N={int(g.iloc[0].N)} per condition")
        ax.legend();fig.tight_layout();fig.savefig(out/f"figures/accuracy_{group}.png",dpi=170);plt.close(fig)
    return summary,qs,pairs


def case_figures(baselines,restored,pairs,out,K):
    out=Path(out);folder=out/"figures/cases";folder.mkdir(exist_ok=True)
    random_ids=base.read_csv(out/"fixed_case_ids.csv").sample_id.tolist();chosen=[]
    for k in [3,5,9]:
        selections=[("predefined_random",sid) for sid in random_ids]
        group=pairs[(pairs.split=="K_holdout")&(pairs.kernel_size==k)]
        for field in ["repaired","damaged"]:
            selections += [(f"outcome_selected_{field}",sid) for sid in group[group[field]].sort_values("sample_id").head(2).sample_id]
        lookup=[baselines["svhn_original_D"].set_index("sample_id"),baselines[f"svhn_blur{k}_D"].set_index("sample_id"),restored[k].set_index("sample_id")]
        for reason,sid in selections:
            fig,axes=plt.subplots(1,3,figsize=(11,4))
            for ax,table,label in zip(axes,lookup,["Original D","Blur D","Wiener D"]):
                r=table.loc[sid]
                if Path(r.image_path).is_file():ax.imshow(base.rgb(r.image_path),interpolation="nearest")
                text=r.normalized_prediction or "<EMPTY>" if r.status=="ok" else "<EXECUTION ERROR>"
                ax.set_title(f"{label}\nOCR: {text}");ax.axis("off")
            fig.suptitle(f"{reason} | ID={sid} | GT={lookup[0].loc[sid,'ground_truth']} | kernel={k} | K={K}")
            fig.tight_layout();path=folder/f"{reason}_k{k}_{sid}.png";fig.savefig(path,dpi=150);plt.close(fig)
            chosen.append({"sample_id":sid,"kernel_size":k,"selection_reason":reason,"path":str(path)})
    pd.DataFrame(chosen).to_csv(out/"case_selections.csv",index=False)


def final_report(baseline_summary,campus_changes,summary,quality,out):
    out=Path(out);frozen=read_json(out/"frozen_K.json")
    lines=["D 基线与 Known-kernel Wiener on synthetic motion blur", "",
        f"冻结OCR协议：{PROTOCOL_NAME}。所有Wiener输入均为原始尺寸PNG，未使用ocr_inputs。",
        "1. D基线（全部样本）："]
    for r in baseline_summary.itertuples():
        value=f"{int(r.correct)}/{r.N}，{r.accuracy_percent:.2f}%，CER {r.corpus_cer:.6f}" if r.complete else "不完整，最终accuracy/CER不可报告"
        lines.append(f"{r.condition}：{value}；正常空输出{r.normal_empty_count}/{r.N}；执行错误{r.execution_errors}。")
    for r in campus_changes.itertuples():lines.append(f"{r.comparison}：修复{r.repaired}，损坏{r.damaged}，未解决配对{r.unresolved_pairs}。")
    lines += ["校园是实拍pilot ROI，未做核估计、恢复或未配准的PSNR/SSIM。", "",
        f"2. 通用K={frozen['K']}，仅使用{frozen['selection_N_images']}张参数选择图、三档合并{frozen['pooled_predictions']}条预测选择。",
        f"选择集正确{frozen['pooled_correct']}条，Corpus CER={frozen['pooled_CER']:.6f}；规则是整串正确数最高、CER最低、再选较大K。",
        "所有五个候选保存在K_candidates.csv；冻结记录在任何留出集Wiener评估前写入。", "",
        "3. 各档OCR变化（优先看本轮K留出集）："]
    for r in summary[summary.split=="K_holdout"].itertuples():
        delta=f"{r.wiener_minus_blur_percentage_points:+.2f}个百分点" if pd.notna(r.wiener_minus_blur_percentage_points) else "不完整"
        lines.append(f"{r.kernel_size}x{r.kernel_size}：Blur {r.blur_correct}/{r.N}，Wiener {r.wiener_correct}/{r.N}；{delta}；修复{r.repaired}，损坏{r.damaged}。")
    lines += ["100张选择集、399张K留出集和全部499张分别报告；若显式源图分组改变数量，采用split_config.json实际人数。", "",
              "4. 像素质量与OCR是否同向："]
    for r in quality[quality.split=="K_holdout"].itertuples():
        o=summary[(summary.split==r.split)&(summary.kernel_size==r.kernel_size)].iloc[0]
        if pd.isna(r.wiener_mean_SSIM) or pd.isna(o.wiener_minus_blur_percentage_points):
            lines.append(f"{r.kernel_size}x{r.kernel_size}：有未完成结果，不作一致性判断。");continue
        psnr=r.wiener_mean_PSNR_dB-r.blur_mean_PSNR_dB;ssim=r.wiener_mean_SSIM-r.blur_mean_SSIM
        same=(np.sign(ssim)==np.sign(o.wiener_minus_blur_percentage_points))
        lines.append(f"{r.kernel_size}x{r.kernel_size}：平均PSNR变化{psnr:+.3f} dB，SSIM变化{ssim:+.5f}；SSIM与OCR变化方向{'一致' if same else '不一致'}。")
    lines += ["PSNR/SSIM是RGB、data_range=1、逐图指标的算术平均；不等同于OCR指标，也不代表人眼视觉评价。", "",
        "5. 限制：499张均来自此前用于OCR诊断/选择的training开发队列，399张仅对本轮K选择留出，不是完全独立或官方test。",
        "Original是收到的参考crop，不保证无自然退化。算法使用真实合成核，是已知核条件实验，不代表盲去模糊，也不是保证可达的性能上限。",
        "固定每侧32像素REFLECT_101 padding只缓解周期FFT边界差异；裁切和量化也影响误差，两种边界模型不完全等价。",
        "保持全部样本、所有候选、改善与损害案例；未按单图选择K或回退原图。到此停止，不继续OCR搜索、深度训练或校园去模糊。"]
    text="\n".join(lines)+"\n";(out/"analysis_zh.txt").write_text(text,encoding="utf-8")
    (out/"summary.md").write_text(text,encoding="utf-8");summary.to_csv(out/"summary.csv",index=False)
    print(text)
