"""Official GOPRO_L1 FP32 inference. No training, tuning, or notebook export."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
import importlib, importlib.metadata, sys, subprocess, json, time, gc, shutil, zipfile, uuid, re
import numpy as np
import pandas as pd
from PIL import Image
import torch
from skimage.transform import pyramid_gaussian
import matplotlib.pyplot as plt
import d_wiener as shared

base=shared.base
REPO_URL="https://github.com/SeungjunNah/DeepDeblur-PyTorch"
COMMIT="e92dc7c3337127887da617ffe819b49cb022fd81"
WEIGHTS_URL="https://drive.google.com/file/d/1AfZhyUXEA8_UdZco9EdtpWjTBAb8BbWv/view"
CHECKPOINT_SHA="8d02a04244f0f54ba645834b6726eafa4348e88df870a31a8ccb037e63ea0e49"
MODEL_ARGS={"rgb_range":255,"n_scales":3,"n_resblocks":19,"n_feats":64,"kernel_size":5}
INFERENCE={"implementation":"official-GOPRO-L1-inference-v1","checkpoint_variant":"GOPRO_L1 single precision",
    "color":"RGB","input_range":[0,255],"dtype":"float32","batch_size":1,
    "mean_shift":"official MSResNet internally subtracts/adds127.5; no external mean/std or division by255",
    "pyramid":{"max_layer":2,"downscale":2,"sigma":None,"order":1,"mode":"reflect","cval":0,
               "preserve_range":False,"channel_axis":-1,"input_dtype":"float32"},
    "output_scale":0,"pad":"numpy edge; right/bottom to multiple4, minimum4x4","crop":"top-left original H,W",
    "tile":{"trigger":"only after full-image CUDA out-of-memory","size":512,"overlap":64,
            "blend":"separable positive linear feather weights, normalize weighted sum",
            "pyramid":"independent Gaussian pyramid for each native-scale tile","further_tile_search":False},
    "quantization":"np.rint(np.clip(output,0,255)).astype(uint8), RGB PNG",
    "warmup":"one deterministic RGB64x64 image, 3 forwards; CUDA synchronized; excluded from per-image times",
    "TF32":False,"AMP":False,"training":False,"finetuning":False,"checkpoint_selection":False}


def read_json(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def prepare_model_files(repo,cache,checkpoint_path,out):
    repo,cache,out=map(Path,(repo,cache,out));cache.mkdir(parents=True,exist_ok=True)
    if not (repo/".git").is_dir():
        subprocess.run(["git","clone",REPO_URL,str(repo)],check=True,timeout=180)
        subprocess.run(["git","-C",str(repo),"checkout","--detach",COMMIT],check=True,timeout=60)
    actual=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if actual!=COMMIT:raise RuntimeError(f"Repo commit differs: {actual}; use a fresh REPO_DIR, do not alter the model")
    files=["README.md","src/model/MSResNet.py","src/model/ResNet.py","src/model/common.py",
           "src/model/__init__.py","src/data/common.py","src/data/dataset.py","src/data/demo.py","src/train.py","src/option.py"]
    dirty=subprocess.check_output(["git","-C",str(repo),"diff","HEAD","--",*files],text=True)
    if dirty:raise RuntimeError("Official source was modified; cannot claim unchanged official network")
    checkpoint=Path(checkpoint_path) if checkpoint_path else cache/"model-1000.pt"
    if not checkpoint.is_file():
        if checkpoint_path:raise FileNotFoundError(f"CHECKPOINT_PATH missing: {checkpoint}")
        archive=cache/"GOPRO_L1.zip"
        try:
            if not zipfile.is_zipfile(archive):
                import gdown
                part=cache/"GOPRO_L1.download.zip"
                gdown.download(id="1AfZhyUXEA8_UdZco9EdtpWjTBAb8BbWv",output=str(part),quiet=False)
                if not zipfile.is_zipfile(part):raise RuntimeError("Official download is not a ZIP")
                part.replace(archive)
            with zipfile.ZipFile(archive) as z:
                for member,dest in [("GOPRO_L1/models/model-1000.pt",checkpoint),("GOPRO_L1/args.txt",cache/"official_args.txt")]:
                    with z.open(member) as src,open(dest,"wb") as dst:shutil.copyfileobj(src,dst)
        except Exception as e:
            base.write_json(out/"model_blocker.json",{"error":str(e),"official_url":WEIGHTS_URL,"manual_field":"CHECKPOINT_PATH"})
            raise RuntimeError("Official GOPRO_L1 unavailable. Place model-1000.pt on Drive and set CHECKPOINT_PATH; no random model fallback") from e
    digest=base.sha256(checkpoint)
    if digest!=CHECKPOINT_SHA:raise ValueError("Checkpoint SHA differs from the official single-precision GOPRO_L1 model-1000.pt acquired for this experiment")
    dest=out/"official_source";dest.mkdir(exist_ok=True)
    hashes={}
    for f in files:
        p=dest/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/f,p);hashes[f]=base.sha256(repo/f)
    record={"repository":REPO_URL,"commit":actual,"checkpoint_source":WEIGHTS_URL,"checkpoint_path":str(checkpoint),
        "checkpoint_filename":checkpoint.name,"checkpoint_sha256":digest,"model_args":MODEL_ARGS,"source_hashes":hashes,
        "compatibility_adaptations":["Import official MSResNet/ResNet/common directly under a private package; bypass training wrapper",
            "pyramid_gaussian multichannel=True renamed to channel_axis=-1; all numeric defaults preserved",
            "torch.load weights_only=True, map_location=cpu; unwrap G or state_dict and uniform module. prefix; strict=True"],
        "architecture_changes":[],"weight_changes":[],"model_source_patches":[]}
    base.write_json(out/"model_provenance.json",record)
    return checkpoint,record


def build_official_model(repo,checkpoint,device="cuda"):
    name="ece253_official_deepdeblur"
    package=ModuleType(name);package.__path__=[str(Path(repo)/"src/model")];sys.modules[name]=package
    for key in [name+".MSResNet",name+".ResNet",name+".common"]:sys.modules.pop(key,None)
    cls=importlib.import_module(name+".MSResNet").MSResNet
    model=cls(SimpleNamespace(**MODEL_ARGS))
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    wrapper=[]
    if isinstance(state,dict) and "G" in state:state=state["G"];wrapper.append("G")
    elif isinstance(state,dict) and "state_dict" in state:state=state["state_dict"];wrapper.append("state_dict")
    if not isinstance(state,dict) or not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError("Unsupported checkpoint structure; cannot skip nonmatching weights")
    if all(k.startswith("module.") for k in state):state={k[7:]:v for k,v in state.items()};wrapper.append("module.")
    model.load_state_dict(state,strict=True)
    model=model.to(device=device,dtype=torch.float32).eval()
    for p in model.parameters():p.requires_grad_(False)
    return model,{"strict":True,"wrappers_removed":wrapper,"state_entries":len(state),
                  "parameter_count":sum(p.numel() for p in model.parameters()),"device":str(device)}


def pad_native(a):
    if a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8:raise ValueError("Model input must be native RGB uint8")
    h,w=a.shape[:2];ph=max(4,((h+3)//4)*4)-h;pw=max(4,((w+3)//4)*4)-w
    return np.pad(a,((0,ph),(0,pw),(0,0)),mode="edge"),ph,pw


def input_pyramid(a,device):
    arrays=list(pyramid_gaussian(a.astype(np.float32),**{k:v for k,v in INFERENCE["pyramid"].items() if k!="input_dtype"}))
    if len(arrays)!=3:raise ValueError("Need three Gaussian pyramid scales; minimum padded dimensions4x4")
    return [torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).unsqueeze(0).to(device,dtype=torch.float32) for x in arrays]


def sync(device):
    if str(device).startswith("cuda"):torch.cuda.synchronize(device)


def forward_rgb(model,a,device):
    pyramid=input_pyramid(a,device);sync(device);t=time.perf_counter()
    with torch.inference_mode():outputs=model(pyramid)
    sync(device);elapsed=time.perf_counter()-t
    if not isinstance(outputs,(list,tuple)) or len(outputs)!=3:raise ValueError("Official model must return three scales")
    y=outputs[0].detach().float().cpu().numpy()[0].transpose(1,2,0).copy()
    if y.shape!=a.shape or not np.isfinite(y).all():raise ValueError("Invalid finest-scale output dimensions/nonfinite values")
    return y,elapsed


def tile_positions(n,size,overlap):
    if n<=size:return [0]
    positions=list(range(0,n-size+1,size-overlap))
    if positions[-1]!=n-size:positions.append(n-size)
    return positions


def feather(n,overlap):
    x=np.arange(n,dtype=np.float32)
    return np.minimum(1,np.minimum((x+1)/overlap,(n-x)/overlap))


def tiled_forward(model,a,device):
    size=INFERENCE["tile"]["size"];overlap=INFERENCE["tile"]["overlap"];h,w=a.shape[:2]
    total=np.zeros(a.shape,np.float64);weight=np.zeros((h,w),np.float64);elapsed=0.;tiles=[]
    for y in tile_positions(h,size,overlap):
        for x in tile_positions(w,size,overlap):
            piece=a[y:min(y+size,h),x:min(x+size,w)]
            output,seconds=forward_rgb(model,piece,device);elapsed+=seconds
            th,tw=piece.shape[:2];blend=feather(th,overlap)[:,None]*feather(tw,overlap)[None,:]
            total[y:y+th,x:x+tw]+=output*blend[...,None];weight[y:y+th,x:x+tw]+=blend
            tiles.append([y,x,th,tw])
    if np.any(weight<=0):raise RuntimeError("Uncovered tile pixels")
    return (total/weight[...,None]).astype(np.float32),elapsed,tiles


def infer_native(model,a,device,allow_tiles=True):
    padded,ph,pw=pad_native(a);h,w=a.shape[:2]
    info={"pad_bottom":ph,"pad_right":pw,"mode":"full","tile_count":1,"full_image_oom":False,"failed_full_seconds":0.}
    start=time.perf_counter()
    try:result,seconds=forward_rgb(model,padded,device)
    except torch.cuda.OutOfMemoryError:
        if not allow_tiles:raise
        info.update(full_image_oom=True,failed_full_seconds=time.perf_counter()-start,mode="tiled_after_oom")
    if info["full_image_oom"]:
        gc.collect();torch.cuda.empty_cache()
        result,seconds,tiles=tiled_forward(model,padded,device);info.update(tile_count=len(tiles),tiles=tiles)
    result=result[:h,:w]
    if result.shape!=a.shape or not np.isfinite(result).all():raise RuntimeError("Native crop size/nonfinite error")
    info.update(model_inference_seconds=seconds,raw_min=float(result.min()),raw_max=float(result.max()),
                clipped_fraction=float(np.mean((result<0)|(result>255))))
    return np.rint(np.clip(result,0,255)).astype(np.uint8),info


def model_environment(device):
    return {"torch":str(torch.__version__),"CUDA_runtime":torch.version.cuda,"cuDNN":torch.backends.cudnn.version(),
        "device":str(device),"GPU":torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "CPU",
        "NumPy":np.__version__,"scikit-image":importlib.metadata.version("scikit-image"),
        "Pillow":importlib.metadata.version("Pillow"),"TF32":False,"AMP":False,
        "cudnn_benchmark":False,"cudnn_deterministic":True}


def mechanics_and_warmup(model,device,out):
    class IdentityPyramid(torch.nn.Module):
        def forward(self,p):return p
    for h,w in [(1,1),(2,3),(7,9),(12,8),(128,19)]:
        a=np.random.default_rng(253).integers(0,256,(h,w,3),dtype=np.uint8)
        y,_=infer_native(IdentityPyramid(),a,device,False)
        if not np.array_equal(y,a):raise AssertionError("RGB/range/padding/cropping shifted or changed pixels")
    # Verify overlap fusion preserves an identity operator without tuning any image.
    a=np.random.default_rng(253).integers(0,256,(520,524,3),dtype=np.uint8)
    y,_,_=tiled_forward(IdentityPyramid(),a,device)
    if not np.array_equal(np.rint(y).astype(np.uint8),a):raise AssertionError("Tile placement/blending mismatch")
    warm=np.random.default_rng(253).integers(0,256,(64,64,3),dtype=np.uint8)
    for h,w in [(1,1),(2,3),(7,9)]:
        tiny=np.full((h,w,3),127,np.uint8)
        restored,_=infer_native(model,tiny,device,False)
        assert restored.shape==tiny.shape
    sync(device);t=time.perf_counter()
    for _ in range(3):infer_native(model,warm,device,False)
    sync(device)
    result={"status":"passed","identity_checks":"RGB values, pad/crop placement, tiny sizes and tiled fusion",
        "warmup_seconds":time.perf_counter()-t,"warmup_forwards":3,"warmup_shape":[64,64,3],
        "OCR_improvement_required":False,"real_model_forward":True}
    base.write_json(Path(out)/"implementation_checks.json",result);return result


def load_experiment_inputs(previous,strength,original,out):
    previous,strength,original,out=map(Path,(previous,strength,original,out))
    cfg=read_json(previous/"config.json");frozen=read_json(previous/"frozen_K.json")
    if cfg["ocr"]!=shared.D_PROTOCOL or cfg["protocol_name"]!=shared.PROTOCOL_NAME:
        raise ValueError("Previous run is not the frozen D protocol")
    if float(frozen["K"])!=.01:raise ValueError("Expected previously frozen Wiener K=.01; no retuning")
    if read_json(previous/"pixel_quality_config.json")!=shared.QUALITY:
        raise ValueError("Pixel metric definitions differ; require one explicit common definition before comparison")
    split=base.read_csv(previous/"split.csv")
    if len(split)!=499 or split.sample_id.nunique()!=499 or split.split.value_counts().to_dict()!={"K_holdout":399,"K_selection":100}:
        raise ValueError("Require unchanged499 IDs and100/399 split")
    if "source_group" in split and not split.groupby("source_group").split.nunique().eq(1).all():raise ValueError("Source groups cross split")
    historical=base.read_csv(previous/"input_manifest.csv")
    old=base.read_csv(previous/"baseline_predictions.csv")
    restored=base.read_csv(previous/"restored_predictions.csv")
    manifest=base.read_csv(strength/"manifest.csv");original_manifest=base.read_csv(original/"manifest.csv")
    for frame in [manifest,original_manifest]:
        if len(frame)!=499 or frame.sample_id.nunique()!=499 or set(frame.sample_id)!=set(split.sample_id):raise ValueError("SVHN IDs/count differ")
        if not frame.ground_truth.str.fullmatch(r"[0-9]+").all():raise ValueError("Non-digit/empty label")
    if not manifest.set_index("sample_id").ground_truth.sort_index().equals(original_manifest.set_index("sample_id").ground_truth.sort_index()):
        raise ValueError("SVHN source label mismatch")
    jobs={};old_jobs={}
    for condition in ["original","blur3","blur5","blur9"]:
        name="svhn_"+condition
        rows=historical[(historical.dataset=="svhn")&(historical.condition==condition)].copy()
        expected=manifest.set_index("sample_id");field="original_path" if condition=="original" else condition+"_path"
        if len(rows)!=499 or rows.sample_id.nunique()!=499 or set(rows.sample_id)!=set(split.sample_id):raise ValueError(f"Bad cohort:{name}")
        for r in rows.itertuples():
            e=expected.loc[r.sample_id]
            if r.ground_truth!=e.ground_truth:raise ValueError("GT mismatch between old D and frozen manifest")
            if shared.resolve_file(previous,r.image_path)!=shared.resolve_file(strength,e[field]):raise ValueError("Native source paths differ; explicitly resolve migration, do not substitute inputs")
        jobs[name]=rows;old_jobs[name]=old[old.evaluation==name+"_D"].copy()
    campus=historical[historical.dataset=="campus"]
    if len(campus)!=122 or campus.sample_id.nunique()!=61 or campus.duplicated(["sample_id","condition"]).any():raise ValueError("Campus needs61 unique pairs/122 rows")
    if set(campus.condition)!={"reference","blur"} or not campus.groupby("sample_id").ground_truth.nunique().eq(1).all():raise ValueError("Campus pair/GT mismatch")
    for condition in ["reference","blur"]:
        name="campus_"+condition;jobs[name]=campus[campus.condition==condition].copy()
        old_jobs[name]=old[old.evaluation==name+"_D"].copy()
    restored["kernel_size"]=restored.kernel_size.astype(int)
    for k in [3,5,9]:
        name=f"svhn_wiener{k}";rows=restored[restored.kernel_size==k].copy()
        if len(rows)!=499 or rows.sample_id.nunique()!=499 or set(rows.sample_id)!=set(split.sample_id):raise ValueError("Wiener comparison needs499 per kernel")
        if not rows.K.astype(float).eq(.01).all() or not rows.restoration_status.eq("ok").all():raise ValueError("Wiener images missing/invalid; do not silently rerun/replace")
        jobs[name]=rows;old_jobs[name]=rows.copy()
    actual=[];errors=[]
    for name,rows in jobs.items():
        records=[]
        for r in rows.to_dict("records"):
            try:
                if not re.fullmatch(r"[A-Za-z0-9_-]+",r["sample_id"]) or not re.fullmatch(r"[0-9]+",r["ground_truth"]):raise ValueError("Invalid ID/GT")
                p=shared.resolve_file(previous,r["image_path"]);a=base.rgb(p);digest=base.sha256(p)
                if digest!=r["input_sha256"]:raise ValueError("Frozen input content changed; old Wiener is no longer a matching comparator")
                if a.shape[:2]!=(int(r["height"]),int(r["width"])):raise ValueError("Recorded native image size differs")
                record={"dataset":r["dataset"],"sample_id":r["sample_id"],"ground_truth":r["ground_truth"],
                    "condition":r["condition"],"kernel_size":int(r["kernel_size"]),"image_path":str(p),
                    "input_sha256":digest,"width":a.shape[1],"height":a.shape[0],"evaluation":name}
                records.append(record);actual.append(record)
            except Exception as exc:errors.append({"evaluation":name,"sample_id":r["sample_id"],"error":str(exc)})
        jobs[name]=pd.DataFrame(records)
        if records and name.startswith("svhn_") and name!="svhn_original":
            labels=jobs[name].set_index("sample_id").ground_truth
            if not labels.sort_index().equals(manifest.set_index("sample_id").ground_truth.sort_index()):errors.append({"evaluation":name,"sample_id":"","error":"Label alignment failed"})
    pd.DataFrame(errors,columns=["evaluation","sample_id","error"]).to_csv(out/"input_errors.csv",index=False)
    all_inputs=pd.DataFrame(actual);all_inputs.to_csv(out/"comparison_input_manifest.csv",index=False)
    if errors:raise RuntimeError(f"{len(errors)} input errors; see input_errors.csv. No exclusions")
    for k in [3,5,9]:
        for name in [f"svhn_blur{k}",f"svhn_wiener{k}"]:
            sizes=jobs[name].set_index("sample_id")[["width","height"]].sort_index()
            if not sizes.equals(jobs["svhn_original"].set_index("sample_id")[["width","height"]].sort_index()):raise ValueError("SVHN images not pixel-size aligned")
    shutil.copy2(previous/"split.csv",out/"split.csv")
    shutil.copy2(previous/"fixed_case_ids.csv",out/"fixed_case_ids.csv")
    for f in ["config.json","frozen_K.json","data_sources.json","restoration_config.json"]:shutil.copy2(previous/f,out/("previous_"+f))
    all_inputs[all_inputs.duplicated(["evaluation","input_sha256"],keep=False)].to_csv(out/"duplicate_content.csv",index=False)
    return jobs,old_jobs,split,cfg


def fixed_smoke(jobs,split,out):
    chosen=sorted(split[split.split=="K_selection"].sample_id)[:5]
    campus=jobs["campus_blur"].assign(area=lambda x:x.width*x.height)
    largest=campus.sort_values(["area","sample_id"],ascending=[False,True]).iloc[0].sample_id
    campus_ids=sorted(set([largest]+sorted(set(campus.sample_id)-{largest})[:4]))
    rows=[]
    for k in [3,5,9]:
        rows.extend(jobs[f"svhn_blur{k}"][jobs[f"svhn_blur{k}"].sample_id.isin(chosen)].to_dict("records"))
    rows.extend(jobs["campus_blur"][jobs["campus_blur"].sample_id.isin(campus_ids)].to_dict("records"))
    result=pd.DataFrame(rows);result.to_csv(Path(out)/"fixed_smoke_inputs.csv",index=False)
    base.write_json(Path(out)/"smoke_selection.json",{"SVHN_ids":chosen,"campus_ids":campus_ids,"largest_campus_id":largest,
        "rule":"lexical first5 K_selection IDs; campus largest area + lexical first4 others; no OCR outcomes"})
    return result


class DeepRunner:
    def __init__(self,model,device,out,signature):
        self.model=model;self.device=device;self.out=Path(out);self.signature=signature
        for folder in ["restored","cache/model","tables","figures"]:(self.out/folder).mkdir(parents=True,exist_ok=True)
        p=self.out/"model_errors.csv";self.errors=base.read_csv(p).to_dict("records") if p.is_file() else []
        self.flush_errors()
    def flush_errors(self):
        pd.DataFrame(self.errors,columns=["evaluation","sample_id","attempt","error"]).to_csv(self.out/"model_errors.csv",index=False)
    def restore(self,inputs,label):
        rows=[]
        for index,r in enumerate(inputs.sort_values(["evaluation","sample_id"]).to_dict("records"),1):
            key=base.fingerprint({"input":r["input_sha256"],"model_signature":self.signature})
            target=self.out/"restored"/r["evaluation"]/(r["sample_id"]+".png");target.parent.mkdir(exist_ok=True)
            cache=self.out/"cache/model"/(key+".json")
            row={**r,"source_image_path":r["image_path"],"source_sha256":r["input_sha256"],"image_path":str(target),
                 "restoration_binding":key,"restoration_status":"error","restoration_error":"",
                 "restoration_seconds":0.,"model_inference_seconds":0.,"new_restoration_seconds":0.,
                 "new_model_inference_seconds":0.,"model_cache_hit":False,"model_device":str(self.device)}
            for attempt in [1,2]:
                start=time.perf_counter()
                try:
                    if base.sha256(r["image_path"])!=r["input_sha256"]:raise RuntimeError("Input changed after validation")
                    if cache.is_file():
                        saved=read_json(cache);p=Path(saved["image_path"])
                        if saved["restoration_status"]=="ok" and p.is_file() and base.sha256(p)==saved["input_sha256"]:
                            if p.resolve()!=target.resolve():shutil.copy2(p,target)
                            for field in ["input_sha256","restoration_seconds","model_inference_seconds","mode","tile_count","full_image_oom",
                                          "failed_full_seconds","pad_right","pad_bottom","raw_min","raw_max","clipped_fraction","peak_GPU_bytes"]:
                                row[field]=saved[field]
                            if "tiles" in saved:row["tiles"]=saved["tiles"]
                            row.update(restoration_status="ok",restoration_error="",model_cache_hit=True);break
                    if str(self.device).startswith("cuda"):torch.cuda.reset_peak_memory_stats(self.device)
                    a=base.rgb(r["image_path"]);output,info=infer_native(self.model,a,self.device)
                    Image.fromarray(output).save(target)
                    if base.rgb(target).shape!=a.shape:raise RuntimeError("Saved restored size mismatch")
                    row.update(info,input_sha256=base.sha256(target),restoration_status="ok",restoration_error="",
                        restoration_seconds=time.perf_counter()-start,peak_GPU_bytes=torch.cuda.max_memory_allocated(self.device) if str(self.device).startswith("cuda") else 0)
                    row["new_restoration_seconds"]=row["restoration_seconds"];row["new_model_inference_seconds"]=row["model_inference_seconds"]
                    base.write_json(cache,row);break
                except Exception as exc:
                    row.update(restoration_status="error",restoration_error=f"{type(exc).__name__}: {exc}",restoration_seconds=time.perf_counter()-start)
                    self.errors.append({"evaluation":r["evaluation"],"sample_id":r["sample_id"],"attempt":attempt,"error":row["restoration_error"]});self.flush_errors()
                    if str(self.device).startswith("cuda"):gc.collect();torch.cuda.empty_cache()
            rows.append(row)
            if index%25==0:
                pd.DataFrame(rows).to_csv(self.out/f"{label}_restoration_manifest.csv",index=False)
                print(f"{label}: {index}/{len(inputs)} restored",flush=True)
        result=pd.DataFrame(rows);result.to_csv(self.out/f"{label}_restoration_manifest.csv",index=False)
        if len(result)!=len(inputs):raise RuntimeError("Missing restoration rows")
        return result


def comparison_predictions(jobs,old_jobs,old_config,env,ocr,out):
    same_env=shared.normalized_environment(old_config["environment"])==shared.normalized_environment(env)
    results={};decisions=[]
    for name,rows in jobs.items():
        old=old_jobs[name];reusable=same_env and len(old)==len(rows) and old.sample_id.nunique()==len(rows)
        if reusable:
            old_index=old.set_index("sample_id")
            for r in rows.itertuples():
                if r.sample_id not in old_index.index:reusable=False;break
                p=old_index.loc[r.sample_id]
                if p.ground_truth!=r.ground_truth or p.input_sha256!=r.input_sha256 or p.status!="ok" or p.protocol!=shared.PROTOCOL_NAME:
                    reusable=False;break
                if not shared.resolve_file(Path(old_config["run_dir"]),p.ocr_input_path).is_file():
                    reusable=False;break
        decisions.append({"evaluation":name,"reuse":reusable,"same_OCR_environment":same_env,
                          "action":"reuse" if reusable else "rerun D OCR on existing native PNG in current environment"})
        results[name]=ocr.predict(rows,f"comparators/{name}",shared.D_PROTOCOL,old if reusable else None,Path(old_config["run_dir"]))
    pd.DataFrame(decisions).to_csv(Path(out)/"comparator_reuse.csv",index=False)
    pd.concat([f.assign(evaluation=n) for n,f in results.items()],ignore_index=True).to_csv(Path(out)/"comparator_predictions.csv",index=False)
    return results


def cnn_predictions(restored,ocr,out,label):
    results={}
    for name,rows in restored.groupby("evaluation",sort=True):
        results[name]=ocr.predict(rows,f"{label}_ocr/{name}",shared.D_PROTOCOL)
    combined=pd.concat(results.values(),ignore_index=True);combined.to_csv(Path(out)/f"{label}_predictions.csv",index=False)
    return results


def evaluate_ocr(comparators,cnn,split,out):
    out=Path(out);summaries=[];wide=[];pair_rows=[];changes=[]
    cohorts={s:set(split[split.split==s].sample_id) for s in ["K_selection","K_holdout"]}
    cohorts["all_499"]=set(split.sample_id)
    for cohort,ids in cohorts.items():
        for k in [3,5,9]:
            frames={"Original":comparators["svhn_original"],"Blur":comparators[f"svhn_blur{k}"],
                    "Wiener":comparators[f"svhn_wiener{k}"],"DeepDeblur":cnn[f"svhn_blur{k}"]}
            frames={m:f[f.sample_id.isin(ids)] for m,f in frames.items()}
            row={"split":cohort,"kernel_size":k,"N":len(ids)};ms={}
            for method,frame in frames.items():
                if len(frame)!=len(ids):raise ValueError("Missing evaluation rows; denominator cannot change")
                metric=shared.metrics(frame);ms[method]=metric
                summaries.append({"dataset":"svhn","split":cohort,"kernel_size":k,"method":method,**metric})
                row[method+"_correct/N"]=f"{metric['correct']}/{len(ids)}" if metric["complete"] else "INCOMPLETE"
                for field in ["accuracy_percent","corpus_cer","normal_empty_count"]:row[method+"_"+field]=metric[field]
            for reference in ["Blur","Wiener"]:
                detail,change=shared.paired_changes(frames[reference],frames["DeepDeblur"],f"CNN_vs_{reference}")
                pair_rows.append(detail.assign(dataset="svhn",split=cohort,kernel_size=k))
                changes.append({"dataset":"svhn","split":cohort,"kernel_size":k,**change})
                row[f"CNN_minus_{reference}_pp"]=(ms["DeepDeblur"]["accuracy_percent"]-ms[reference]["accuracy_percent"]
                    if ms["DeepDeblur"]["complete"] and ms[reference]["complete"] else None)
                row[f"vs_{reference}_repaired"]=change["repaired"];row[f"vs_{reference}_damaged"]=change["damaged"]
            wide.append(row)
    frames={"Reference":comparators["campus_reference"],"Blur":comparators["campus_blur"],"DeepDeblur":cnn["campus_blur"]}
    for method,frame in frames.items():
        if len(frame)!=61:raise ValueError("Campus denominator must remain61")
        summaries.append({"dataset":"campus","split":"all_61","kernel_size":0,"method":method,**shared.metrics(frame)})
    detail,change=shared.paired_changes(frames["Blur"],frames["DeepDeblur"],"CNN_vs_Blur")
    pair_rows.append(detail.assign(dataset="campus",split="all_61",kernel_size=0))
    changes.append({"dataset":"campus","split":"all_61","kernel_size":0,**change})
    summary=pd.DataFrame(summaries);wide=pd.DataFrame(wide);pairs=pd.concat(pair_rows,ignore_index=True);change=pd.DataFrame(changes)
    summary.to_csv(out/"summary.csv",index=False);wide.to_csv(out/"tables/svhn_comparison.csv",index=False)
    pairs.to_csv(out/"paired_results.csv",index=False);change.to_csv(out/"tables/paired_changes.csv",index=False)
    wide[wide.split=="K_holdout"].to_csv(out/"tables/main_399.csv",index=False)
    summary[summary.dataset=="campus"].to_csv(out/"tables/campus.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for method in ["Original","Blur","Wiener","DeepDeblur"]:
        f=summary[(summary.dataset=="svhn")&(summary.split=="K_holdout")&(summary.method==method)]
        axes[0].plot(f.kernel_size,f.accuracy_percent,"o-",label=method)
        axes[1].plot(f.kernel_size,f.empty_percent,"o-",label=method)
    for ax,ylabel in zip(axes,["Exact match (%)","Normal empty output (%)"]):
        ax.set(xlabel="Discrete kernel size",ylabel=ylabel,xticks=[3,5,9],title="399 K-selection holdout; frozen D")
        ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/"figures/accuracy_and_empty.png",dpi=160);plt.close(fig)
    return summary,wide,pairs,change


def evaluate_pixels(jobs,restored,split,out):
    out=Path(out);orig=jobs["svhn_original"].set_index("sample_id");records=[];errors=[]
    # Recalculate all methods with exactly the previous metric definition in this environment.
    for k in [3,5,9]:
        methods={"Blur":jobs[f"svhn_blur{k}"],"Wiener":jobs[f"svhn_wiener{k}"],
                 "DeepDeblur":restored[restored.evaluation==f"svhn_blur{k}"]}
        for method,frame in methods.items():
            for r in frame.to_dict("records"):
                row={"sample_id":r["sample_id"],"kernel_size":k,"method":method,"status":"error","error":""}
                try:
                    if r.get("restoration_status","ok")!="ok":raise RuntimeError(r.get("restoration_error","Model error"))
                    row.update(shared.pixel_quality(orig.loc[r["sample_id"],"image_path"],r["image_path"]),status="ok")
                except Exception as e:
                    row.update(error=str(e),psnr_db=None,ssim=None);errors.append(row.copy())
                records.append(row)
            print(f"Pixel metrics: {method} {k}x{k}, {len(frame)} images",flush=True)
    result=pd.DataFrame(records).merge(split[["sample_id","split"]],on="sample_id",validate="many_to_one")
    result.to_csv(out/"image_metrics.csv",index=False)
    pd.DataFrame(errors,columns=["sample_id","kernel_size","method","status","error","psnr_db","ssim"]).to_csv(out/"pixel_errors.csv",index=False)
    aggregate=[]
    for cohort in ["K_selection","K_holdout","all_499"]:
        f=result if cohort=="all_499" else result[result.split==cohort]
        for (k,m),g in f.groupby(["kernel_size","method"]):
            complete=g.status.eq("ok").all()
            aggregate.append({"split":cohort,"kernel_size":k,"method":m,"N":len(g),"complete":complete,
                "mean_psnr_db":g.psnr_db.mean() if complete else None,"mean_ssim":g.ssim.mean() if complete else None})
    table=pd.DataFrame(aggregate);table.to_csv(out/"tables/image_metrics_summary.csv",index=False)
    base.write_json(out/"pixel_quality_config.json",{**shared.QUALITY,"all_comparators_recomputed":True,
        "scikit-image":importlib.metadata.version("scikit-image"),"aggregation":"arithmetic mean of per-image metrics; no campus metrics"})
    return result,table


def timing_report(restored,cnn,old_jobs,out):
    preds=pd.concat(cnn.values(),ignore_index=True)
    columns=["evaluation","sample_id","model_device","model_inference_seconds","restoration_seconds",
             "new_model_inference_seconds","new_restoration_seconds","mode","tile_count","full_image_oom",
             "failed_full_seconds","model_cache_hit","peak_GPU_bytes","restoration_status","restoration_error"]
    timing=restored.reindex(columns=columns).merge(preds[["evaluation","sample_id","ocr_seconds","preprocessing_seconds",
              "new_ocr_seconds","status"]],on=["evaluation","sample_id"],validate="one_to_one")
    timing.to_csv(Path(out)/"timings.csv",index=False)
    numeric=["model_inference_seconds","restoration_seconds","ocr_seconds","preprocessing_seconds"]
    summary=timing.groupby("evaluation")[numeric].agg(["count","sum","mean"])
    summary.to_csv(Path(out)/"tables/timing_summary.csv")
    pd.concat([f.assign(evaluation=n) for n,f in old_jobs.items() if "wiener" in n],ignore_index=True)[
        ["evaluation","sample_id","restoration_seconds","ocr_seconds"]].to_csv(Path(out)/"previous_Wiener_CPU_timings.csv",index=False)
    base.write_json(Path(out)/"timing_notes.json",{"CNN_device":str(restored.model_device.iloc[0]),"Wiener_device":"CPU",
        "model_time":"CUDA synchronized around forward; pyramid/transfer excluded",
        "restoration_time":"read, pyramid/transfer, forward, pad/crop, quantize, save and verify; excludes OCR and image metrics",
        "warmup":INFERENCE["warmup"],"cached_times":"original measured time retained; new_* zero for reused outputs",
        "comparison_limit":"Different CPU/GPU devices and timing scopes; not an algorithm speed ranking"})
    return timing


def prediction_label(row):
    if row["status"]!="ok":return "<EXECUTION ERROR>"
    return row["normalized_prediction"] or "<EMPTY>"


def smoke_figures(restored,predictions,out):
    out=Path(out)/"figures/smoke";out.mkdir(exist_ok=True)
    pred=pd.concat(predictions.values(),ignore_index=True).set_index(["evaluation","sample_id"])
    for r in restored.to_dict("records"):
        fig,ax=plt.subplots(1,2,figsize=(8,3))
        for axis,path,title in zip(ax,[r["source_image_path"],r["image_path"]],["Native blur","DeepDeblur"]):
            if Path(path).is_file():axis.imshow(base.rgb(path),interpolation="nearest")
            axis.set_title(title);axis.axis("off")
        p=pred.loc[(r["evaluation"],r["sample_id"])]
        fig.suptitle(f"{r['evaluation']} / {r['sample_id']}  GT={r['ground_truth']}  OCR={prediction_label(p)}")
        fig.tight_layout();fig.savefig(out/f"{r['evaluation']}_{r['sample_id']}.png",dpi=140);plt.close(fig)


def case_figures(comparators,cnn,pairs,out):
    out=Path(out);folder=out/"figures/case_examples";folder.mkdir(exist_ok=True);chosen=[]
    fixed=base.read_csv(out/"fixed_case_ids.csv").sample_id.tolist()
    for k in [3,5,9]:
        for sid in fixed:chosen.append(("svhn",k,sid,"fixed_random_from_previous_run"))
        for comparison in ["CNN_vs_Blur","CNN_vs_Wiener"]:
            f=pairs[(pairs.dataset=="svhn")&(pairs.split=="K_holdout")&(pairs.kernel_size==k)&(pairs.comparison==comparison)]
            for outcome in ["repaired","damaged"]:
                for sid in f[f[outcome]].sort_values("sample_id").head(2).sample_id:
                    chosen.append(("svhn",k,sid,f"outcome_selected_{comparison}_{outcome}"))
    campus_ids=sorted(comparators["campus_reference"].sample_id)
    for sid in np.random.default_rng(253).choice(campus_ids,size=min(5,len(campus_ids)),replace=False):
        chosen.append(("campus",0,sid,"fixed_random_seed253"))
    f=pairs[pairs.dataset=="campus"]
    for outcome in ["repaired","damaged"]:
        for sid in f[f[outcome]].sort_values("sample_id").head(2).sample_id:chosen.append(("campus",0,sid,"outcome_selected_"+outcome))
    reviews=[]
    for dataset,k,sid,selection in chosen:
        if dataset=="svhn":
            frames={"Original":comparators["svhn_original"],"Blur":comparators[f"svhn_blur{k}"],
                    "Wiener K=0.01":comparators[f"svhn_wiener{k}"],"DeepDeblur":cnn[f"svhn_blur{k}"]}
        else:frames={"Reference (separate photo)":comparators["campus_reference"],"Real blur":comparators["campus_blur"],"DeepDeblur":cnn["campus_blur"]}
        fig,axes=plt.subplots(1,len(frames),figsize=(4*len(frames),3.6));gt=""
        for ax,(method,frame) in zip(axes,frames.items()):
            r=frame.set_index("sample_id").loc[sid];gt=r.ground_truth
            if r.get("restoration_status","ok")=="ok" and Path(r.image_path).is_file():ax.imshow(base.rgb(r.image_path),interpolation="nearest")
            ax.set_title(method+"\nOCR: "+prediction_label(r));ax.axis("off")
        fig.suptitle(f"{dataset} id={sid} GT={gt} | kernel={k if k else 'unknown real motion'} | {selection}")
        fig.tight_layout();path=folder/f"{dataset}_k{k}_{sid}_{selection}.png";fig.savefig(path,dpi=150);plt.close(fig)
        reviews.append({"dataset":dataset,"kernel_size":k,"sample_id":sid,"selection":selection,"figure_path":str(path),
            "stroke_change":"","digit_confusion":"","oversmoothing":"","color_or_shift_issue":"","notes":""})
    pd.DataFrame(reviews).to_csv(out/"visual_review.csv",index=False)


def write_conclusion(summary,wide,changes,pixel_summary,restored,out):
    out=Path(out);main=wide[wide.split=="K_holdout"];campus=summary[summary.dataset=="campus"].set_index("method")
    def fmt(x):return "未完成" if pd.isna(x) else f"{x:.2f}"
    lines=["# 预训练 DeepDeblur 固定 D 实验", "",
        "本轮未训练、未微调、未选择 checkpoint，也未搜索 OCR 参数。GOPRO_L1 单精度官方权重严格加载。",
        "", "## 399 张 Wiener K 选择留出集（主比较）", "",
        "|核|Original|Blur|Wiener K=.01|DeepDeblur|CNN−Blur pp|CNN−Wiener pp|", "|---|---|---|---|---|---|---|"]
    for r in main.to_dict("records"):
        cells=[str(r["kernel_size"]),*[r[m+"_correct/N"]+" ("+fmt(r[m+"_accuracy_percent"])+"%)" for m in ["Original","Blur","Wiener","DeepDeblur"]],
               fmt(r["CNN_minus_Blur_pp"]),fmt(r["CNN_minus_Wiener_pp"])]
        lines.append("|"+"|".join(cells)+"|")
    lines.extend(["", "各方法 CER、正常空输出、100/399/499 分开统计见 summary.csv；修复/损坏见 tables/paired_changes.csv。",
        "", "## 校园实拍", ""])
    for method,r in campus.iterrows():lines.append(f"- {method}: {r['correct']}/61，{fmt(r.accuracy_percent)}%；CER={r.corpus_cer}；正常空输出={r.normal_empty_count}。")
    c=changes[changes.dataset=="campus"].iloc[0]
    lines.append(f"- CNN 相对 Blur 修复 {c.repaired} 张、损坏 {c.damaged} 张，净变化 {int(c.repaired)-int(c.damaged):+d} 张；未解决配对 {c.unresolved_pairs}。")
    lines.extend(["", "## 解释与限制", "",
        "- CNN 是否超过 Wiener 应逐档按上表判断。Wiener 使用真实合成核；CNN 只接收模糊图，先验不同。",
        "- SVHN 是 training-set crops；499 张均参与过 OCR 协议诊断，399 张仅对此前 Wiener 的 K 选择留出，不能称为独立/官方测试集。校园也并非从未查看的数据。",
        "- Original 是收到的参考 crop，不保证无自然退化。校园 Reference 是另一次实拍；照度、视角、分辨率也可能不同，因此不计算校园 PSNR/SSIM。",
        "- 图像指标按上一轮 RGB [0,1]、data_range=1、SSIM win7 定义统一重算全部对照。PSNR/SSIM 变化不等价于 OCR 变化。",
        "- 固定随机案例和按结果选择的修复/损坏案例分别标记。visual_review.csv 的视觉结论留空，未经查看不能仅凭 OCR 变化断言笔画改变、数字混淆或过度平滑。",
        "- 合成与实拍是否存在差异，应对照各档及校园净变化；此实验不能将差异单独归因于模糊或证明跨域泛化。",
        "- 下一步最值得检查的一项适配：数字 crop 与 GoPro 训练域的尺度/退化分布适配，先建立新的独立验证集合再决定是否微调。本轮不执行。",
        "", f"模型未解决错误：{int(restored.restoration_status.ne('ok').sum())}；各 OCR 执行错误保留在 summary.csv / execution_errors.csv，不能当作正常空输出。",
        f"采用分块的输出：{int(restored.get('mode',pd.Series(dtype=str)).eq('tiled_after_oom').sum())}；规则见 inference_config.json。",
        "运行时间分别记录模型 forward、完整恢复和 OCR。Wiener 为 CPU，CNN 为 GPU，不据此直接排名算法速度。",
        "", "本地 notebook 由 VS Code 保存；远程运行不自动导出 notebook。历史文件保持原样。"])
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    complete=bool(summary.complete.all() and restored.restoration_status.eq("ok").all() and pixel_summary.complete.all())
    base.write_json(out/"run_status.json",{"status":"complete" if complete else "incomplete","restorations":len(restored),
        "model_errors":int(restored.restoration_status.ne("ok").sum()),"expected_restorations":1558,
        "OCR_protocol":shared.PROTOCOL_NAME,"training":False,"finetuning":False,"K":.01})
    return "\n".join(lines)
