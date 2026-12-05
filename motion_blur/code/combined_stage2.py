"""Combined Artifacts Stage 2 orchestration; frozen imported restoration cores."""
from io import StringIO, BytesIO
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json, time, shutil, re, gc, os
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt

BRANCHES={'svhn':['bypass','wiener','cnn'],
          'campus':['bypass','wiener_forced','wiener_fallback','cnn']}
LABELS={'bypass':'Stage 1 / bypass','wiener':'Known-kernel Wiener, K=0.01',
        'wiener_forced':'Estimated-kernel Wiener: forced candidate',
        'wiener_fallback':'Estimated-kernel Wiener + reliability fallback',
        'cnn':'Pretrained DeepDeblur GOPRO_L1'}

def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');base.write_json(temp,data);temp.replace(path)

def combined_kernel():
    L=9;k=np.zeros((L,L),np.float32);k[L//2,:]=1/L
    M=cv2.getRotationMatrix2D(((L-1)/2,(L-1)/2),18.,1)
    k=cv2.warpAffine(k,M,(L,L));k=k/k.sum()
    assert k.dtype==np.float32 and np.isfinite(k).all() and (k>=0).all() and np.isclose(k.sum(),1)
    return k

def validate_stage1(combined,out,mapping_text,source_texts):
    combined,out=Path(combined),Path(out)
    mapping=base.read_csv(StringIO(mapping_text));issues=[];rows=[];extra_records=[]
    for name,text in source_texts.items():(out/'logs'/name).write_text(text,encoding='utf-8')
    mapping.to_csv(out/'logs/label_split_mapping.csv',index=False)
    for dataset,n,devn in [('svhn',499,100),('campus',61,20)]:
        folder=combined/dataset/'1_lowlight';m=mapping[mapping.dataset==dataset]
        if len(m)!=n or m.sample_id.nunique()!=n or m.input_filename.nunique()!=n:
            issues.append({'dataset':dataset,'file':'mapping','error':'count or ID/filename uniqueness conflict'})
        if not m.ground_truth.str.fullmatch('[0-9]+').all():issues.append({'dataset':dataset,'file':'mapping','error':'invalid string GT'})
        if m.split.value_counts().to_dict()!={'eval':n-devn,'dev':devn}:
            issues.append({'dataset':dataset,'file':'split','error':'fixed split count differs'})
        pngs=list(folder.glob('*.png'));names=[p.name for p in pngs]
        if len(set(names))!=len(names):issues.append({'dataset':dataset,'file':'directory','error':'duplicate mounted filename'})
        for f in sorted(set(m.input_filename)-set(names)):
            issues.append({'dataset':dataset,'file':f,'error':'required cohort image missing'})
        # Preserve and report extra upload copies. Only a byte-identical '(1)' copy
        # of a listed file is explainable; distinct content remains a blocker.
        for f in sorted(set(names)-set(m.input_filename)):
            canonical=re.sub(r' \(1\)(?=\.png$)','',f)
            digest=base.sha256(folder/f)
            identical=canonical!=f and canonical in set(m.input_filename) and (folder/canonical).is_file() and base.sha256(folder/canonical)==digest
            extra_records.append({'dataset':dataset,'extra_filename':f,'listed_filename':canonical,'extra_sha256':digest,
                'byte_identical_to_listed':identical,'action':'preserved; outside explicit 499/61 cohort; no deletion' if identical else 'blocked unresolved extra input'})
            if not identical:issues.append({'dataset':dataset,'file':f,'error':'extra file is not a verified byte-identical upload copy'})
        try:
            log=base.read_csv(folder/'lowlight_log.csv');info=read_json(folder/'lowlight_run_info.json')
            shutil.copy2(folder/'lowlight_log.csv',out/'logs'/f'{dataset}_stage1_log.csv')
            shutil.copy2(folder/'lowlight_run_info.json',out/'logs'/f'{dataset}_stage1_run_info.json')
            if not {'filename','status'}.issubset(log.columns):raise ValueError('Stage 1 log requires filename/status; inspect actual schema')
            if len(log)!=n or log.filename.nunique()!=n or set(log.filename)!=set(m.input_filename):raise ValueError('Stage 1 log differs from fixed cohort')
            if not log.status.str.lower().eq('ok').all():raise ValueError('Stage 1 log contains non-ok entries')
            log=log.set_index('filename')
        except Exception as e:
            issues.append({'dataset':dataset,'file':'Stage 1 metadata','error':str(e)});continue
        def check_image(r):
            p=folder/r['input_filename']
            try:
                data=p.read_bytes()
                with Image.open(BytesIO(data)) as im:
                    im.load();mode=im.mode;w,h=im.size;a=np.asarray(im.convert('RGB'))
                # Exact byte-copy fallback must itself satisfy the RGB handoff interface.
                if mode!='RGB' or a.dtype!=np.uint8:raise ValueError('Stage 1 PNG must be RGB uint8 for byte-identical fallback')
                note=str(log.loc[p.name].get('note',''));size=re.search(r'(\d+)x(\d+)',note)
                if size and (w,h)!=(int(size[1]),int(size[2])):raise ValueError('Actual dimensions differ from Stage 1 log')
                return {**r,'image_path':str(p),'input_sha256':hashlib.sha256(data).hexdigest(),
                    'original_mode':mode,'width':w,'height':h,'stage1_note':note,
                    'stage1_reused_earlier':dataset=='campus' and p.name in ['137a.png','149a.png'],
                    'pixel_sha256':base.fingerprint({'shape':a.shape,'bytes_sha256':hashlib.sha256(a.tobytes()).hexdigest()})},None
            except Exception as e:return None,{'dataset':dataset,'file':str(p),'error':str(e)}
        # Independent read-only file checks; deterministic output order is retained.
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i,(record,issue) in enumerate(pool.map(check_image,m.sort_values('sample_id').to_dict('records')),1):
                if record is not None:rows.append(record)
                if issue is not None:issues.append(issue)
                if i%25==0 or i==n:print(f'Validated {dataset} {i}/{n}',flush=True)
    pd.DataFrame(issues,columns=['dataset','file','error']).to_csv(out/'logs/input_issues.csv',index=False)
    pd.DataFrame(extra_records,columns=['dataset','extra_filename','listed_filename','extra_sha256','byte_identical_to_listed','action']).to_csv(out/'logs/extra_upload_copies.csv',index=False)
    if extra_records:print(f'Explicit cohort unchanged; {len(extra_records)} extra upload files audited in logs/extra_upload_copies.csv. No files deleted.',flush=True)
    actual=pd.DataFrame(rows);actual.to_csv(out/'input_manifest.csv',index=False)
    if issues:raise RuntimeError(f'{len(issues)} input/mapping conflicts; see logs/input_issues.csv. No samples excluded/replaced.')
    assert len(actual)==560
    actual[actual.duplicated(['dataset','pixel_sha256'],keep=False)].to_csv(out/'logs/duplicate_content.csv',index=False)
    actual[['dataset','sample_id','source_id','pair_id','ground_truth','split']].to_csv(out/'split.csv',index=False)
    return actual

class Stage2Run:
    def __init__(self,out,inputs,env,config,model=None,device='cuda'):
        self.out=Path(out);self.inputs=inputs;self.env=env;self.config=config;self.model=model;self.device=device
        self.binding=base.fingerprint(config);self.kernel=combined_kernel()
        self.ocr=shared.ExperimentRunner(self.out,env)
        self.errors=base.read_csv(self.out/'logs/restoration_errors.csv').to_dict('records') if (self.out/'logs/restoration_errors.csv').exists() else []
        self.save_errors()

    def save_errors(self):
        pd.DataFrame(self.errors,columns=['dataset','sample_id','branch','stage','attempt','error']).to_csv(self.out/'logs/restoration_errors.csv',index=False)

    def error(self,r,branch,stage,attempt,e):
        self.errors.append({'dataset':r['dataset'],'sample_id':r['sample_id'],'branch':branch,'stage':stage,'attempt':attempt,'error':f'{type(e).__name__}: {e}'})
        self.save_errors()

    def estimate(self,r):
        folder=self.out/'logs/campus_kernels';folder.mkdir(exist_ok=True)
        key=base.fingerprint({'input':r['input_sha256'],'estimator':ESTIMATOR,'binding':self.binding})
        record=folder/f"{r['sample_id']}.json";kernel=folder/f"{r['sample_id']}.npy"
        if record.exists():
            saved=read_json(record)
            if saved['binding']==key and (not saved['candidate_available'] or (kernel.is_file() and base.sha256(kernel)==saved['kernel_sha256'])):
                return saved,np.load(kernel,allow_pickle=False) if saved['candidate_available'] else None
        if base.sha256(r['image_path'])!=r['input_sha256']:raise RuntimeError('Stage 1 input changed after validation')
        t=time.perf_counter();result,k,_=estimate_kernel(base.rgb(r['image_path']),ESTIMATOR)
        result.update(estimation_seconds=time.perf_counter()-t,binding=key,input_sha256=r['input_sha256'],
                      sample_id=r['sample_id'],source_id=r['source_id'],pair_id=r['pair_id'],kernel_path=str(kernel))
        if k is not None:np.save(kernel,k);result['kernel_sha256']=base.sha256(kernel)
        atomic_json(record,result);return result,k

    def restore_one(self,r,branch):
        target=self.out/r['dataset']/('2_deblur_'+branch)/r['input_filename']
        cache=self.out/'logs/restore_cache'/r['dataset']/branch/f"{r['sample_id']}.json"
        row={**r,'branch':branch,'method':LABELS[branch],'condition':branch,'output_path':str(target),
             'K':.01 if branch=='wiener' else (.1 if branch.startswith('wiener_') else ''),
             'kernel_length':'','kernel_angle':'','reliable':'','fallback':False,'fallback_reason':'',
             'status':'error','error':'','output_sha256':'','processing_seconds':0.,'restoration_seconds':0.,
             'estimation_seconds':0.,'model_inference_seconds':0.,'cache_hit':False,'model_mode':'',
             'source_sha256':r['input_sha256'],'stage1_path':r['image_path']}
        binding=base.fingerprint({'input':r['input_sha256'],'branch':branch,'configuration':self.binding})
        if cache.is_file():
            saved=read_json(cache)
            if saved.get('binding')==binding and saved.get('status')=='ok' and target.is_file() and base.sha256(target)==saved['output_sha256']:
                return {**saved,'cache_hit':True}
        for attempt in [1,2]:
            stage='read'
            try:
                if base.sha256(r['image_path'])!=r['input_sha256']:raise RuntimeError('Stage 1 changed; cannot reuse run')
                target.parent.mkdir(parents=True,exist_ok=True);start=time.perf_counter();a=base.rgb(r['image_path'])
                stage='restore'
                if branch=='wiener':
                    row.update(kernel_length=9,kernel_angle=18)
                    t=time.perf_counter();restored=shared.wiener_png_array(a,self.kernel,.01);row['restoration_seconds']=time.perf_counter()-t
                elif branch.startswith('wiener_'):
                    stage='estimate';est,k=self.estimate(r)
                    row.update(kernel_length=est['length_native_px'],kernel_angle=est['angle_deg'],
                        reliable=est['estimation_status']=='ok',estimation_status=est['estimation_status'],
                        candidate_available=est['candidate_available'],estimation_seconds=est['estimation_seconds'],
                        kernel_path=est['kernel_path'],kernel_sha256=est.get('kernel_sha256',''),
                        peak_robust_z=est['peak_robust_z'],peak_ratio=est['peak_ratio'])
                    if branch=='wiener_fallback' and not row['reliable']:
                        row.update(fallback=True,fallback_reason=est['reason']);shutil.copyfile(r['image_path'],target);restored=None
                    else:
                        if k is None:raise ValueError('Estimator returned no legal candidate PSF; forced restoration cannot substitute input')
                        stage='restore';t=time.perf_counter();restored=shared.wiener_png_array(a,k,.1);row['restoration_seconds']=time.perf_counter()-t
                elif branch=='cnn':
                    if self.model is None:raise RuntimeError('Official pretrained model not loaded')
                    t=time.perf_counter();restored,details=infer_native(self.model,a,self.device);row['restoration_seconds']=time.perf_counter()-t
                    row.update(model_inference_seconds=details['model_inference_seconds'],model_mode=details['mode'],inference_details=details)
                else:raise ValueError(branch)
                stage='save'
                if restored is not None:
                    if restored.shape!=a.shape or restored.dtype!=np.uint8:raise RuntimeError('Restoration native RGB shape/dtype mismatch')
                    Image.fromarray(restored,'RGB').save(target)
                with Image.open(target) as im:
                    im.load()
                    if im.mode!='RGB' or im.size!=(int(r['width']),int(r['height'])):raise RuntimeError('Saved handoff dimensions/mode mismatch')
                row.update(status='ok',error='',output_sha256=base.sha256(target),processing_seconds=time.perf_counter()-start,
                           binding=binding,attempts=attempt)
                if row['fallback'] and row['output_sha256']!=r['input_sha256']:raise AssertionError('Fallback must be byte-identical Stage 1 PNG')
                atomic_json(cache,row);return row
            except Exception as e:
                row.update(status='error',error=f'{type(e).__name__}: {e}',attempts=attempt)
                self.error(r,branch,stage,attempt,e);gc.collect()
                if str(self.device).startswith('cuda'):torch.cuda.empty_cache()
        # Failed output is never handed off as a valid image.
        atomic_json(cache,{**row,'binding':binding});return row

    def run(self,subset,phase):
        restorations=[];predictions=[]
        for dataset in ['svhn','campus']:
            data=subset[subset.dataset==dataset]
            for branch in BRANCHES[dataset]:
                records=[]
                for i,r in enumerate(data.sort_values('sample_id').to_dict('records'),1):
                    if branch=='bypass':
                        rr={**r,'branch':branch,'method':LABELS[branch],'condition':branch,'source_sha256':r['input_sha256'],
                            'stage1_path':r['image_path'],'output_path':r['image_path'],'output_sha256':r['input_sha256'],
                            'status':'ok','error':'','fallback':False,'fallback_reason':'','processing_seconds':0.,
                            'restoration_seconds':0.,'model_inference_seconds':0.,'estimation_seconds':0.,'K':'',
                            'kernel_length':'','kernel_angle':'','reliable':'','cache_hit':False}
                    else:rr=self.restore_one(r,branch)
                    restorations.append(rr)
                    records.append({**rr,'image_path':rr['output_path'],'input_sha256':rr['output_sha256'],
                                    'restoration_status':rr['status'],'restoration_error':rr['error'],
                                    'restoration_binding':rr.get('binding',self.binding)})
                    if i%10==0 or i==len(data):
                        pd.DataFrame(restorations).to_csv(self.out/'logs'/f'{phase}_restoration_log.csv',index=False)
                        print(f'{phase} {dataset}/{branch} restoration {i}/{len(data)}',flush=True)
                        atomic_json(self.out/'run_status.json',{'status':'running','phase':phase,'dataset':dataset,'branch':branch,'processed':i,'expected':len(data)})
                pred=self.ocr.predict(pd.DataFrame(records),f'ocr/{phase}/{dataset}/{branch}')
                predictions.extend(pred.to_dict('records'))
                pd.DataFrame(predictions).to_csv(self.out/'ocr'/f'{phase}_predictions.csv',index=False)
        return pd.DataFrame(restorations),pd.DataFrame(predictions)

def summarize_stage2(out,inputs,logs,preds):
    out=Path(out);tables=[];paired=[]
    assert len(preds)==1741 and not preds.duplicated(['dataset','branch','sample_id']).any()
    for dataset,n,devn in [('svhn',499,100),('campus',61,20)]:
        for split,N in [('dev',devn),('eval',n-devn),('all',n)]:
            group=preds[(preds.dataset==dataset)&(preds.split.eq(split) if split!='all' else True)]
            bypass=group[group.branch=='bypass'].set_index('sample_id');assert len(bypass)==N
            for branch in BRANCHES[dataset]:
                frame=group[group.branch==branch];assert len(frame)==N and set(frame.sample_id)==set(bypass.index)
                m=metrics(frame);base_m=metrics(bypass)
                rr=frame.set_index('sample_id');ok=rr.status.eq('ok')&bypass.status.eq('ok')
                repaired=ok&rr.correct.eq(True)&~bypass.correct.eq(True)
                damaged=ok&~rr.correct.eq(True)&bypass.correct.eq(True)
                complete=bool(ok.all());rest=logs[(logs.dataset==dataset)&(logs.branch==branch)&logs.sample_id.isin(rr.index)]
                tables.append({'dataset':dataset,'split':split,'branch':branch,'method':LABELS[branch],**m,
                    'repaired_vs_stage1':int(repaired.sum()) if complete else None,'damaged_vs_stage1':int(damaged.sum()) if complete else None,
                    'accuracy_change_pp':m['accuracy_percent']-base_m['accuracy_percent'] if complete else None,
                    'fallback_count':int(rest.fallback.eq(True).sum()),'restoration_failures':int(rest.status.ne('ok').sum()),
                    'processing_seconds':float(rest.processing_seconds.sum()),'restoration_seconds':float(rest.restoration_seconds.sum()),
                    'estimation_seconds':float(rest.estimation_seconds.sum()),'model_inference_seconds':float(rest.model_inference_seconds.sum()),
                    'ocr_seconds':float(frame.ocr_seconds.sum()),'preprocessing_seconds':float(frame.preprocessing_seconds.sum())})
                if split=='all' and branch!='bypass':
                    for sid in sorted(rr.index):
                        a=bypass.loc[sid];b=rr.loc[sid]
                        paired.append({'dataset':dataset,'sample_id':sid,'source_id':b.source_id,'pair_id':b.pair_id,'split':b.split,'branch':branch,
                            'ground_truth':b.ground_truth,'stage1_prediction':a.normalized_prediction,'restored_prediction':b.normalized_prediction,
                            'stage1_correct':a.correct,'restored_correct':b.correct,'repaired':bool(repaired.loc[sid]),'damaged':bool(damaged.loc[sid]),
                            'comparison_complete':bool(ok.loc[sid]),'edit_distance_change':b.edit_distance-a.edit_distance if ok.loc[sid] else None})
    summary=pd.DataFrame(tables);changes=pd.DataFrame(paired)
    summary.to_csv(out/'tables/summary.csv',index=False);changes.to_csv(out/'tables/paired_changes.csv',index=False)
    preds.to_csv(out/'ocr/predictions.csv',index=False);logs.to_csv(out/'logs/restoration_log.csv',index=False)
    handoff=logs.copy();handoff['path_relative_to_combined']=handoff.output_path.map(lambda p:os.path.relpath(p,out.parent).replace('\\','/'))
    handoff['usable']=handoff.status.eq('ok');handoff.to_csv(out/'handoff_manifest.csv',index=False)
    unresolved=preds[preds.status!='ok'];unresolved.to_csv(out/'logs/unresolved_errors.csv',index=False)
    pd.concat([base.read_csv(out/'execution_errors.csv'),base.read_csv(out/'logs/restoration_errors.csv')],ignore_index=True).to_csv(out/'logs/execution_errors.csv',index=False)
    summary[summary.split=='eval'].to_csv(out/'tables/main_eval_comparison.csv',index=False)
    for dataset in ['svhn','campus']:
        s=summary[(summary.dataset==dataset)&(summary.split=='eval')]
        fig,axs=plt.subplots(1,2,figsize=(13,4));x=np.arange(len(s));names=s.branch.str.replace('_','\n')
        for ax,col,title in [(axs[0],'accuracy_percent','Exact-match accuracy (%)'),(axs[1],'empty_percent','Normal empty output (%)')]:
            ax.bar(x,s[col].astype(float));ax.set_xticks(x,names);ax.set_ylabel(title);ax.set_ylim(0,105)
            for j,r in enumerate(s.to_dict('records')):
                if r['complete']:ax.text(j,float(r[col])+1,f"{r[col]:.2f}%\n{int(r['correct'] if col=='accuracy_percent' else r['normal_empty_count'])}/{r['N']}",ha='center',fontsize=9)
        fig.suptitle(f'{dataset.upper()} Stage 2 effect; existing eval split, previously inspected')
        fig.tight_layout();fig.savefig(out/'figures'/f'{dataset}_eval_comparison.png',dpi=160);plt.close(fig)
    contact_sheets(out,preds,changes)
    write_reports(out,summary,changes,logs)
    counts=logs.groupby(['dataset','branch']).size().to_dict()
    atomic_json(out/'run_status.json',{'status':'complete' if unresolved.empty else 'incomplete','predictions':len(preds),
        'unresolved_errors':len(unresolved),'handoff_records':len(handoff),'restored_pngs':int(((logs.branch!='bypass')&logs.status.eq('ok')).sum()),
        'branch_counts':{str(k):v for k,v in counts.items()},'completed_utc':datetime.now(timezone.utc).isoformat(),
        'full_hybrid_evaluated':False,'default_branch_selected':False})
    return summary,changes

def contact_sheets(out,preds,changes):
    out=Path(out);folder=out/'figures/case_examples';folder.mkdir(exist_ok=True)
    for dataset in ['svhn','campus']:
        basepred=preds[(preds.dataset==dataset)&(preds.branch=='bypass')].sort_values('sample_id')
        ids=basepred.sample_id.tolist();fixed=np.random.default_rng(253).choice(ids,min(4,len(ids)),replace=False).tolist()
        cases=[('fixed_seed253',fixed,'Fixed random sample; not selected by OCR')]
        for branch in BRANCHES[dataset][1:]:
            c=changes[(changes.dataset==dataset)&(changes.branch==branch)&changes.comparison_complete].sort_values('sample_id')
            for kind,mask in [('repaired',c.repaired),('damaged',c.damaged),('no_improvement',~c.repaired&~c.damaged)]:
                selected=c[mask].head(2).sample_id.tolist()
                if selected:cases.append((branch+'_'+kind,selected,f'Outcome-selected explanatory cases: {branch}, {kind}'))
        for tag,sids,note in cases:
            branches=BRANCHES[dataset];fig,axs=plt.subplots(len(sids),len(branches),figsize=(4*len(branches),3.5*len(sids)),squeeze=False)
            for i,sid in enumerate(sids):
                for j,branch in enumerate(branches):
                    row=preds[(preds.dataset==dataset)&(preds.sample_id==sid)&(preds.branch==branch)].iloc[0];ax=axs[i,j]
                    if row.status=='ok':ax.imshow(base.rgb(row.image_path));p=row.normalized_prediction or '<EMPTY>'
                    else:p='<EXECUTION ERROR>'
                    ax.set_title(f"{row.source_id} / GT {row.ground_truth}\n{branch}: {p}"+(' [fallback]' if row.fallback else ''),fontsize=9);ax.axis('off')
            fig.suptitle(note+'; display scaled only, no enhancement',fontsize=11);fig.tight_layout()
            fig.savefig(folder/f'{dataset}_{tag}.png',dpi=130);plt.close(fig)

def write_reports(out,summary,changes,logs):
    out=Path(out);cn=['# Combined Artifacts Stage 2：Motion Deblurring','',
        '本轮评估 Stage 1 Zero-DCE 之后去模糊对识别的影响。完整 Hybrid 性能须待 Stage 3 透视矫正后，对所有分支统一评估。未按 eval 成绩选择默认管线。',
        '沿用 SVHN 100/399、校园20/41划分；这些数据此前已被检查，不是新的独立测试集。所有分支在同一实际环境下重新运行冻结OCR协议D。',
        'SVHN已知生成核为float32 9×9/+18°，生成边界REFLECT；恢复仍是既有32px REFLECT_101 padding。K=.01沿用独立实验而未调优。gamma、噪声和非线性Zero-DCE使输入不再严格满足线性卷积，已知核结果不是性能上限。',
        '校园从当前Stage 1重新估计一个候选核，固定K=.1及原可靠性规则。forced不因低可靠性回退；fallback分支仅按预定图像规则复制Stage 1，不能算成功去模糊。137a/149a保留Stage 1早期复用记录。','',
        '| Dataset / split | Method | Correct / N | Accuracy | Corpus CER | Empty | Repair / damage | Δ pp | Fallback |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    en=['# Stage 2 team handoff','',
        'All native-size RGB PNG branches are listed in handoff_manifest.csv. Use a complete branch for Stage 3 perspective correction; do not select an image-specific winner by GT/OCR. Bypass references the existing Stage 1 files.',
        'No perspective correction, model training, parameter search or automatic branch selection was performed. These are Stage 2 OCR effects, not final Hybrid performance. Existing dev/eval splits are reused and previously inspected.',
        'SVHN: known float32 generation PSF, K=0.01 inherited without retuning. Campus: re-estimated current-image cepstral candidate, K=0.1, forced and reliability-fallback branches kept separate. Fallback is an exact Stage 1 PNG copy. CNN: pinned official GOPRO_L1 FP32, native RGB 0..255, full inference then 512/64 tiles only after CUDA OOM.',
        'Generation REFLECT and fixed Wiener padding REFLECT_101 differ. Nonlinear low-light/Zero-DCE processing violates a simple linear blur model. No guarantee of an upper bound. Runtime device/timing details are in environment.json and logs; CPU/GPU times do not establish algorithmic speed superiority.',
        'The generation rgb dtype was not independently confirmed and is recorded as unknown. Stage 1 campus 137a/149a were reused from an earlier Stage 1 run, as supplied. Outputs preserve the supplied Stage 1 native extent; no recropping.',
        '', '| Dataset (eval) | Method | Correct / N | Exact-match | CER | Empty | Repaired / Damaged vs Stage 1 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in summary.to_dict('records'):
        if r['complete']:
            cn.append(f"| {r['dataset']} / {r['split']} | {r['method']} | {int(r['correct'])}/{r['N']} | {r['accuracy_percent']:.2f}% | {r['corpus_cer']:.4f} | {r['normal_empty_count']} | {int(r['repaired_vs_stage1'])}/{int(r['damaged_vs_stage1'])} | {r['accuracy_change_pp']:+.2f} | {r['fallback_count']} |")
            if r['split']=='eval':en.append(f"| {r['dataset']} | {r['method']} | {int(r['correct'])}/{r['N']} | {r['accuracy_percent']:.2f}% | {r['corpus_cer']:.4f} | {r['normal_empty_count']} | {int(r['repaired_vs_stage1'])}/{int(r['damaged_vs_stage1'])} |")
        else:cn.append(f"| {r['dataset']} / {r['split']} | {r['method']} | incomplete/{r['N']} | 未报告完整指标 | — | {r['normal_empty_count']} | — | — | {r['fallback_count']} |")
    cn+=['','修复/损坏的具体ID与预测见 tables/paired_changes.csv，结果选择案例已在图中标注。未经图像检查，不能将变化归因于具体笔画丢失、透视、噪声或过度平滑；这些只是待检查的机制假设。',
         '没有因为效果差而更换核、K、OCR或CNN；无配准校园参考，不计算PSNR/SSIM。执行异常与正常空输出分开，异常行保留原分母。']
    for dataset in ['svhn','campus']:
        ev=summary[(summary.dataset==dataset)&(summary.split=='eval')&summary.branch.ne('bypass')]
        for r in ev.to_dict('records'):
            if r['complete']:cn.append(f"{dataset} eval：{r['method']} 相对Stage 1净变化 {r['accuracy_change_pp']:+.2f} 个百分点，修复{int(r['repaired_vs_stage1'])}、损坏{int(r['damaged_vs_stage1'])}；回退{r['fallback_count']}/{r['N']}。")
    (out/'summary_zh.md').write_text('\n\n'.join(cn[:6])+'\n'+'\n'.join(cn[6:]),encoding='utf-8')
    (out/'HANDOFF_EN.md').write_text('\n'.join(en),encoding='utf-8')
