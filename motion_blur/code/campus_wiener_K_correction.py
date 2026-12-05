"""Limited correction: select global K from saved forced-candidate development outputs only."""
from pathlib import Path
from datetime import datetime,timezone
import json,re,time,shutil
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt

KS=[.003,.01,.03,.1]
OLD_PURE='Estimated-kernel Wiener (forced candidate)'
OLD_FALLBACK='Estimated-kernel Wiener + reliability fallback'
METHOD_ORDER=['Reference D','Blur D','DeepDeblur D','Wiener: original K=0.1','Wiener: corrected K','Corrected K + reliability fallback']

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def truth(value):return str(value).lower()=='true'

def initialize_correction(source,out,current_env):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    config=read_json(source/'config.json')
    assert config['ocr']==D_PROTOCOL and config['protocol_name']==PROTOCOL_NAME,'D protocol differs'
    if normalized_environment(config['environment'])!=normalized_environment(current_env):
        raise RuntimeError('OCR environment changed; cannot reuse this correction as the same experiment. Restore the existing runtime, no automatic installs/downgrades.')
    assert config['Wiener_core']==RESTORATION,'Wiener core differs'
    split=base.read_csv(source/'split.csv');assert len(split)==61 and split.sample_id.nunique()==61
    assert split.split.value_counts().to_dict()=={'adaptation_holdout':41,'development':20}
    estimates=base.read_csv(source/'kernel_estimates.csv');inputs=base.read_csv(source/'input_manifest.csv')
    assert len(estimates)==61 and estimates.sample_id.nunique()==61 and len(inputs)==122
    assert set(estimates.sample_id)==set(split.sample_id)
    assert inputs.ground_truth.str.fullmatch('[0-9]+').all() and not inputs.duplicated(['sample_id','condition']).any()
    audits=[];problems=[]
    for r in inputs.to_dict('records'):
        try:
            a=base.rgb(r['image_path']);digest=base.sha256(r['image_path'])
            assert digest==r['input_sha256'],'Native image hash changed'
            assert a.shape==(int(r['height']),int(r['width']),3),'Native image size changed'
            audits.append({'sample_id':r['sample_id'],'kind':r['condition'],'path':r['image_path'],'sha256':digest,'status':'ok'})
        except Exception as exc:problems.append({'sample_id':r['sample_id'],'stage':'native_input','error':str(exc)})
    blur=inputs[inputs.condition=='blur'].set_index('sample_id')
    for r in estimates.to_dict('records'):
        b=blur.loc[r['sample_id']]
        assert r['ground_truth']==b.ground_truth and r['input_sha256']==b.input_sha256
        if r['estimation_status']=='error':problems.append({'sample_id':r['sample_id'],'stage':'saved_estimator','error':r['error']});continue
        if not truth(r['candidate_available']):
            audits.append({'sample_id':r['sample_id'],'kind':'candidate','path':'','sha256':'','status':'no_legal_candidate'});continue
        try:
            p=Path(r['psf_path']);kernel=np.load(p,allow_pickle=False)
            assert base.sha256(p)==r['psf_sha256'],'Saved candidate PSF changed'
            assert kernel.ndim==2 and all(v%2==1 for v in kernel.shape)
            assert np.isfinite(kernel).all() and (kernel>=0).all() and np.isclose(kernel.sum(),1)
            audits.append({'sample_id':r['sample_id'],'kind':'candidate','path':str(p),'sha256':r['psf_sha256'],'status':r['estimation_status']})
        except Exception as exc:problems.append({'sample_id':r['sample_id'],'stage':'saved_candidate','error':str(exc)})
    pd.DataFrame(audits).to_csv(out/'input_kernel_audit.csv',index=False)
    pd.DataFrame(problems,columns=['sample_id','stage','error']).to_csv(out/'input_errors.csv',index=False)
    if problems:raise RuntimeError('Input/kernel errors; no silent fallback or exclusion. See input_errors.csv')
    for name in ['split.csv','input_manifest.csv','kernel_estimates.csv','config.json','frozen_K.json']:
        dest=out/('source_'+name if name in ['config.json','frozen_K.json'] else name)
        if dest.exists():assert base.sha256(dest)==base.sha256(source/name),'Existing correction provenance changed'
        else:shutil.copy2(source/name,dest)
    binding={'source_run':str(source),'source_config_sha256':base.sha256(source/'config.json'),
        'split_sha256':base.sha256(source/'split.csv'),'candidate_table_sha256':base.sha256(source/'kernel_estimates.csv'),
        'input_manifest_sha256':base.sha256(source/'input_manifest.csv'),'ocr':D_PROTOCOL,
        'environment':current_env,'Wiener_core':RESTORATION,'K_candidates':KS,'selection_basis':'forced_candidate_no_fallback',
        'estimator_recomputed':False,'threshold_changed':False,'holdout_previously_inspected':True,
        'source_local_notebook_sha256':SOURCE_NOTEBOOK_SHA256}
    signature=base.fingerprint(binding)
    if (out/'config.json').is_file():assert read_json(out/'config.json')['binding']==signature
    else:base.write_json(out/'config.json',{**binding,'binding':signature,'created_utc':datetime.now(timezone.utc).isoformat()})
    (out/'environment.txt').write_text(json.dumps(current_env,ensure_ascii=False,indent=2),encoding='utf-8')
    return config,split,estimates,inputs,signature


class ReuseAudit:
    def __init__(self,out,config,estimates,inputs):
        self.out=Path(out);self.config=config;self.estimates=estimates.set_index('sample_id');self.inputs=inputs
        self.rows=[];self.checked={}
    def verify(self,frame,ids,label,K=None,mode=None):
        assert len(frame)==len(ids) and frame.sample_id.nunique()==len(ids) and set(frame.sample_id)==set(ids),label+' cohort mismatch'
        result=[]
        for r in frame.sort_values('sample_id').to_dict('records'):
            sid=r['sample_id'];e=self.estimates.loc[sid];issues=[]
            try:
                assert r['ground_truth']==e.ground_truth,'GT mismatch'
                assert r['protocol']==PROTOCOL_NAME,'OCR protocol mismatch'
                assert r['status']=='ok','Historical execution error is not an empty prediction'
                if K is not None:
                    assert float(r['K'])==K and r['binding']==e.binding and r['psf_sha256']==e.psf_sha256
                    assert r['restoration_status']=='ok'
                    assert truth(r['fallback'])==(mode=='fallback' and e.estimation_status=='unreliable'),'Fallback rule changed'
                    expected=base.fingerprint({'estimate':e.binding,'psf':e.psf_sha256,'K':K,'mode':mode,
                        'restoration':self.config['Wiener_core'],'implementation':self.config['implementation_sha256']})
                    assert r['restoration_binding']==expected,'Restoration input/config binding differs'
                p=Path(r['image_path']);prep=Path(r['ocr_input_path'])
                key=(str(p),r['input_sha256'],str(prep))
                if key not in self.checked:
                    assert p.is_file() and base.sha256(p)==r['input_sha256'],'Saved RGB image missing/changed'
                    a=base.rgb(p)
                    condition='reference' if label=='Reference D' else 'blur'
                    native=self.inputs[(self.inputs.sample_id==sid)&(self.inputs.condition==condition)].iloc[0]
                    assert a.shape==(int(native.height),int(native.width),3),'Image not native-size'
                    if label in ['Reference D','Blur D']:assert r['input_sha256']==native.input_sha256
                    if label=='DeepDeblur D':
                        # Previous comparison manifest was already tied to the original CNN run; verify that provenance below as well.
                        assert r['input_sha256']==CNN_SOURCE_HASHES[sid]
                    with Image.open(prep) as im:im.load();assert im.mode=='L';old=np.array(im)
                    assert np.array_equal(old,resize_then_prepare(a,D_PROTOCOL)),'Prepared OCR pixels differ'
                    self.checked[key]=True
                normalized=re.sub(r'\s+','',r['raw_prediction'])
                assert normalized==r['normalized_prediction'],'Output normalization differs'
                assert int(float(r['edit_distance']))==base.edit_distance(r['ground_truth'],normalized)
                assert truth(r['correct'])==(normalized==r['ground_truth'])
                scored=score_row(r)
                scored.update(reused=True,source_prediction_path=r.get('source_prediction_path',''),
                    fallback=truth(r.get('fallback','False')),new_restoration_seconds=0.,new_ocr_seconds=0.)
                result.append(scored)
            except Exception as exc:issues.append(f'{type(exc).__name__}: {exc}')
            self.rows.append({'label':label,'sample_id':sid,'K':K,'mode':mode,'reusable':not issues,'issues':'; '.join(issues)})
        pd.DataFrame(self.rows).to_csv(self.out/'reuse_audit.csv',index=False)
        if any(r['issues'] for r in self.rows):raise RuntimeError('Incompatible saved results; see reuse_audit.csv. No silent reuse or exclusions.')
        return pd.DataFrame(result)


def select_from_forced(source,out,split,audit,binding):
    source=Path(source);out=Path(out);ids=set(split[split.split=='development'].sample_id)
    all_candidates=base.read_csv(source/'K_candidate_predictions.csv')
    candidates=all_candidates[all_candidates['mode']=='pure'].copy()
    assert len(candidates)==80 and set(pd.to_numeric(candidates.K))==set(KS)
    old=base.read_csv(source/'predictions.csv');blur=old[(old.method=='Blur')&old.sample_id.isin(ids)].copy()
    blur=audit.verify(blur,ids,'Blur D');tables=[];pairs=[];results={}
    for K in KS:
        f=candidates[pd.to_numeric(candidates.K)==K].copy()
        f['source_prediction_path']=str(source/'K_candidate_predictions.csv')
        f=audit.verify(f,ids,f'development_forced_K{K:g}',K,'pure');results[K]=f
        detail,change=paired_changes(blur,f,f'K={K:g} vs Blur');pairs.append(detail.assign(K=K))
        tables.append({'K':K,**metrics(f),'repaired_vs_Blur':change['repaired'],'damaged_vs_Blur':change['damaged']})
    table=pd.DataFrame(tables);table.to_csv(out/'development_K_comparison.csv',index=False)
    combined=pd.concat([f.assign(selection_K=K) for K,f in results.items()],ignore_index=True)
    combined.to_csv(out/'development_all_K_predictions.csv',index=False)
    pd.concat(pairs,ignore_index=True).to_csv(out/'development_K_paired_changes.csv',index=False)
    if not table.complete.all():raise RuntimeError('Incomplete development results; selection cannot proceed')
    ranked=table.sort_values(['correct','corpus_cer','K'],ascending=[False,True,False]);best=ranked.iloc[0];K=float(best.K)
    tied_correct=table[table.correct==best.correct];tied_cer=tied_correct[np.isclose(tied_correct.corpus_cer,best.corpus_cer,rtol=0,atol=1e-14)]
    selection={'selected_K':K,'selection_basis':'20 development pairs; forced candidate Wiener without reliability fallback',
        'ranking':'exact-match correct descending, corpus CER ascending, then K descending','candidates':KS,
        'development_results':table.to_dict('records'),'development_Blur':metrics(blur),
        'same_correct_Ks':tied_correct.K.tolist(),'same_correct_and_CER_Ks':tied_cer.K.tolist(),
        'tie_break_used':'larger K' if len(tied_cer)>1 else ('lower corpus CER' if len(tied_correct)>1 else 'higher exact match'),
        'all_candidates_worse_than_Blur':bool(table.correct.max()<metrics(blur)['correct']),
        'selection_evidence_limited':len(tied_cer)>1,'source_run':str(source),'binding':binding,
        'split_sha256':base.sha256(out/'split.csv'),'development_predictions_sha256':base.sha256(out/'development_all_K_predictions.csv'),
        'saved_before_corrected_holdout_evaluation':True,'holdout_previously_inspected':True,
        'interpretation':'exploratory correction of selection procedure, not a new untouched test',
        'created_utc':datetime.now(timezone.utc).isoformat()}
    path=out/'selection.json'
    if path.is_file():
        prior=read_json(path)
        for field in ['selected_K','binding','split_sha256','development_predictions_sha256']:assert prior[field]==selection[field]
    else:base.write_json(path,selection)
    return K,table,results


def recover_with_saved_candidate(rows,K,mode,out,env):
    """Only needed if corrected K differs; no kernel estimation or parameter search."""
    out=Path(out);folder=out/'new_restored'/mode;folder.mkdir(parents=True,exist_ok=True);records=[]
    runner=ExperimentRunner(out,env)
    for r in rows.to_dict('records'):
        fallback=mode=='fallback' and r['estimation_status']=='unreliable'
        row={**r,'K':K,'fallback':fallback,'restoration_applied':not fallback,'restoration_status':'error','restoration_error':'',
             'blur_image_path':r['image_path'],'image_path':str(folder/(r['sample_id']+'.png')),'restoration_seconds':0.}
        if r['estimation_status']=='error' or (not fallback and not truth(r['candidate_available'])):
            row['restoration_error']='Saved candidate absent/failed; no invented kernel';records.append(row);continue
        for attempt in [1,2]:
            try:
                start=time.perf_counter();p=Path(row['image_path'])
                assert base.sha256(r['image_path'])==r['input_sha256']
                if fallback:shutil.copy2(r['image_path'],p)
                else:
                    assert base.sha256(r['psf_path'])==r['psf_sha256']
                    a=wiener_png_array(base.rgb(r['image_path']),np.load(r['psf_path'],allow_pickle=False),K)
                    assert a.shape==(int(r['height']),int(r['width']),3)
                    Image.fromarray(a).save(p)
                row.update(restoration_status='ok',restoration_seconds=time.perf_counter()-start,input_sha256=base.sha256(p),
                    restoration_binding=base.fingerprint({'source':r['binding'],'K':K,'mode':mode,'core':RESTORATION}))
                break
            except Exception as exc:runner.error(r,'restoration',attempt,exc);row['restoration_error']=str(exc)
        records.append(row)
    restored=pd.DataFrame(records);restored.to_csv(folder/'manifest.csv',index=False)
    return runner.predict(restored,f'new_OCR/{mode}',D_PROTOCOL)


def evaluate_correction(source,out,split,estimates,audit,selected_K,dev_results,env):
    source=Path(source);out=Path(out);selection=read_json(out/'selection.json')
    assert selected_K==selection['selected_K'] and base.sha256(out/'split.csv')==selection['split_sha256']
    started=out/'evaluation_started.json'
    if not started.is_file():base.write_json(started,{'selection_sha256':base.sha256(out/'selection.json'),
        'started_utc':datetime.now(timezone.utc).isoformat(),'previously_inspected_holdout':True})
    else:assert read_json(started)['selection_sha256']==base.sha256(out/'selection.json')
    old=base.read_csv(source/'predictions.csv');ids=set(split.sample_id);frames={}
    for label,old_method in [('Reference D','Reference'),('Blur D','Blur'),('DeepDeblur D','DeepDeblur'),('Wiener: original K=0.1',OLD_PURE)]:
        frame=old[old.method==old_method].copy();frame['source_prediction_path']=str(source/'predictions.csv')
        frames[label]=audit.verify(frame,ids,label,.1 if old_method==OLD_PURE else None,'pure' if old_method==OLD_PURE else None)
    if selected_K==.1:
        frames['Wiener: corrected K']=frames['Wiener: original K=0.1'].copy()
        f=old[old.method==OLD_FALLBACK].copy();f['source_prediction_path']=str(source/'predictions.csv')
        frames['Corrected K + reliability fallback']=audit.verify(f,ids,'Corrected K + reliability fallback',.1,'fallback')
        reuse={'new_restorations':0,'new_OCR_calls':0,'reason':'Corrected selection is K=.1; same input/kernel/core/environment/D. All results reused.'}
    else:
        hold=estimates[estimates['split']=='adaptation_holdout'];new=recover_with_saved_candidate(hold,selected_K,'pure',out,env)
        frames['Wiener: corrected K']=pd.concat([dev_results[selected_K],new],ignore_index=True)
        frames['Corrected K + reliability fallback']=recover_with_saved_candidate(estimates,selected_K,'fallback',out,env)
        reuse={'new_restorations':'see new_restored manifests','new_OCR_calls':'see new_OCR','reason':'K differs; only fixed saved kernels used'}
    (out/'new_restored').mkdir(exist_ok=True)
    base.write_json(out/'reuse_summary.json',reuse)
    (out/'new_restored/README.txt').write_text('No images newly restored when selected_K=.1. Exact source PNG paths and SHA256 are listed in reused_images_manifest.csv; historical images remain untouched.',encoding='utf-8')
    combined=pd.concat([f.assign(method=m) for m,f in frames.items()],ignore_index=True)
    assert len(combined)==366 and not combined.duplicated(['method','sample_id']).any()
    combined.to_csv(out/'predictions.csv',index=False)
    combined[['sample_id','method','ground_truth','image_path','input_sha256','ocr_input_path']].to_csv(out/'reused_images_manifest.csv',index=False)
    summaries=[];pair_details=[];pair_summaries=[];edit_rows=[]
    for cohort,cohort_ids in [('development',set(split[split.split=='development'].sample_id)),('adaptation_holdout',set(split[split.split=='adaptation_holdout'].sample_id)),('all_61',ids)]:
        sub={m:f[f.sample_id.isin(cohort_ids)] for m,f in frames.items()}
        for method,f in sub.items():
            assert len(f)==len(cohort_ids)
            fall=int(f.get('fallback',pd.Series(False,index=f.index)).eq(True).sum())
            detail,change=paired_changes(sub['Blur D'],f,method+' vs Blur')
            summaries.append({'split':cohort,'method':method,**metrics(f),'repaired_vs_Blur':change['repaired'],
                'damaged_vs_Blur':change['damaged'],'fallback_count':fall,'fallback_percent':100*fall/len(f)})
            pair_details.append(detail.assign(split=cohort,method=method,control='Blur D'))
        detail,change=paired_changes(sub['Wiener: original K=0.1'],sub['Wiener: corrected K'],'Corrected K vs old K')
        pair_details.append(detail.assign(split=cohort,method='Wiener: corrected K',control='Wiener: original K=0.1'))
        pair_summaries.append({'split':cohort,**change})
        for control in ['Blur D','Wiener: original K=0.1']:
            a=sub[control].set_index('sample_id');b=sub['Wiener: corrected K'].set_index('sample_id')
            for sid in sorted(cohort_ids):
                x,y=a.loc[sid],b.loc[sid];ok=x.status=='ok' and y.status=='ok'
                edit_rows.append({'split':cohort,'control':control,'sample_id':sid,'ground_truth':x.ground_truth,
                    'control_prediction':x.normalized_prediction,'corrected_prediction':y.normalized_prediction,'pair_complete':ok,
                    'control_edit_distance':x.edit_distance,'corrected_edit_distance':y.edit_distance,
                    'edit_distance_delta':y.edit_distance-x.edit_distance if ok else None,
                    'became_exact':bool(ok and not x.correct and y.correct),'lost_exact':bool(ok and x.correct and not y.correct),
                    'still_wrong_more_character_errors':bool(ok and not x.correct and not y.correct and y.edit_distance>x.edit_distance)})
    summary=pd.DataFrame(summaries);summary.to_csv(out/'summary.csv',index=False)
    pd.concat(pair_details,ignore_index=True).to_csv(out/'paired_results.csv',index=False)
    pd.DataFrame(pair_summaries).to_csv(out/'corrected_vs_old_K.csv',index=False)
    edits=pd.DataFrame(edit_rows);edits.to_csv(out/'edit_distance_changes.csv',index=False)
    main=edits[(edits.split=='adaptation_holdout')&(edits.control=='Blur D')]
    extremes=pd.concat([main.sort_values(['edit_distance_delta','sample_id'],ascending=[False,True]).head(5).assign(direction='largest_increases'),
                        main.sort_values(['edit_distance_delta','sample_id']).head(5).assign(direction='largest_decreases')])
    extremes.to_csv(out/'holdout_largest_edit_changes.csv',index=False)
    for cohort in ['development','adaptation_holdout','all_61']:summary[summary.split==cohort].to_csv(out/f'comparison_{cohort}.csv',index=False)
    presentation_table(summary,out,selected_K)
    report=correction_analysis(summary,pd.DataFrame(pair_summaries),main,out,selected_K)
    base.write_json(out/'run_status.json',{'status':'complete' if summary.complete.all() else 'incomplete','pairs':61,
        'comparison_prediction_rows':366,'development_K_rows':80,'selected_K':selected_K,**reuse,
        'unresolved_execution_errors':int(combined.status.ne('ok').sum()),'previously_inspected_holdout':True})
    return summary,main,report


def presentation_table(summary,out,K):
    out=Path(out);f=summary[summary.split=='adaptation_holdout'].set_index('method').loc[METHOD_ORDER]
    labels=['Reference D (separate photo)','Blur D','DeepDeblur D','Wiener, original K=0.1',f'Wiener, corrected K={K:g}',f'Corrected K={K:g} + reliability fallback']
    rows=[[label,f"{int(r.correct)}/{int(r.N)}",f"{r.accuracy_percent:.2f}%",f"{r.corpus_cer:.4f}",f"{int(r.repaired_vs_Blur)} / {int(r.damaged_vs_Blur)}"] for label,(_,r) in zip(labels,f.iterrows())]
    columns=['Method','Correct / N','Exact-match accuracy','CER','Repaired / Damaged vs. Blur']
    pd.DataFrame(rows,columns=columns).to_csv(out/'presentation_results_en.csv',index=False)
    fig,ax=plt.subplots(figsize=(14,5.4));ax.axis('off')
    fig.text(.04,.94,'Campus real motion blur: corrected Wiener K selection',fontsize=18,weight='bold',color='#142D4E')
    fig.text(.04,.875,'Adaptation holdout, n=41; previously inspected.',fontsize=13,color='#334155')
    table=ax.table(cellText=rows,colLabels=columns,cellLoc='center',colWidths=[.36,.115,.18,.09,.255],bbox=[0,.18,1,.71])
    table.auto_set_font_size(False);table.set_fontsize(11)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('#D3DFEB');cell.set_linewidth(.65)
        if i==0:cell.set_facecolor('#173956');cell.set_text_props(color='white',weight='bold',fontsize=10)
        else:cell.set_facecolor('#EEF4FA' if i%2 else 'white')
        if j==0:cell.set_text_props(ha='left')
    fig.text(.04,.12,'Frozen OCR D | 20 development pairs selected K; same saved candidate PSFs and split.',fontsize=11,color='#334155')
    fig.text(.04,.065,'Higher exact-match does not imply lower CER. Fallback retains the original blur; it is not successful deblurring.',fontsize=10,color='#475569')
    fig.subplots_adjust(left=.04,right=.97,top=.82,bottom=.12)
    fig.savefig(out/'presentation_results_en.png',dpi=220,facecolor='white');fig.savefig(out/'presentation_results_en.svg',facecolor='white');plt.close(fig)


def correction_analysis(summary,new_old,edits,out,K):
    out=Path(out);selection=read_json(out/'selection.json');main=summary[summary.split=='adaptation_holdout'].set_index('method')
    b=main.loc['Blur D'];w=main.loc['Wiener: corrected K'];fallback=main.loc['Corrected K + reliability fallback']
    lines=['校园估计核Wiener：有限K选择修正','',
        '旧选择以带回退输出为依据，开发20张全回退，各K输出等于Blur，因此旧K=.1只是平局规则结果。',
        f'本次改用开发组强制恢复：选择K={K}，依据{selection["tie_break_used"]}。未重新估核、改阈值、OCR、split、padding或量化。','',
        '开发组完整比较：']
    for r in selection['development_results']:lines.append(f"K={r['K']}: {r['correct']}/20, accuracy={r['accuracy_percent']:.2f}%, CER={r['corpus_cer']:.4f}, empty={r['normal_empty_count']}, repaired/damaged vs Blur={r['repaired_vs_Blur']}/{r['damaged_vs_Blur']}")
    lines+=['',f'开发Blur为{selection["development_Blur"]["correct"]}/20。全部候选是否低于Blur：{selection["all_candidates_worse_than_Blur"]}。同正确数候选为{selection["same_correct_Ks"]}，正确数及CER仍同分候选为{selection["same_correct_and_CER_Ks"]}。',
        f'41对：修正Wiener {int(w.correct)}/41 ({w.accuracy_percent:.2f}%)，Blur {int(b.correct)}/41 ({b.accuracy_percent:.2f}%)，变化{w.accuracy_percent-b.accuracy_percent:+.2f}个百分点；相对Blur修复{int(w.repaired_vs_Blur)}、损坏{int(w.damaged_vs_Blur)}。',
        f'新K相对旧K修复/损坏：{int(new_old[new_old.split=="adaptation_holdout"].iloc[0].repaired)}/{int(new_old[new_old.split=="adaptation_holdout"].iloc[0].damaged)}。相同K时结果完全复用，不重复恢复和OCR。',
        f'完整回退方案 {int(fallback.correct)}/41，回退{int(fallback.fallback_count)}/41 ({fallback.fallback_percent:.2f}%)。原阈值仍造成大范围回退。','']
    if w.accuracy_percent>b.accuracy_percent and w.corpus_cer>b.corpus_cer:
        total_delta=int(edits.edit_distance_delta.sum())
        lines += [f'准确率上升但CER从{b.corpus_cer:.4f}变为{w.corpus_cer:.4f}。总编辑距离净增加{total_delta}，分母为{int(w.total_gt_characters)}个GT字符。完全正确变多，并未抵消其他错误串的字符损失。',
                  '成为完整正确的样本：']
        for r in edits[edits.became_exact].itertuples():lines.append(f'{r.sample_id}: GT={r.ground_truth}, {r.control_prediction or "<EMPTY>"} -> {r.corrected_prediction or "<EMPTY>"}; edits {r.control_edit_distance}->{r.corrected_edit_distance}')
        lines+=['仍错误且字符错误增多的样本（按增量排序）：']
        for r in edits[edits.still_wrong_more_character_errors].sort_values(['edit_distance_delta','sample_id'],ascending=[False,True]).itertuples():lines.append(f'{r.sample_id}: GT={r.ground_truth}, {r.control_prediction or "<EMPTY>"} -> {r.corrected_prediction or "<EMPTY>"}; edits {r.control_edit_distance}->{r.corrected_edit_distance}')
    lines+=['','分组结果：']
    for s in ['development','adaptation_holdout','all_61']:
        f=summary[summary.split==s];lines.append(s+': '+ '; '.join(f'{r.method} {int(r.correct)}/{r.N}, CER={r.corpus_cer:.4f}, empty={r.normal_empty_count}, fallback={r.fallback_count}' for r in f.itertuples()))
    lines+=['','本轮修正了选择依据，但若仍选K=.1，就没有创造新的OCR收益。候选范围有限且各K开发准确率均低于Blur，不代表找到普遍最优K。',
        '可保留为固定的集成实验候选，但不建议自动设为默认恢复：回退覆盖很高，强制恢复的CER/开发表现与留出exact-match并不一致。本轮不启动artifacts集成。',
        '41对此前已查看，本轮是修正选择流程后的探索性分析，不是独立或从未查看的测试。全61对包含20个选择样本，不作为主泛化结论。',
        '本分析只描述保存的预测与编辑距离，不推断新的图像层面因果。历史目录和旧notebook均保持不变。到此结束，不再调K、阈值、估计器或OCR，不换模型、不训练。']
    report='\n'.join(lines);(out/'analysis_zh.txt').write_text(report,encoding='utf-8');return report
