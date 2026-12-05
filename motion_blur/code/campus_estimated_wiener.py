"""Single-candidate cepstral motion PSF + unchanged native-size Wiener. No reference/GT estimator input."""
from pathlib import Path
from datetime import datetime,timezone
import json,re,time,shutil,hashlib,inspect
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import d_wiener as shared
from svhn_input_processing import resize_then_prepare
base=shared.base

ESTIMATOR={"name":"single-negative-peak 2D real cepstrum","implementation":"cepstral_single_candidate_v1",
    "max_estimation_side":512,"min_native_length":3.,"max_native_length":128.,"max_estimation_radius":64.,
    "max_radius_fraction_short_side":.25,"min_estimation_radius":3.,"relative_spectrum_floor":1e-6,
    "min_gray_std":.01,"min_peak_robust_z":6.,"min_peak_ratio":1.25,"competitor_exclusion_radius":2.5,
    "boundary_margin":.5,"preparation":"RGB2GRAY [0,1]; optional AREA resize; subtract mean; separable Hann window for estimation only",
    "angle":"degrees counterclockwise from +x, image y downward; atan2(-dy,dx) mod180; matches OpenCV positive rotation",
    "length":"distance from cepstrum origin to negative peak, mapped by actual x/y resize scales; nominal continuous path length in native pixels",
    "PSF":"centered uniform continuous line length L, 64 midpoint samples/native pixel, nearest pixel accumulation, centrosymmetrize, normalize",
    "PSF_samples_per_pixel":64,"fallback":"if unreliable only: byte-copy original blur PNG; never depend on OCR/GT",
    "reliability":"heuristic robust-z and peak/competitor ratio, not calibrated probability; centrosymmetry is not independent evidence",
    "candidate_count":1,"estimator_parameter_search":False,"Reference_used":False,"GT_used":False}
METHODS={"pure":"Estimated-kernel Wiener (forced candidate)","fallback":"Estimated-kernel Wiener + reliability fallback"}
K_ORDER=[.01,.003,.03,.1]
SOURCES=[{"title":"Heflin et al., Single Image Deblurring for a Real-Time Face Recognition System, IECON2010, Section II-A/C",
          "url":"https://www.wjscheirer.com/papers/wjs_iecon2010_deblurring.pdf",
          "use":"2D cepstrum negative peaks at blur extent. This is our single-candidate baseline, NOT their full multi-candidate/recognition-selection algorithm."},
         {"title":"Ji and Liu, Motion Blur Identification from Image Gradients, CVPR2008, Section2.2/2.3",
          "url":"https://iacl.ece.jhu.edu/proceedings/cvpr2008/papers/197.pdf",
          "use":"Limits of uniform linear motion and cepstral identification under noise/nonuniform motion; their gradient-Radon method is not implemented."},
         {"title":"OpenCV Motion Deblur Filter tutorial",
          "url":"https://docs.opencv.org/4.13.0/d1/dfd/tutorial_motion_deblur_filter.html",
          "use":"Linear PSF length/direction model; tutorial manually chosen parameters are NOT an automatic estimator and are not copied."}]

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def line_psf(length,angle,config=ESTIMATOR):
    if not np.isfinite(length) or length<=0 or not np.isfinite(angle):raise ValueError('Invalid line PSF parameters')
    radius=int(np.ceil(length/2))+1;size=2*radius+1
    n=max(128,int(np.ceil(length*config['PSF_samples_per_pixel'])))
    t=((np.arange(n)+.5)/n-.5)*length;theta=np.deg2rad(angle)
    x=np.rint(radius+t*np.cos(theta)).astype(int);y=np.rint(radius-t*np.sin(theta)).astype(int)
    psf=np.zeros((size,size),np.float64);np.add.at(psf,(y,x),1)
    psf=(psf+psf[::-1,::-1])/2;psf/=psf.sum()
    if not np.isfinite(psf).all() or (psf<0).any() or not np.isclose(psf.sum(),1):raise ValueError('Invalid normalized PSF')
    return psf

def native_vector(dx,dy,sx,sy):
    x=dx/sx;y=dy/sy
    return float(np.hypot(x,y)),float(np.degrees(np.arctan2(-y,x))%180)

def cepstral_candidate(cepstrum,sx,sy,gray_std,config):
    h,w=cepstrum.shape;yy,xx=np.indices((h,w));dx=xx-w//2;dy=yy-h//2
    radius=np.hypot(dx,dy);native_radius=np.hypot(dx/sx,dy/sy)
    limit=min(config['max_estimation_radius'],config['max_radius_fraction_short_side']*min(h,w))
    mask=(radius>=config['min_estimation_radius'])&(radius<=limit)&(native_radius>=config['min_native_length'])&(native_radius<=config['max_native_length'])
    # One half-plane excludes the mathematically redundant antipodal peak.
    half=mask&((dx>0)|((dx==0)&(dy>0)))
    record={'estimation_status':'unreliable','candidate_available':False,'reason':'search_annulus_empty',
            'length_native_px':None,'angle_deg':None,'peak_robust_z':None,'peak_ratio':None,'gray_std':float(gray_std)}
    if not half.any():return record
    vals=cepstrum[mask];median=float(np.median(vals));mad=float(np.median(np.abs(vals-median)))
    strength=median-cepstrum
    peak_index=np.argmax(np.where(half,strength,-np.inf));py,px=np.unravel_index(peak_index,(h,w))
    vx=float(dx[py,px]);vy=float(dy[py,px]);peak=float(strength[py,px])
    distance=np.hypot(dx-vx,dy-vy);opposite=np.hypot(dx+vx,dy+vy)
    other=half&(distance>config['competitor_exclusion_radius'])&(opposite>config['competitor_exclusion_radius'])
    second=max(0.,float(np.max(strength[other]))) if other.any() else 0.
    z=peak/max(1.4826*mad,1e-12);ratio=max(0.,peak)/max(second,1e-12)
    length,angle=native_vector(vx,vy,sx,sy);rad=float(radius[py,px]);reasons=[]
    if gray_std<config['min_gray_std']:reasons.append('low_contrast')
    if cepstrum[py,px]>=0 or z<config['min_peak_robust_z']:reasons.append('weak_negative_peak')
    if ratio<config['min_peak_ratio']:reasons.append('ambiguous_competing_peak')
    margin=config['boundary_margin']
    if rad<=config['min_estimation_radius']+margin or rad>=limit-margin or length>=config['max_native_length']-margin:
        reasons.append('peak_at_search_boundary')
    record.update(estimation_status='unreliable' if reasons else 'ok',candidate_available=True,reason=';'.join(reasons),
        length_native_px=length,angle_deg=angle,peak_robust_z=float(z),peak_ratio=float(ratio),
        peak_dx=vx,peak_dy=vy,peak_radius_estimation_px=rad,cepstrum_peak=float(cepstrum[py,px]),
        annulus_median=median,annulus_mad=mad,search_radius_limit=float(limit))
    return record

def estimate_kernel(blur_rgb,config):
    """Only blurred pixels and frozen config. No labels, IDs, reference or OCR results."""
    if blur_rgb.dtype!=np.uint8 or blur_rgb.ndim!=3 or blur_rgb.shape[2]!=3:raise ValueError('Expected RGB uint8')
    h,w=blur_rgb.shape[:2]
    if min(h,w)<2:raise ValueError('Cannot form cepstrum of degenerate image')
    scale=min(1.,config['max_estimation_side']/max(h,w));nw=max(2,round(w*scale));nh=max(2,round(h*scale))
    small=cv2.resize(blur_rgb,(nw,nh),interpolation=cv2.INTER_AREA) if (nh,nw)!=(h,w) else blur_rgb
    gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY).astype(np.float64)/255
    std=float(gray.std());centered=gray-gray.mean();window=np.hanning(nh)[:,None]*np.hanning(nw)[None,:]
    spectrum=np.abs(np.fft.fft2(centered*window));floor=max(float(spectrum.max())*config['relative_spectrum_floor'],1e-12)
    cep=np.fft.fftshift(np.fft.ifft2(np.log(np.maximum(spectrum,floor))).real)
    if not np.isfinite(cep).all():raise RuntimeError('Nonfinite cepstrum')
    result=cepstral_candidate(cep,nw/w,nh/h,std,config)
    result.update(native_width=w,native_height=h,estimation_width=nw,estimation_height=nh,scale_x=nw/w,scale_y=nh/h)
    psf=line_psf(result['length_native_px'],result['angle_deg'],config) if result['candidate_available'] else None
    return result,psf,cep

def psf_moments(psf):
    p=np.asarray(psf,float);p=p/p.sum();y,x=np.indices(p.shape);x=x-(p*x).sum();y=y-(p*y).sum()
    cov=np.array([[(p*x*x).sum(),(p*x*y).sum()],[(p*x*y).sum(),(p*y*y).sum()]])
    vals,vecs=np.linalg.eigh(cov);v=vecs[:,-1]
    return {'moment_angle_deg':float(np.degrees(np.arctan2(-v[1],v[0]))%180),
            'moment_box_equivalent_length':float(np.sqrt(12*max(vals[-1],0)+1))}

def angle_error(a,b):return float(abs((a-b+90)%180-90))

def psf_l1(a,b):
    h=max(a.shape[0],b.shape[0]);w=max(a.shape[1],b.shape[1]);aa=np.zeros((h,w));bb=aa.copy()
    for target,source in [(aa,a),(bb,b)]:
        y=(h-source.shape[0])//2;x=(w-source.shape[1])//2;target[y:y+source.shape[0],x:x+source.shape[1]]=source
    return float(np.abs(aa-bb).sum())

def validate_and_split(campus_root,cnn_run,wiener_run,out,split_text):
    out=Path(out);pairs=base.read_csv(Path(campus_root)/'pairs.csv')
    if len(pairs)!=61 or pairs.pair_id.nunique()!=61 or not pairs.ground_truth.str.fullmatch('[0-9]+').all():raise ValueError('Require61 unique pairs/digit string labels')
    # Current metadata has no verified building groups and no repeated plate/source IDs.
    # New evidence must be explicitly grouped, not silently split across groups.
    if not pairs.location_id.str.startswith('unverified_').all():raise ValueError('Verified/new location metadata found; supply reviewed grouping before running')
    for field in ['ground_truth','reference_source_drive_id','blur_source_drive_id']:
        if pairs[field].ne('').any() and pairs.loc[pairs[field].ne(''),field].duplicated().any():
            raise ValueError(f'Repeated {field}: review same-door/source grouping before splitting; no independent-pair claim')
    from io import StringIO
    planned=pd.read_csv(StringIO(split_text),dtype=str,keep_default_na=False)
    if set(planned.sample_id)!=set(pairs.pair_id) or planned.split.value_counts().to_dict()!={'adaptation_holdout':41,'development':20}:raise ValueError('Frozen20/41 split differs')
    split_path=out/'split.csv'
    if split_path.is_file():
        if not base.read_csv(split_path).equals(planned):raise ValueError('Existing split differs; never silently re-split')
    else:planned.to_csv(split_path,index=False)
    base.write_json(out/'split_policy.json',{'seed':253,'unit':'pair_id','created_before_estimator_design_UTC':'2026-11-26T23:07:07Z',
        'location_fields':'all61 unverified; no duplicated GT/source IDs in supplied pairs',
        'limitation':'same documented door/source must be grouped; cannot guarantee different pairs are different buildings',
        'development':20,'adaptation_holdout':41,'independent_test':False,'OCR_outcome_used':False})
    native=base.read_csv(Path(wiener_run)/'input_manifest.csv');native=native[native.dataset=='campus']
    cnn_inputs=base.read_csv(Path(cnn_run)/'data_manifest.csv');cnn_inputs=cnn_inputs[cnn_inputs.dataset=='campus']
    cnn_predictions=base.read_csv(Path(cnn_run)/'predictions.csv');cnn_predictions=cnn_predictions[cnn_predictions.dataset=='campus']
    if len(native)!=122 or len(cnn_inputs)!=61 or len(cnn_predictions)!=61:raise ValueError('Previous campus cohorts incomplete')
    inputs=[];errors=[]
    for row in pairs.to_dict('records'):
        for condition in ['reference','blur']:
            try:
                path=shared.resolve_file(campus_root,row[condition+'_path']);rgb=base.rgb(path);sha=base.sha256(path)
                old=native[(native.sample_id==row['pair_id'])&(native.condition==condition)]
                if len(old)!=1:raise ValueError('Old input pairing differs')
                old=old.iloc[0]
                if old.ground_truth!=row['ground_truth'] or old.input_sha256!=sha:raise ValueError('Actual input/GT differs from fixed previous experiment')
                if condition=='blur':
                    prior=cnn_inputs.set_index('sample_id').loc[row['pair_id']]
                    if prior.input_sha256!=sha or prior.ground_truth!=row['ground_truth']:raise ValueError('CNN source differs')
                inputs.append({'dataset':'campus','sample_id':row['pair_id'],'pair_id':row['pair_id'],'ground_truth':row['ground_truth'],
                    'condition':condition,'image_path':str(path),'input_sha256':sha,'width':rgb.shape[1],'height':rgb.shape[0],
                    'data_kind':'phone-captured real motion blur ROI v2','kernel_size':0})
            except Exception as e:errors.append({'sample_id':row['pair_id'],'condition':condition,'error':str(e)})
    pd.DataFrame(errors,columns=['sample_id','condition','error']).to_csv(out/'input_errors.csv',index=False)
    if errors:raise RuntimeError('Invalid inputs; see input_errors.csv. No exclusions')
    inputs=pd.DataFrame(inputs).merge(planned,on='sample_id',validate='many_to_one');inputs.to_csv(out/'input_manifest.csv',index=False)
    inputs[inputs.duplicated(['condition','input_sha256'],False)].to_csv(out/'duplicate_content.csv',index=False)
    pairs.to_csv(out/'source_pairs.csv',index=False)
    for src,name in [(Path(cnn_run)/'config.json','source_CNN_config.json'),(Path(wiener_run)/'config.json','source_D_Wiener_config.json')]:shutil.copy2(src,out/name)
    return inputs,planned

def estimator_checks(strength_dir,wiener_run,out,config):
    out=Path(out);folder=out/'checks';folder.mkdir(exist_ok=True)
    # Geometric mechanics use artificial cepstra, not campus data or true PSFs fed to estimator.
    cep=np.zeros((128,128));cep[64-4,64+12]=-.5;cep[64+4,64-12]=-.5
    record=cepstral_candidate(cep,.5,.5,.2,config)
    assert abs(record['length_native_px']-2*np.hypot(12,4))<1e-10
    assert angle_error(record['angle_deg'],np.degrees(np.arctan2(4,12)))<1e-10
    p=line_psf(21,30,config);mom=psf_moments(p)
    assert angle_error(mom['moment_angle_deg'],30)<2 and np.allclose(p,p[::-1,::-1])
    delta=np.zeros((3,3));delta[1,1]=1;x=np.random.default_rng(253).random((37,49,3))
    assert np.max(np.abs(shared.wiener_float(x,delta,.01)-x/1.01))<1e-12
    asymmetric=np.array([[0,.1,0],[0,.6,.3],[0,0,0]])
    xp=cv2.copyMakeBorder(x,32,32,32,32,cv2.BORDER_REFLECT_101)
    yy=np.fft.ifft2(np.fft.fft2(xp,axes=(0,1))*shared.correlation_otf(asymmetric,xp.shape[:2])[...,None],axes=(0,1)).real[32:69,32:81]
    assert np.max(np.abs(yy-cv2.filter2D(x,-1,asymmetric,borderType=cv2.BORDER_REFLECT_101)))<1e-12
    split=base.read_csv(Path(wiener_run)/'split.csv');ids=sorted(split[split.split=='K_selection'].sample_id)[:5]
    manifest=base.read_csv(Path(strength_dir)/'manifest.csv').set_index('sample_id');records=[]
    for k in [3,5,9]:
        true_psf=np.load(Path(wiener_run)/'actual_kernels'/f'kernel_{k}.npy',allow_pickle=False)
        truth=psf_moments(true_psf)
        for sid in ids:
            image=base.rgb(shared.resolve_file(strength_dir,manifest.loc[sid,f'blur{k}_path']))
            est,psf,cep=estimate_kernel(image,config)  # NO true kernel/reference/GT argument
            row={'sample_id':sid,'synthetic_kernel_size':k,**est,**truth,'nominal_true_angle':18.,'true_kernel_sha256':base.sha256(Path(wiener_run)/'actual_kernels'/f'kernel_{k}.npy')}
            if psf is not None:row.update(angle_error_deg=angle_error(est['angle_deg'],truth['moment_angle_deg']),
                length_error_vs_moment=abs(est['length_native_px']-truth['moment_box_equivalent_length']),PSF_L1=psf_l1(psf,true_psf))
            records.append(row)
            fig,axes=plt.subplots(1,3,figsize=(9,3))
            axes[0].imshow(image);axes[0].set_title(f'Fixed SVHN dev {sid} / k{k}')
            axes[1].imshow(true_psf,cmap='magma');axes[1].set_title('Saved true PSF: diagnostic only')
            if psf is not None:axes[2].imshow(psf,cmap='magma')
            axes[2].set_title(f"Estimated {est['estimation_status']}\nL={est['length_native_px']} angle={est['angle_deg']}",fontsize=8)
            for ax in axes:ax.axis('off')
            fig.tight_layout();fig.savefig(folder/f'svhn_{sid}_k{k}.png',dpi=120);plt.close(fig)
    table=pd.DataFrame(records);table.to_csv(folder/'SVHN_estimator_errors.csv',index=False)
    base.write_json(folder/'implementation_checks.json',{'mechanics':'passed','scaling_vector_check':record,
        'unit_impulse_Wiener':'passed; amplitude1/(1+K)','correlation_direction':'asymmetric forward check passed',
        'SVHN_samples':ids,'SVHN_estimates':15,'accuracy_required_to_pass':False,
        'interpretation':'angle/length/PSF errors measure estimator capability; no fit/tuning against saved true kernels'})
    return table


class CampusRunner:
    def __init__(self,out,env,signature):
        self.out=Path(out);self.env=env;self.signature=signature
        self.ocr=shared.ExperimentRunner(out,env)
        for sub in ['estimates','restored','figures/cases','tables']:(self.out/sub).mkdir(parents=True,exist_ok=True)

    def estimate(self,inputs):
        records=[]
        for r in inputs.sort_values('sample_id').to_dict('records'):
            sid=r['sample_id'];folder=self.out/'estimates'/sid;folder.mkdir(exist_ok=True)
            binding=base.fingerprint({'input':r['input_sha256'],'estimator':ESTIMATOR,'implementation':self.signature,
                'cv2':cv2.__version__,'numpy':np.__version__})
            path=folder/'estimate.json';record=None
            if path.is_file():
                saved=read_json(path)
                if saved['binding']!=binding:raise RuntimeError('Estimator cache changed; use a new run, never retune existing holdout')
                if saved['estimation_status']!='error' and (not saved['candidate_available'] or base.sha256(saved['psf_path'])==saved['psf_sha256']):record=saved
            if record is None:
                for attempt in [1,2]:
                    try:
                        if base.sha256(r['image_path'])!=r['input_sha256']:raise RuntimeError('Blur changed after manifest validation')
                        start=time.perf_counter();est,psf,cep=estimate_kernel(base.rgb(r['image_path']),ESTIMATOR)
                        record={**r,**est,'binding':binding,'estimation_seconds':time.perf_counter()-start,'psf_path':'','psf_sha256':'','error':''}
                        if psf is not None:
                            np.save(folder/'psf.npy',psf);np.savetxt(folder/'psf.csv',psf,delimiter=',')
                            record.update(psf_path=str(folder/'psf.npy'),psf_sha256=base.sha256(folder/'psf.npy'))
                        np.save(folder/'cepstrum.npy',cep)
                        base.write_json(path,record);break
                    except Exception as exc:
                        self.ocr.error(r,'kernel_estimation',attempt,exc)
                        record={**r,'binding':binding,'estimation_status':'error','candidate_available':False,
                            'reason':'program_exception','error':str(exc),'estimation_seconds':0.,'psf_path':'','psf_sha256':''}
                if record['estimation_status']=='error':base.write_json(path,record)
            records.append(record)
        return pd.DataFrame(records)

    def restore(self,estimates,K,mode,tag):
        assert mode in METHODS
        folder=self.out/'restored'/tag/mode;folder.mkdir(parents=True,exist_ok=True);rows=[]
        for r in estimates.sort_values('sample_id').to_dict('records'):
            target=folder/(r['sample_id']+'.png');cache=target.with_suffix('.json')
            fallback=mode=='fallback' and r['estimation_status']=='unreliable'
            row={**r,'method':METHODS[mode],'K':K,'fallback':fallback,'restoration_applied':False,
                 'blur_image_path':r['image_path'],'image_path':str(target),'restoration_status':'error',
                 'restoration_error':'','restoration_seconds':0.,'new_restoration_seconds':0.,'restoration_cache_hit':False}
            binding=base.fingerprint({'estimate':r['binding'],'psf':r['psf_sha256'],'K':K,'mode':mode,
                                      'restoration':shared.RESTORATION,'implementation':self.signature})
            row['restoration_binding']=binding
            if r['estimation_status']=='error':
                row['restoration_error']='Estimation program error: '+r['error'];rows.append(row);continue
            if not fallback and not r['candidate_available']:
                row.update(restoration_status='estimation_unavailable',restoration_error='No admissible candidate; not an OCR error')
                rows.append(row);continue
            for attempt in [1,2]:
                try:
                    if base.sha256(r['image_path'])!=r['input_sha256']:raise RuntimeError('Source blur changed')
                    if cache.is_file():
                        saved=read_json(cache)
                        if saved['restoration_binding']!=binding:raise RuntimeError('Restoration cache binding changed')
                        if target.is_file() and base.sha256(target)==saved['input_sha256']:
                            row.update(saved);row.update(restoration_cache_hit=True,new_restoration_seconds=0.);break
                    start=time.perf_counter()
                    if fallback:shutil.copy2(r['image_path'],target)
                    else:
                        psf=np.load(r['psf_path'],allow_pickle=False)
                        array=shared.wiener_png_array(base.rgb(r['image_path']),psf,K)
                        if array.shape!=(int(r['height']),int(r['width']),3):raise RuntimeError('Restoration size differs')
                        Image.fromarray(array).save(target)
                    elapsed=time.perf_counter()-start
                    row.update(restoration_status='ok',input_sha256=base.sha256(target),restoration_applied=not fallback,
                        restoration_seconds=elapsed,new_restoration_seconds=elapsed)
                    base.write_json(cache,row);break
                except Exception as exc:
                    self.ocr.error(r,'restoration',attempt,exc);row.update(restoration_status='error',restoration_error=str(exc))
            rows.append(row)
        result=pd.DataFrame(rows);result.to_csv(folder/'manifest.csv',index=False);return result

    def run(self,estimates,K,tag):
        results={}
        for mode in METHODS:
            restored=self.restore(estimates,K,mode,tag)
            pred=self.ocr.predict(restored,f'OCR/{tag}/{mode}',shared.D_PROTOCOL)
            # An unavailable estimator candidate is distinct from program/OCR exceptions.
            unavailable=pred.restoration_status.eq('estimation_unavailable')
            pred.loc[unavailable,'status']='estimation_unavailable'
            pred.to_csv(self.out/f'OCR/{tag}/{mode}/predictions.csv',index=False)
            results[mode]=pred
        return results


def selection_stage(runner,blur,split,out,config_binding):
    out=Path(out);ids=set(split[split.split=='development'].sample_id)
    dev=blur[blur.sample_id.isin(ids)];assert len(dev)==20 and set(dev.sample_id)==ids
    estimates=runner.estimate(dev);estimates.to_csv(out/'development_estimates.csv',index=False)
    if estimates.estimation_status.eq('error').any():raise RuntimeError('Resolve development execution errors before K selection')
    # Fixed five are execution/visual checks only, then reused at K=.01.
    smoke=estimates.sort_values('sample_id').head(5)
    runner.run(smoke,.01,'dev_K0.01')
    smoke_figures(smoke,out)
    frozen_path=out/'frozen_K.json';candidates=[];all_predictions=[];by_K={}
    # Resume never changes K after holdout. The same development candidates may be read from bound caches.
    for K in K_ORDER:
        results=runner.run(estimates,K,f'dev_K{K:g}');by_K[K]=results
        for mode,frame in results.items():
            candidates.append({'K':K,'mode':mode,'selection_objective':mode=='fallback',**measure(frame)})
            all_predictions.append(frame.assign(mode=mode))
        print('Development K',K,measure(results['fallback']),flush=True)
    comparison=pd.DataFrame(candidates);comparison.to_csv(out/'K_comparison.csv',index=False)
    pd.concat(all_predictions,ignore_index=True).to_csv(out/'K_candidate_predictions.csv',index=False)
    primary=comparison[comparison['mode']=='fallback']
    if not primary.complete.all():raise RuntimeError('Incomplete development execution; do not freeze K or run holdout')
    selected=primary.sort_values(['correct','corpus_cer','K'],ascending=[False,True,False]).iloc[0]
    K=float(selected.K)
    frozen={'K':K,'selection_method':METHODS['fallback'],'tie_break':'correct desc, corpus CER asc, K desc',
        'config_binding':config_binding,'split_sha256':base.sha256(out/'split.csv'),
        'estimator':ESTIMATOR,'candidates':K_ORDER,'selection_N':20,'holdout_N':41,
        'pure_candidate_uses_same_K':True,'frozen_utc':datetime.now(timezone.utc).isoformat()}
    if frozen_path.is_file():
        old=read_json(frozen_path)
        for key in ['K','config_binding','split_sha256','estimator']:
            if old[key]!=frozen[key]:raise RuntimeError('Frozen choice changed; holdout cannot be used to revise the experiment')
    else:base.write_json(frozen_path,frozen)
    return K,estimates,by_K[K]


def holdout_stage(runner,blur,split,out,config_binding):
    out=Path(out);frozen=read_json(out/'frozen_K.json')
    assert frozen['config_binding']==config_binding and frozen['split_sha256']==base.sha256(out/'split.csv')
    started=out/'holdout_started.json';binding=base.sha256(out/'frozen_K.json')
    if started.is_file():assert read_json(started)['frozen_sha256']==binding
    else:base.write_json(started,{'frozen_sha256':binding,'started_utc':datetime.now(timezone.utc).isoformat(),
        'rule':'one frozen evaluation; interrupted execution resumes identical bound caches only'})
    ids=set(split[split.split=='adaptation_holdout'].sample_id);rows=blur[blur.sample_id.isin(ids)]
    assert len(rows)==41 and set(rows.sample_id)==ids
    estimates=runner.estimate(rows);estimates.to_csv(out/'holdout_estimates.csv',index=False)
    results=runner.run(estimates,float(frozen['K']),'holdout')
    return estimates,results


def measure(frame):
    result=shared.metrics(frame)
    result['estimation_unavailable']=int(frame.status.eq('estimation_unavailable').sum())
    result['execution_errors']=int(frame.status.eq('error').sum())
    result['fallback_count']=int(frame.get('fallback',pd.Series(False,index=frame.index)).eq(True).sum())
    result['estimation_reliable_count']=int(frame.get('estimation_status',pd.Series('',index=frame.index)).eq('ok').sum())
    for field in ['estimation_seconds','restoration_seconds','ocr_seconds','new_ocr_seconds','new_restoration_seconds']:
        result[field]=float(pd.to_numeric(frame[field],errors='coerce').fillna(0).sum()) if field in frame else 0.
    return result


def comparators(inputs,cnn_run,wiener_run,runner,out):
    out=Path(out);results={};audits=[]
    oldD=base.read_csv(Path(wiener_run)/'baseline_predictions.csv');oldCNN=base.read_csv(Path(cnn_run)/'predictions.csv')
    for method,condition,root in [('Reference','reference',Path(wiener_run)),('Blur','blur',Path(wiener_run)),('DeepDeblur','blur',Path(cnn_run))]:
        source=inputs[inputs.condition==condition].copy()
        old=(oldCNN[oldCNN.dataset=='campus'] if method=='DeepDeblur' else
             oldD[(oldD.dataset=='campus')&(oldD.evaluation==f'campus_{condition}_D')]).copy()
        if len(old)!=61 or old.sample_id.nunique()!=61 or set(old.sample_id)!=set(source.sample_id):raise ValueError('Comparator IDs differ')
        previous=old.set_index('sample_id');rows=[];issues=[];config=read_json(root/'config.json')
        same=shared.normalized_environment(config['environment'])==shared.normalized_environment(runner.env)
        for r in source.to_dict('records'):
            p=previous.loc[r['sample_id']]
            if p.ground_truth!=r['ground_truth']:raise ValueError('Comparator labels differ')
            if method=='DeepDeblur':
                if p.source_sha256!=r['input_sha256']:raise ValueError('CNN restored a different blur')
                image=shared.resolve_file(root,p.image_path)
                if not image.is_file() or base.sha256(image)!=p.input_sha256:raise ValueError('Existing CNN output missing/changed; do not rerun/change model')
                r.update(image_path=str(image),input_sha256=p.input_sha256)
            if p.input_sha256!=r['input_sha256']:raise ValueError('Historical comparator input changed')
            reusable=same and config.get('ocr')==shared.D_PROTOCOL and p.protocol==shared.PROTOCOL_NAME and p.status=='ok'
            reason=[]
            try:
                prepared=shared.resolve_file(root,p.ocr_input_path)
                with Image.open(prepared) as im:
                    im.load();a=np.array(im);assert im.mode=='L'
                expected=resize_then_prepare(base.rgb(r['image_path']),shared.D_PROTOCOL)
                if not np.array_equal(a,expected):reusable=False;reason.append('saved OCR pixels differ')
                if p.normalized_prediction!=re.sub(r'\s+','',p.raw_prediction):reusable=False;reason.append('normalization differs')
            except Exception as exc:reusable=False;reason.append(str(exc))
            issues.append(not reusable);audits.append({'method':method,'sample_id':r['sample_id'],'same_environment':same,
                'reusable':reusable,'issues':';'.join(reason)})
            rows.append(r)
        table=pd.DataFrame(rows)
        # Reuse a complete compatible cohort; otherwise uniformly rerun OCR on saved images only.
        result=runner.ocr.predict(table,f'comparators/{method}',shared.D_PROTOCOL,old if not any(issues) else None,root)
        results[method]=result.assign(method=method)
    pd.DataFrame(audits).to_csv(out/'comparator_reuse_audit.csv',index=False)
    pd.concat(results.values(),ignore_index=True).to_csv(out/'comparator_predictions.csv',index=False)
    return results


def smoke_figures(estimates,out):
    folder=Path(out)/'figures/development_smoke';folder.mkdir(exist_ok=True)
    for r in estimates.to_dict('records'):
        sid=r['sample_id'];fig,axes=plt.subplots(1,3,figsize=(12,4))
        axes[0].imshow(base.rgb(r['image_path']));axes[0].set_title('Development native Blur')
        if r.get('psf_path'):axes[1].imshow(np.load(r['psf_path']),cmap='magma')
        axes[1].set_title(f"{r['estimation_status']}\nL={r.get('length_native_px')}, angle={r.get('angle_deg')}",fontsize=8)
        path=Path(out)/'restored/dev_K0.01/pure'/f'{sid}.png'
        if path.is_file():axes[2].imshow(base.rgb(path))
        axes[2].set_title('Forced candidate / K=.01')
        for ax in axes:ax.axis('off')
        fig.suptitle(sid+'\n'+r.get('reason',''),fontsize=9);fig.tight_layout();fig.savefig(folder/f'{sid}.png',dpi=120);plt.close(fig)


def report_results(comparison,dev_results,held_results,dev_est,held_est,split,out):
    out=Path(out);frames=dict(comparison)
    for mode in METHODS:frames[METHODS[mode]]=pd.concat([dev_results[mode],held_results[mode]],ignore_index=True)
    combined=pd.concat([v.assign(method=k) for k,v in frames.items()],ignore_index=True)
    assert len(combined)==305 and not combined.duplicated(['method','sample_id']).any()
    combined.to_csv(out/'predictions.csv',index=False)
    estimates=pd.concat([dev_est,held_est],ignore_index=True);estimates.to_csv(out/'kernel_estimates.csv',index=False)
    sums=[];details=[];changes=[]
    for label,ids in [('development',set(split[split.split=='development'].sample_id)),
                      ('adaptation_holdout',set(split[split.split=='adaptation_holdout'].sample_id)),('all_61',set(split.sample_id))]:
        subset={m:f[f.sample_id.isin(ids)] for m,f in frames.items()}
        for method,f in subset.items():
            assert len(f)==len(ids) and f.sample_id.nunique()==len(ids)
            sums.append({'split':label,'method':method,**measure(f)})
        for method in [METHODS['pure'],METHODS['fallback']]:
            for control in ['Blur','DeepDeblur']:
                detail,change=shared.paired_changes(subset[control],subset[method],method+' vs '+control)
                details.append(detail.assign(split=label,method=method,control=control));changes.append({'split':label,'method':method,'control':control,**change})
    summary=pd.DataFrame(sums);paired=pd.concat(details,ignore_index=True);change=pd.DataFrame(changes)
    summary.to_csv(out/'summary.csv',index=False);paired.to_csv(out/'paired_results.csv',index=False);change.to_csv(out/'paired_changes.csv',index=False)
    summary[summary.split=='adaptation_holdout'].to_csv(out/'tables/main_holdout.csv',index=False)
    estimate_summary=estimates.groupby(['split','estimation_status'],dropna=False).size().rename('N').reset_index()
    estimate_summary.to_csv(out/'tables/estimation_status.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,4));main=summary[summary.split=='adaptation_holdout']
    labels=['Reference','Blur','DeepDeblur','Estimated\nforced','Estimated\n+ fallback']
    for ax,col,title in zip(axes,['accuracy_percent','empty_percent'],['Exact match on41 adaptation holdout (%)','Normal empty output /41 (%)']):
        bars=ax.bar(labels,main[col]);ax.set_title(title);ax.tick_params(axis='x',labelsize=8)
        for bar,(_,r) in zip(bars,main.iterrows()):
            if pd.notna(r[col]):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f"{r[col]:.1f}%",ha='center',fontsize=8)
        ax.set_ylim(0,105)
    fig.tight_layout();fig.savefig(out/'figures/holdout_accuracy_empty.png',dpi=160);plt.close(fig)
    make_cases(frames,estimates,split,out)
    report=write_analysis(summary,change,estimates,out)
    base.write_json(out/'run_status.json',{'status':'complete' if summary.complete.all() else 'incomplete',
        'unique_pairs':61,'prediction_rows':len(combined),'unresolved_execution_errors':int(combined.status.eq('error').sum()),
        'unavailable_predictions':int(combined.status.eq('estimation_unavailable').sum()),'no_campus_PSNR_SSIM':True,
        'holdout_not_independent':True,'finished_utc':datetime.now(timezone.utc).isoformat()})
    return summary,change,report


def make_cases(frames,estimates,split,out):
    out=Path(out);indexed={m:f.set_index('sample_id') for m,f in frames.items()};est=estimates.set_index('sample_id')
    fixed=base.read_csv(out/'fixed_case_ids.csv').sample_id.tolist();sets=[('fixed_random_preselected',fixed)]
    ids=set(split[split.split=='adaptation_holdout'].sample_id)
    for mode in METHODS:
        a=indexed['Blur'];b=indexed[METHODS[mode]]
        for kind in ['repaired','damaged']:
            selected=[sid for sid in sorted(ids) if a.loc[sid,'status']=='ok' and b.loc[sid,'status']=='ok' and
                      ((not a.loc[sid,'correct'] and b.loc[sid,'correct']) if kind=='repaired' else (a.loc[sid,'correct'] and not b.loc[sid,'correct']))][:2]
            sets.append((f'outcome_selected_{mode}_{kind}',selected))
    review=[]
    for category,ids in sets:
        for sid in ids:
            fig,axes=plt.subplots(1,5,figsize=(17,4))
            for ax,(method,table) in zip(axes,indexed.items()):
                r=table.loc[sid];path=Path(r.image_path)
                if r.status=='ok' and path.is_file():ax.imshow(base.rgb(path))
                pred=(r.normalized_prediction or '<EMPTY>') if r.status=='ok' else '<'+r.status+'>'
                short={'Reference':'Reference: separate photo',METHODS['pure']:'Forced candidate',METHODS['fallback']:'Reliability fallback'}.get(method,method)
                ax.set_title(short+'\nOCR: '+pred,fontsize=9);ax.axis('off')
            e=est.loc[sid];fig.suptitle(f"{category} | {sid} | GT={e.ground_truth}\nL={e.get('length_native_px')} angle={e.get('angle_deg')} | {e.estimation_status} {e.get('reason','')} | K={read_json(out/'frozen_K.json')['K']}",fontsize=9)
            fig.tight_layout();fig.savefig(out/'figures/cases'/f'{category}_{sid}.png',dpi=150);plt.close(fig)
            review.append({'category':category,'sample_id':sid,'observed_artifacts':'','stroke_changes':'','mechanism_hypothesis':'','review_notes':''})
    pd.DataFrame(review).to_csv(out/'visual_review.csv',index=False)


def write_analysis(summary,changes,estimates,out):
    out=Path(out);K=read_json(out/'frozen_K.json')['K'];lines=['# 校园实拍估计核 Wiener：本轮结果','',
        f'固定二维倒谱单候选估计器；全局 K={K}，仅按20对开发组完整回退方案的正确数、corpus CER、较大K依次选择。强制候选版本沿用同一K，没有另行选参。',
        '主结论使用41对适配参数留出组；全部61对此前参与过诊断，不是独立测试集。地点字段未验证，不能保证跨建筑独立。','']
    for cohort in ['development','adaptation_holdout','all_61']:
        lines+=['## '+cohort,'','|方法|正确/N|准确率|Corpus CER|正常空输出|回退|','|---|---:|---:|---:|---:|---:|']
        for r in summary[summary.split==cohort].itertuples():
            lines.append(f'|{r.method}|{r.correct}/{r.N}|{r.accuracy_percent:.2f}%|{r.corpus_cer:.4f}|{r.normal_empty_count}|{r.fallback_count}|')
        lines+=['']
    for r in changes[changes.split=='adaptation_holdout'].itertuples():
        lines.append(f'- 留出组 {r.method} 相对 {r.control}：修复{r.repaired}，损坏{r.damaged}；具体ID见 paired_results.csv。')
    reliable=int(estimates.estimation_status.eq('ok').sum());unreliable=int(estimates.estimation_status.eq('unreliable').sum())
    lines+=['',f'核估计规则判为可靠 {reliable}/61，不可靠 {unreliable}/61；可靠性是启发式指标，不代表真实核已验证。回退是保留原模糊PNG，不算成功去模糊。',
        '已直接观察的OCR修复/损坏与上述逐图统计一致；核估计不可靠、非匀速/空间变化手机运动、去卷积振铃均是可能限制，但没有真实校园PSF，不能据此确定因果。视觉字段未经检查留空，核对后另附实测观察。',
        '与DeepDeblur的结论依据同一41对上的配对变化，不能将41对百分比直接与历史19/61或15/61比较。',
        '三个artifacts可复用已冻结的估计器、K和可靠性回退作为可复现实验选项；是否推荐作为默认处理应依据留出组净收益及损坏样本，不能逐图依据GT选择方法。',
        '不对未配准实拍计算PSNR/SSIM。核估计与Wiener在CPU执行；CNN历史GPU计时不用于算法速度排名。没有更换估计器、OCR或深度模型，没有在留出组继续搜索。','',
        '方法来源：'+', '.join(f"[{s['title']}]({s['url']})" for s in SOURCES)]
    report='\n'.join(lines);(out/'summary.md').write_text(report,encoding='utf-8');return report
