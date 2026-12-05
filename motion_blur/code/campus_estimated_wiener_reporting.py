"""Postprocessing only: saved predictions/PNGs, no inference or parameter changes."""
def supplemental_reports(out):
    out=Path(out)
    saved=base.read_csv(out/'predictions.csv')
    predictions=pd.DataFrame([score_row(r) for r in saved.to_dict('records')])
    summary=pd.read_csv(out/'summary.csv');changes=pd.read_csv(out/'paired_changes.csv')
    estimates=base.read_csv(out/'kernel_estimates.csv');K=read_json(out/'frozen_K.json')['K']
    groups={s:set(base.read_csv(out/'split.csv').query('split == @s').sample_id) for s in ['development','adaptation_holdout']}
    groups['all_61']=set(estimates.sample_id)
    additions=[];timings=[]
    for s,ids in groups.items():
        e=estimates[estimates.sample_id.isin(ids)]
        additions.append({'split':s,'N':len(ids),'program_completed':int(e.estimation_status.ne('error').sum()),
            'reliable_count':int(e.estimation_status.eq('ok').sum()),'reliable_percent':100*e.estimation_status.eq('ok').mean(),
            'unreliable_count':int(e.estimation_status.eq('unreliable').sum()),'program_errors':int(e.estimation_status.eq('error').sum())})
        for method in METHODS.values():
            f=predictions[(predictions.method==method)&predictions.sample_id.isin(ids)]
            timings.append({'split':s,'method':method,'N':len(ids),'device':'CPU',
                **{col:float(pd.to_numeric(f[col],errors='coerce').fillna(0).sum()) for col in ['estimation_seconds','restoration_seconds','ocr_seconds']},
                'note':'recorded operation durations; cache hits retain original timings; estimates shared, not additive across methods; restoration includes file I/O/copy for fallback'})
    pd.DataFrame(additions).to_csv(out/'estimation_success_rates.csv',index=False)
    pd.DataFrame(timings).to_csv(out/'timings.csv',index=False)
    pp=[]
    for r in changes.to_dict('records'):
        r['accuracy_change_pp']=100*(r['repaired']-r['damaged'])/r['N'];pp.append(r)
    pd.DataFrame(pp).to_csv(out/'paired_changes_with_pp.csv',index=False)
    # Explicit damage cases come from development; there are no holdout pure-vs-Blur damages in this run.
    indexed={m:f.set_index('sample_id') for m,f in predictions.groupby('method',sort=False)}
    blur=indexed['Blur'];pure=indexed[METHODS['pure']]
    damaged=[sid for sid in sorted(groups['development']) if blur.loc[sid,'correct'] and not pure.loc[sid,'correct']][:2]
    reliable=sorted(estimates[estimates.estimation_status=='ok'].sample_id)[:1]
    folder=out/'figures/supplemental_cases';folder.mkdir(parents=True,exist_ok=True)
    cases=[]
    for category,ids in [('development_outcome_selected_damage',damaged),('reliability_rule_accepted',reliable)]:
        for sid in ids:
            fig,axes=plt.subplots(1,5,figsize=(17,4))
            for ax,(method,table) in zip(axes,indexed.items()):
                r=table.loc[sid]
                ax.imshow(base.rgb(r.image_path));ax.axis('off')
                title={'Reference':'Reference: separate photo',METHODS['pure']:'Forced candidate',METHODS['fallback']:'Reliability fallback'}.get(method,method)
                ax.set_title(title+'\nOCR: '+(r.normalized_prediction or '<EMPTY>'),fontsize=9)
            e=estimates.set_index('sample_id').loc[sid]
            fig.suptitle(f"{category} | {sid} | GT={e.ground_truth} | K={K}\nL={e.length_native_px} angle={e.angle_deg} | {e.estimation_status}",fontsize=9)
            fig.tight_layout();fig.savefig(folder/f'{category}_{sid}.png',dpi=150);plt.close(fig)
            cases.append({'category':category,'sample_id':sid,'observed_artifacts':'','review_notes':''})
    pd.DataFrame(cases).to_csv(out/'supplemental_visual_review.csv',index=False)
    # Table lists every correct/incorrect transition, not only displayed examples.
    transitions=[]
    for sid in sorted(blur.index):
        a=blur.loc[sid];b=pure.loc[sid]
        if a.correct!=b.correct:transitions.append({'sample_id':sid,'split':a['split'],'ground_truth':a.ground_truth,
            'Blur_prediction':a.normalized_prediction,'Wiener_prediction':b.normalized_prediction,
            'change':'repaired' if b.correct else 'damaged'})
    pd.DataFrame(transitions).to_csv(out/'all_OCR_transitions.csv',index=False)
    return pd.DataFrame(additions),pd.DataFrame(pp),pd.DataFrame(timings)

if EXECUTE_HOLDOUT and (RUN_DIR/'summary.csv').is_file():
    ESTIMATION_RATES,PAIRED_PP,TIMINGS=supplemental_reports(RUN_DIR)
    display(ESTIMATION_RATES)
    display(PAIRED_PP[PAIRED_PP.split=='adaptation_holdout'])
    print('Saved supplemental damage cases, all transitions, success rates and separate CPU timings. No inference rerun.')
