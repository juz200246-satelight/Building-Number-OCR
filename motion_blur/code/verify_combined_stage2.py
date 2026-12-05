"""Postflight audit of saved native handoff files and raw OCR; no inference calls."""
def verify_saved_stage2(out):
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    out=Path(out)
    hand=base.read_csv(out/'handoff_manifest.csv');pred=base.read_csv(out/'ocr/predictions.csv')
    source=base.read_csv(out/'input_manifest.csv');summ=base.read_csv(out/'tables/summary.csv')
    assert len(hand)==len(pred)==1741 and len(source)==560
    expected={('svhn','bypass'):499,('svhn','wiener'):499,('svhn','cnn'):499,
              ('campus','bypass'):61,('campus','wiener_forced'):61,('campus','wiener_fallback'):61,('campus','cnn'):61}
    assert hand.groupby(['dataset','branch']).size().to_dict()==expected
    assert pred.groupby(['dataset','branch']).size().to_dict()==expected
    checks=[]
    def check_native(r):
        p=Path(r['output_path']);data=p.read_bytes();digest=hashlib.sha256(data).hexdigest()
        assert digest==r['output_sha256'],str(p)
        assert p.name==r['input_filename'],str(p)
        with Image.open(BytesIO(data)) as im:
            im.load();assert im.format=='PNG' and im.mode=='RGB' and im.size==(int(r['width']),int(r['height']))
        if r['branch']!='bypass':assert p.parent==out/r['dataset']/('2_deblur_'+r['branch'])
        if r['fallback']=='True':assert digest==r['source_sha256']
        return {'dataset':r['dataset'],'sample_id':r['sample_id'],'branch':r['branch'],'check':'native PNG name/RGB/size/hash/fallback','passed':True}
    ok=hand[hand.status=='ok']
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,result in enumerate(pool.map(check_native,ok.to_dict('records')),1):
            checks.append(result)
            if i%250==0:print('Native handoff audited:',i,'/',len(ok),flush=True)
    def check_source(r):
        assert base.sha256(r['image_path'])==r['input_sha256'],'Stage 1 changed during experiment'
        return True
    with ThreadPoolExecutor(max_workers=8) as pool:assert all(pool.map(check_source,source.to_dict('records')))
    recomputed=pd.DataFrame([score_row(r) for r in pred.to_dict('records')])
    assert recomputed.status.eq('ok').equals(pred.status.eq('ok'))
    good=pred.status.eq('ok')
    assert recomputed.loc[good,'normalized_prediction'].tolist()==pred.loc[good,'normalized_prediction'].tolist()
    assert recomputed.loc[good,'edit_distance'].astype(int).tolist()==pred.loc[good,'edit_distance'].astype(int).tolist()
    for r in summ.to_dict('records'):
        sub=recomputed[(recomputed.dataset==r['dataset'])&(recomputed.branch==r['branch'])]
        if r['split']!='all':sub=sub[sub.split==r['split']]
        original=recomputed[(recomputed.dataset==r['dataset'])&(recomputed.branch=='bypass')&recomputed.sample_id.isin(sub.sample_id)].set_index('sample_id')
        check=metrics(sub)
        assert check['N']==int(r['N'])
        if check['complete']:
            for field in ['correct','normal_empty_count']:assert check[field]==int(float(r[field]))
            for field in ['accuracy_percent','corpus_cer']:assert abs(check[field]-float(r[field]))<1e-10
            sub=sub.set_index('sample_id').loc[original.index]
            repaired=int((sub.correct&~original.correct).sum());damaged=int((~sub.correct&original.correct).sum())
            assert repaired==int(float(r['repaired_vs_stage1'])) and damaged==int(float(r['damaged_vs_stage1']))
    assert base.sha256(ENV['traineddata_path'])==ENV['traineddata_sha256']
    assert base.sha256(ENV['tesseract_command'])==ENV['tesseract_binary_sha256']
    extra=base.read_csv(out/'logs/extra_upload_copies.csv')
    assert len(extra)==16 and extra.byte_identical_to_listed.eq('True').all()
    assert len(base.read_csv(out/'logs/input_issues.csv'))==0
    pd.DataFrame(checks).to_csv(out/'logs/final_file_audit.csv',index=False)
    result={'status':'passed','native_file_checks':len(checks),'unchanged_stage1_files':len(source),
        'raw_prediction_rows_recomputed':len(recomputed),'summary_rows_verified':len(summ),
        'extra_byte_identical_upload_copies_preserved':len(extra),'traineddata_and_tesseract_unchanged':True,
        'new_OCR_or_restoration_calls':0,'unresolved_predictions':int((~good).sum()),
        'all_expected_rows_retained':True}
    atomic_json(out/'verification.json',result)
    atomic_json(out/'data_sources.json',{
        'shared_combined_folder':'https://drive.google.com/drive/folders/18vjHKgipzpImBmkdNXXO-aYLbpEC4227',
        'shared_svhn_split':'https://drive.google.com/file/d/1c1QBI-WGmMxJ04cUzFOhbEZoylmjdtJi/view',
        'shared_campus_split':'https://drive.google.com/file/d/1zPKPklifxu2GyvbYofHq425cb4obqODD/view',
        'actual_shared_mount':str(out.parent.resolve()),
        'labels':'logs/label_split_mapping.csv; SVHN audited digitStruct labels, campus prior ROI v2 pairs.csv joined by pair_id',
        'filename_numbers_are_not_GT':True,'input_cohort':{'svhn':499,'campus':61},
        'extra_SVHN_upload_copies_preserved':16,'stage1_earlier_reused_inputs':['137a.png','149a.png']})
    note_en='\n\nInput audit: the SVHN directory contains 515 PNG files, including 16 extra (1) upload copies. All 16 were SHA-256 verified byte-identical to the corresponding Stage 1 log files and preserved in place. The explicit logged cohort remains 499; no missing files or sample exclusions. See logs/extra_upload_copies.csv. Final postflight audit verified all usable native PNG names, sizes, RGB modes and hashes, unchanged Stage 1 inputs, and independently recomputed metrics from raw OCR records. No new inference/OCR was performed during audit. Case categories with zero qualifying samples have no fabricated example.\n'
    note_zh='\n\n输入审计：SVHN目录实际515张PNG，其中16张带(1)后缀的额外上传副本已逐字节SHA-256核对一致，全部保留原处。实验仍使用Stage 1日志明确列出的499张，不缺样本、不改分母。最终复核了原尺寸PNG的名称、RGB模式、尺寸及哈希，并从原始预测重新计算汇总和修复/损坏；复核未增加恢复或OCR调用。\n'
    for filename,note in [('HANDOFF_EN.md',note_en),('summary_zh.md',note_zh)]:
        p=out/filename;text=p.read_text(encoding='utf-8')
        if note not in text:p.write_text(text+note,encoding='utf-8')
    return result
