# Combined Artifacts Stage 2：Motion Deblurring



本轮评估 Stage 1 Zero-DCE 之后去模糊对识别的影响。完整 Hybrid 性能须待 Stage 3 透视矫正后，对所有分支统一评估。未按 eval 成绩选择默认管线。

沿用 SVHN 100/399、校园20/41划分；这些数据此前已被检查，不是新的独立测试集。所有分支在同一实际环境下重新运行冻结OCR协议D。

SVHN已知生成核为float32 9×9/+18°，生成边界REFLECT；恢复仍是既有32px REFLECT_101 padding。K=.01沿用独立实验而未调优。gamma、噪声和非线性Zero-DCE使输入不再严格满足线性卷积，已知核结果不是性能上限。

校园从当前Stage 1重新估计一个候选核，固定K=.1及原可靠性规则。forced不因低可靠性回退；fallback分支仅按预定图像规则复制Stage 1，不能算成功去模糊。137a/149a保留Stage 1早期复用记录。

| Dataset / split | Method | Correct / N | Accuracy | Corpus CER | Empty | Repair / damage | Δ pp | Fallback |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| svhn / dev | Stage 1 / bypass | 4/100 | 4.00% | 0.9259 | 82 | 0/0 | +0.00 | 0 |
| svhn / dev | Known-kernel Wiener, K=0.01 | 1/100 | 1.00% | 0.9630 | 91 | 0/3 | -3.00 | 0 |
| svhn / dev | Pretrained DeepDeblur GOPRO_L1 | 9/100 | 9.00% | 0.8704 | 69 | 6/1 | +5.00 | 0 |
| svhn / eval | Stage 1 / bypass | 18/399 | 4.51% | 0.9414 | 327 | 0/0 | +0.00 | 0 |
| svhn / eval | Known-kernel Wiener, K=0.01 | 7/399 | 1.75% | 0.9782 | 377 | 2/13 | -2.76 | 0 |
| svhn / eval | Pretrained DeepDeblur GOPRO_L1 | 35/399 | 8.77% | 0.8530 | 255 | 23/6 | +4.26 | 0 |
| svhn / all | Stage 1 / bypass | 22/499 | 4.41% | 0.9384 | 409 | 0/0 | +0.00 | 0 |
| svhn / all | Known-kernel Wiener, K=0.01 | 8/499 | 1.60% | 0.9752 | 468 | 2/16 | -2.81 | 0 |
| svhn / all | Pretrained DeepDeblur GOPRO_L1 | 44/499 | 8.82% | 0.8565 | 324 | 29/7 | +4.41 | 0 |
| campus / dev | Stage 1 / bypass | 1/20 | 5.00% | 0.8667 | 14 | 0/0 | +0.00 | 0 |
| campus / dev | Estimated-kernel Wiener: forced candidate | 1/20 | 5.00% | 0.8800 | 14 | 0/0 | +0.00 | 0 |
| campus / dev | Estimated-kernel Wiener + reliability fallback | 1/20 | 5.00% | 0.8667 | 14 | 0/0 | +0.00 | 20 |
| campus / dev | Pretrained DeepDeblur GOPRO_L1 | 1/20 | 5.00% | 0.8800 | 16 | 0/0 | +0.00 | 0 |
| campus / eval | Stage 1 / bypass | 2/41 | 4.88% | 0.8742 | 30 | 0/0 | +0.00 | 0 |
| campus / eval | Estimated-kernel Wiener: forced candidate | 2/41 | 4.88% | 0.8805 | 29 | 0/0 | +0.00 | 0 |
| campus / eval | Estimated-kernel Wiener + reliability fallback | 2/41 | 4.88% | 0.8742 | 30 | 0/0 | +0.00 | 40 |
| campus / eval | Pretrained DeepDeblur GOPRO_L1 | 2/41 | 4.88% | 0.8616 | 28 | 0/0 | +0.00 | 0 |
| campus / all | Stage 1 / bypass | 3/61 | 4.92% | 0.8718 | 44 | 0/0 | +0.00 | 0 |
| campus / all | Estimated-kernel Wiener: forced candidate | 3/61 | 4.92% | 0.8803 | 43 | 0/0 | +0.00 | 0 |
| campus / all | Estimated-kernel Wiener + reliability fallback | 3/61 | 4.92% | 0.8718 | 44 | 0/0 | +0.00 | 60 |
| campus / all | Pretrained DeepDeblur GOPRO_L1 | 3/61 | 4.92% | 0.8675 | 44 | 0/0 | +0.00 | 0 |

修复/损坏的具体ID与预测见 tables/paired_changes.csv，结果选择案例已在图中标注。未经图像检查，不能将变化归因于具体笔画丢失、透视、噪声或过度平滑；这些只是待检查的机制假设。
没有因为效果差而更换核、K、OCR或CNN；无配准校园参考，不计算PSNR/SSIM。执行异常与正常空输出分开，异常行保留原分母。
svhn eval：Known-kernel Wiener, K=0.01 相对Stage 1净变化 -2.76 个百分点，修复2、损坏13；回退0/399。
svhn eval：Pretrained DeepDeblur GOPRO_L1 相对Stage 1净变化 +4.26 个百分点，修复23、损坏6；回退0/399。
campus eval：Estimated-kernel Wiener: forced candidate 相对Stage 1净变化 +0.00 个百分点，修复0、损坏0；回退0/41。
campus eval：Estimated-kernel Wiener + reliability fallback 相对Stage 1净变化 +0.00 个百分点，修复0、损坏0；回退40/41。
campus eval：Pretrained DeepDeblur GOPRO_L1 相对Stage 1净变化 +0.00 个百分点，修复0、损坏0；回退0/41。

输入审计：SVHN目录实际515张PNG，其中16张带(1)后缀的额外上传副本已逐字节SHA-256核对一致，全部保留原处。实验仍使用Stage 1日志明确列出的499张，不缺样本、不改分母。最终复核了原尺寸PNG的名称、RGB模式、尺寸及哈希，并从原始预测重新计算汇总和修复/损坏；复核未增加恢复或OCR调用。


## 交接目录更名

最终目录已改为 `stage2_deblur_20261202T021916_FINAL_HANDOFF`。Stage 3 请使用已同步路径的 `handoff_manifest.csv`。Drive 文件夹和文件 ID、分享链接不变。冻结配置、缓存、预测日志及 notebook 已执行输出保留原运行目录名作为历史记录；旧路径可按 `path_relocation.json` 映射到新目录。本次仅更名，不重跑恢复或 OCR，不改变成绩。

