# MMC-R3最终中文执行报告

唯一裁决：**READY_FOR_MMC_FINAL_PREDICTIVE_REWRITE**

## 1. 原0.551456是否独立复现？

是，由原重复评分、三种子SD、瞬态四链/八半链根恢复，逐项差异<1e-10；原消融单向量评分及三种子原QA另从正式后验重算至1e-8。

## 2. 0.550511的定义？

sqrt(旧32向量外层/块MCSE²+原单向量三种子评分SD²)，是工程误差代理，不是新桥采样MCSE或严格误差上界；见独立误差分解。

## 3. 原误差合成规则执行准确？

是，始终平方和开根，没有假定有利的未知协方差。旧项层级有别，名称保留工程限定；新桥接两项定义一致，独立近似及有限链块估计的局限仍保留。

## 4. 零新增拟合是否救援？

True。

| branch   | boundary   | study                          | model    | scoring_method           |   original_score |   revised_candidate_score |   revised_formal_score |   original_error_proxy |   revised_MCSE |   chain_range |   seed_range |   minimum_contribution_ESS |   maximum_chain_share |   minimum_bridge_overlap0 |   minimum_bridge_overlap1 | qualification_thresholds                                                                                                                                    | qualified   |
|:---------|:-----------|:-------------------------------|:---------|:-------------------------|-----------------:|--------------------------:|-----------------------:|-----------------------:|---------------:|--------------:|-------------:|---------------------------:|----------------------:|--------------------------:|--------------------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------|
| M2       | S1         | INN005_BAKER2021_PANARELLI2024 | ablation | EXISTING_ENDPOINT_BRIDGE |     -41.27083073 |              -41.07042561 |           -41.07042561 |             0.55051124 |     0.08714816 |    0.31993647 |   0.00355542 |              2200.30417479 |            0.32165946 |                0.01015704 |                0.01015704 | cell MCSE<=0.25;chain range<=1;seed range<=0.5;contribution ESS>=100;max chain share<=0.6;fixed point<200;root agreement<1e-7;original MCMC gates unchanged | True        |

## 5. 新增MCMC目标数？

0

## 6. 是否限制在3以内？

是；独立预算3，未转移R2旧额度；技术重启0次。

## 7. 新消融评分与MCSE？

| branch   | boundary   | study                          | model    | scoring_method           |   original_score |   revised_candidate_score |   revised_formal_score |   original_error_proxy |   revised_MCSE |   chain_range |   seed_range |   minimum_contribution_ESS |   maximum_chain_share |   minimum_bridge_overlap0 |   minimum_bridge_overlap1 | qualification_thresholds                                                                                                                                    | qualified   |
|:---------|:-----------|:-------------------------------|:---------|:-------------------------|-----------------:|--------------------------:|-----------------------:|-----------------------:|---------------:|--------------:|-------------:|---------------------------:|----------------------:|--------------------------:|--------------------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------|
| M2       | S1         | INN005_BAKER2021_PANARELLI2024 | ablation | EXISTING_ENDPOINT_BRIDGE |    -41.270830731 |             -41.070425613 |          -41.070425613 |            0.550511241 |    0.087148156 |   0.319936468 |  0.003555423 |             2200.304174785 |           0.321659457 |               0.010157036 |               0.010157036 | cell MCSE<=0.25;chain range<=1;seed range<=0.5;contribution ESS>=100;max chain share<=0.6;fixed point<200;root agreement<1e-7;original MCMC gates unchanged | True        |

## 8. 新配对差异与MCSE？

| branch   | boundary   | study                          | comparison               |   transient_score |   transient_MCSE |   ablation_candidate_score |   ablation_MCSE |   candidate_difference |   formal_difference |   paired_MCSE |   old_paired_error_proxy |   relative_error_reduction |   threshold | qualified   |
|:---------|:-----------|:-------------------------------|:-------------------------|------------------:|-----------------:|---------------------------:|----------------:|-----------------------:|--------------------:|--------------:|-------------------------:|---------------------------:|------------:|:------------|
| M2       | S1         | INN005_BAKER2021_PANARELLI2024 | transient_minus_ablation |     -24.870385481 |      0.032267387 |              -41.070425613 |     0.087148156 |           16.200040132 |        16.200040132 |   0.092930003 |              0.551456083 |                0.831482496 | 0.500000000 | True        |

## 9. 达到0.5原门槛？

True，按未舍入值判定，同时满足单评分0.25及其余门槛才正式替换。

## 10. 102个单元是否全部合格？

True。M2为54、M3为48；各行保留具体估计器资格依据和数值误差定义。

## 11. 8项总比较是否全部通过？

True；另七项无意外数值变化。

## 12. 总ΔELPD、研究SE与数值MCSE？

| branch    | boundary   | comparison               |   candidate_delta_ELPD |   delta_ELPD |    study_SE |   numerical_MCSE | qualified   |
|:----------|:-----------|:-------------------------|-----------------------:|-------------:|------------:|-----------------:|:------------|
| M2        | S0         | transient_minus_static   |            36.83182262 |  36.83182262 | 13.41513674 |       0.65911635 | True        |
| M2        | S0         | transient_minus_ablation |            31.78677621 |  31.78677621 | 14.06547665 |       0.68191933 | True        |
| M2        | S1         | transient_minus_static   |            37.96946136 |  37.96946136 | 14.01981658 |       0.54062510 | True        |
| M2        | S1         | transient_minus_ablation |            32.85971193 |  32.85971193 | 14.91426296 |       0.55460018 | True        |
| M3_NO_MMC | S0         | transient_minus_static   |            33.97324965 |  33.97324965 | 13.38118629 |       0.43456167 | True        |
| M3_NO_MMC | S0         | transient_minus_ablation |            28.61485484 |  28.61485484 | 12.79798670 |       0.46561539 | True        |
| M3_NO_MMC | S1         | transient_minus_static   |            33.10674353 |  33.10674353 | 13.41396782 |       0.51166585 | True        |
| M3_NO_MMC | S1         | transient_minus_ablation |            27.81540547 |  27.81540547 | 12.23384407 |       0.58820241 | True        |

## 13. 主要预测优势方向？

全部总ΔELPD为正。

## 14. 早期覆盖不足保留？

是，M2组水平留出眼压观测总体85/100、早期0<day<=30为23/33=69.7%；不是个体眼压区间验证，积分通过不等于校准充分。RMSE/MAE与M2/S1几何比值均与正式资产核对，未重新传播或改写。

## 15. 历史资产是否完整保护？

是，8606、33、1184、303及R2全部84项起止哈希匹配，五份manifest自身一致；114正式拟合、159原尝试/45失败、Maheshwari36中间拟合、12评分、R2五评分及技术中断历史均未覆盖。

## 16. 正式改写资格？

具备有限M2/M3正式改写资格，可建议进入BMMB_MMC_Independent_Manuscript_Rewrite；本轮未改稿。

## 17. 还有其他数值阻断？

既定102单元和关键配对/八比较标准下未发现其他阻断。工程误差近似、组水平条件预测及早期覆盖不足仍是解释限制。

## 18. 最终唯一裁决？

READY_FOR_MMC_FINAL_PREDICTIVE_REWRITE。目标评分资格True；关键配对MCSE=0.092930003，阈值0.5；102单元中102合格，八项比较中8合格。新增MCMC目标0，采样调用0次。