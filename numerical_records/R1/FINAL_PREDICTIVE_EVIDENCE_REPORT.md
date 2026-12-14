# Final predictive evidence

LIMITED_NUMERICAL_REMEDIATION_REQUIRED

Maheshwari全部12单元已通过固定三温度分段桥接，MCSE为0.007至0.079；完成36个唯一中间温度拟合，另有一次未保存后验的技术中断并以相同种子重启。候选M2/M3总预测优势方向仍保留，但其他保存资产核查仅85/90单元通过；INN005及Katakami两个研究共5个保留联合评分未达到预设精度、链稳定或原评分一致性门槛。这五个非Maheshwari评分的数值资格是当前唯一剩余阻断，尚不具备全套正式预测证据的科学改写资格。下一轮建议仅针对这五单元，先使用已有端点核查、零新拟合；若不足，预先冻结最多三个温度/单元、合计15个唯一新目标及原有门槛，无诊断失败重试。本轮不执行该追加计算，详见BOUNDED_REMAINING_SCORE_REMEDIATION_PROPOSAL.md。

| branch    | boundary   | model     |   log_score |    MCSE | qualified   |   seed_range |   chain_range | method           |
|:----------|:-----------|:----------|------------:|--------:|:------------|-------------:|--------------:|:-----------------|
| M2        | S1         | transient |   -38.92082 | 0.07937 | True        |      0.00064 |       0.35854 | SEGMENTED_BRIDGE |
| M2        | S1         | static    |   -39.26529 | 0.01518 | True        |      0.00013 |       0.06492 | SEGMENTED_BRIDGE |
| M2        | S1         | ablation  |   -41.85381 | 0.07251 | True        |      0.00015 |       0.10667 | SEGMENTED_BRIDGE |
| M2        | S0         | transient |   -38.92266 | 0.04195 | True        |      0.00267 |       0.13835 | SEGMENTED_BRIDGE |
| M2        | S0         | static    |   -39.36855 | 0.01518 | True        |      0.00007 |       0.05284 | SEGMENTED_BRIDGE |
| M2        | S0         | ablation  |   -41.88748 | 0.06173 | True        |      0.00053 |       0.27933 | SEGMENTED_BRIDGE |
| M3_NO_MMC | S0         | transient |   -39.29023 | 0.03312 | True        |      0.00185 |       0.15778 | SEGMENTED_BRIDGE |
| M3_NO_MMC | S0         | static    |   -38.39946 | 0.01149 | True        |      0.00057 |       0.05297 | SEGMENTED_BRIDGE |
| M3_NO_MMC | S0         | ablation  |   -40.57590 | 0.03867 | True        |      0.00028 |       0.17058 | SEGMENTED_BRIDGE |
| M3_NO_MMC | S1         | transient |   -39.29813 | 0.03828 | True        |      0.00551 |       0.18085 | SEGMENTED_BRIDGE |
| M3_NO_MMC | S1         | static    |   -38.33963 | 0.00745 | True        |      0.00105 |       0.02392 | SEGMENTED_BRIDGE |
| M3_NO_MMC | S1         | ablation  |   -40.59319 | 0.02776 | True        |      0.00049 |       0.07563 | SEGMENTED_BRIDGE |

LOSO candidate comparisons (consult qualified column and formal table):

| branch    | boundary   | comparison               |   delta_ELPD |   study_SE |   Maheshwari_difference |   Maheshwari_MCSE |   total_numerical_MCSE_estimate |   positive_studies |   largest_positive_share |   omit_one_score_min |   omit_one_score_max | qualified   |
|:----------|:-----------|:-------------------------|-------------:|-----------:|------------------------:|------------------:|--------------------------------:|-------------------:|-------------------------:|---------------------:|---------------------:|:------------|
| M2        | S0         | transient_minus_static   |     36.83182 |   13.41514 |                 0.44589 |           0.04461 |                         0.65912 |                  8 |                  0.31083 |             25.27052 |             37.19451 | True        |
| M2        | S0         | transient_minus_ablation |     31.03383 |   13.12046 |                 2.96482 |           0.07464 |                         0.95544 |                  8 |                  0.45985 |             16.61156 |             31.36327 | False       |
| M2        | S1         | transient_minus_static   |     37.16491 |   13.51828 |                 0.34447 |           0.08081 |                         0.64574 |                  8 |                  0.31080 |             25.51047 |             37.49868 | False       |
| M2        | S1         | transient_minus_ablation |     32.51196 |   14.31267 |                 2.93299 |           0.10751 |                         0.99416 |                  8 |                  0.47521 |             16.91607 |             32.81885 | False       |
| M3_NO_MMC | S0         | transient_minus_static   |     33.45611 |   13.05389 |                -0.89076 |           0.03505 |                         0.64688 |                  6 |                  0.32724 |             22.18058 |             34.34688 | False       |
| M3_NO_MMC | S0         | transient_minus_ablation |     28.09772 |   12.30300 |                 1.28568 |           0.05091 |                         0.66814 |                  8 |                  0.49105 |             14.30045 |             27.91841 | False       |
| M3_NO_MMC | S1         | transient_minus_static   |     33.10674 |   13.41397 |                -0.95850 |           0.03900 |                         0.51167 |                  6 |                  0.34480 |             21.33634 |             34.06524 | True        |
| M3_NO_MMC | S1         | transient_minus_ablation |     27.81541 |   12.23384 |                 1.29505 |           0.04729 |                         0.58820 |                  8 |                  0.49270 |             14.11079 |             27.67765 | True        |

Mean prediction and mechanics are unchanged; early interval undercoverage is not repaired by scoring. All archived scores and fallback attempts remain intact.
