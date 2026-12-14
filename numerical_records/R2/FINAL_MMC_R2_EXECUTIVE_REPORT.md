# MMC-R2最终中文执行报告

唯一裁决：**LIMITED_NUMERICAL_REMEDIATION_REQUIRED**

## 1. 准确识别原有五单元？

是，从R1失败表恢复并逐项匹配原proposal，没有推测或替代。

## 2. 分别属于哪个研究？

| unit_id   | study                          |
|:----------|:-------------------------------|
| U1        | INN005_BAKER2021_PANARELLI2024 |
| U2        | KATAKAMI_2026_42217148         |
| U3        | INN005_BAKER2021_PANARELLI2024 |
| U4        | KATAKAMI_2026_42217148         |
| U5        | INN005_BAKER2021_PANARELLI2024 |

## 3. 分别属于M2还是M3？

| unit_id   | branch    |
|:----------|:----------|
| U1        | M2        |
| U2        | M2        |
| U3        | M2        |
| U4        | M2        |
| U5        | M3_NO_MMC |

## 4. 分别属于S0还是S1？

| unit_id   | boundary   | model     |
|:----------|:-----------|:----------|
| U1        | S0         | ablation  |
| U2        | S0         | ablation  |
| U3        | S1         | transient |
| U4        | S1         | ablation  |
| U5        | S0         | transient |

## 5. 原始失败原因？

| unit_id   | failure_reason                                     |
|:----------|:---------------------------------------------------|
| U1        | MCSE 0.35797681>0.25;chain range 1.71182571>1      |
| U2        | MCSE 0.25693699>0.25;chain range 1.06791143>1      |
| U3        | original score inconsistency 0.77400553>0.66480559 |
| U4        | chain range 1.14075980>1                           |
| U5        | original score inconsistency 0.62024602>0.50000000 |

## 6. 零新增拟合是否解决？

| unit_id   | branch    | boundary   | study                          | model     | method                   |   log_score |     MCSE |   chain_range |   seed_range | qualified   | status                            |
|:----------|:----------|:-----------|:-------------------------------|:----------|:-------------------------|------------:|---------:|--------------:|-------------:|:------------|:----------------------------------|
| U1        | M2        | S0         | INN005_BAKER2021_PANARELLI2024 | ablation  | EXISTING_ENDPOINT_BRIDGE |  -40.900590 | 0.181945 |      0.810403 |     0.005029 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |
| U2        | M2        | S0         | KATAKAMI_2026_42217148         | ablation  | EXISTING_ENDPOINT_BRIDGE |  -17.294413 | 0.057968 |      0.146665 |     0.003386 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |
| U3        | M2        | S1         | INN005_BAKER2021_PANARELLI2024 | transient | EXISTING_ENDPOINT_BRIDGE |  -24.870385 | 0.032267 |      0.140289 |     0.005436 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |
| U4        | M2        | S1         | KATAKAMI_2026_42217148         | ablation  | EXISTING_ENDPOINT_BRIDGE |  -17.234231 | 0.043569 |      0.200989 |     0.003679 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |
| U5        | M3_NO_MMC | S0         | INN005_BAKER2021_PANARELLI2024 | transient | EXISTING_ENDPOINT_BRIDGE |  -25.213135 | 0.042027 |      0.188744 |     0.003765 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |

## 7. 实际新增温度目标数？

0

## 8. 是否在15以内？

是，固定预算上限15。实际采样调用0次。

## 9. 技术中断或重启？

本轮重启0次。逐目标运行状态见运行表；R1的一次历史中断记录完整保留。

## 10. 每单元原门槛？

| unit_id   | branch    | boundary   | study                          | model     | method                   |   log_score |     MCSE |   chain_range |   seed_range | qualified   | status                            |
|:----------|:----------|:-----------|:-------------------------------|:----------|:-------------------------|------------:|---------:|--------------:|-------------:|:------------|:----------------------------------|
| U1        | M2        | S0         | INN005_BAKER2021_PANARELLI2024 | ablation  | EXISTING_ENDPOINT_BRIDGE |  -40.900590 | 0.181945 |      0.810403 |     0.005029 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |
| U2        | M2        | S0         | KATAKAMI_2026_42217148         | ablation  | EXISTING_ENDPOINT_BRIDGE |  -17.294413 | 0.057968 |      0.146665 |     0.003386 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |
| U3        | M2        | S1         | INN005_BAKER2021_PANARELLI2024 | transient | EXISTING_ENDPOINT_BRIDGE |  -24.870385 | 0.032267 |      0.140289 |     0.005436 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |
| U4        | M2        | S1         | KATAKAMI_2026_42217148         | ablation  | EXISTING_ENDPOINT_BRIDGE |  -17.234231 | 0.043569 |      0.200989 |     0.003679 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |
| U5        | M3_NO_MMC | S0         | INN005_BAKER2021_PANARELLI2024 | transient | EXISTING_ENDPOINT_BRIDGE |  -25.213135 | 0.042027 |      0.188744 |     0.003765 | True        | QUALIFIED_FROM_EXISTING_POSTERIOR |

## 11. 链间评分稳定？

见链/半链与端点桥表，合格门槛范围<=1、贡献ESS>=100且单链<=60%，没有用参数ESS替代积分ESS。

## 12. 内外层误差分别控制？

内层固定512向量、三流、32/128前缀审查；外层采用链/非重叠半链桥接MCSE与贡献ESS。只增加内层重复不能证明外层稳定。各项实际值保留于诊断表；未通过项目不宣称已控制。

## 13. Maheshwari结果保留？

是，R1整目录303文件起止SHA核验通过，36中间拟合及12合格评分均未覆盖。

## 14. M2全部正式比较通过？

False

## 15. M3全部正式比较通过？

True

## 16. 新总ΔELPD与研究间SE？

| branch    | boundary   | comparison               |   candidate_delta_ELPD |   delta_ELPD |   study_SE | qualified   |
|:----------|:-----------|:-------------------------|-----------------------:|-------------:|-----------:|:------------|
| M2        | S0         | transient_minus_static   |              36.831823 |    36.831823 |  13.415137 | True        |
| M2        | S0         | transient_minus_ablation |              31.786776 |    31.786776 |  14.065477 | True        |
| M2        | S1         | transient_minus_static   |              37.969461 |    37.969461 |  14.019817 | True        |
| M2        | S1         | transient_minus_ablation |              33.060117 |   nan        |  15.104101 | False       |
| M3_NO_MMC | S0         | transient_minus_static   |              33.973250 |    33.973250 |  13.381186 | True        |
| M3_NO_MMC | S0         | transient_minus_ablation |              28.614855 |    28.614855 |  12.797987 | True        |
| M3_NO_MMC | S1         | transient_minus_static   |              33.106744 |    33.106744 |  13.413968 | True        |
| M3_NO_MMC | S1         | transient_minus_ablation |              27.815405 |    27.815405 |  12.233844 | True        |

## 17. 数值MCSE？

| branch    | boundary   | comparison               |   numerical_MCSE | critical_pairs_qualified   |
|:----------|:-----------|:-------------------------|-----------------:|:---------------------------|
| M2        | S0         | transient_minus_static   |         0.659116 | True                       |
| M2        | S0         | transient_minus_ablation |         0.681919 | True                       |
| M2        | S1         | transient_minus_static   |         0.540625 | True                       |
| M2        | S1         | transient_minus_ablation |         0.776562 | False                      |
| M3_NO_MMC | S0         | transient_minus_static   |         0.434562 | True                       |
| M3_NO_MMC | S0         | transient_minus_ablation |         0.465615 | True                       |
| M3_NO_MMC | S1         | transient_minus_static   |         0.511666 | True                       |
| M3_NO_MMC | S1         | transient_minus_ablation |         0.588202 | True                       |

未合格关键配对：

| branch   | boundary   | comparison               | study                          |     MCSE | critical_pair   |   MCSE_threshold | qualified   |
|:---------|:-----------|:-------------------------|:-------------------------------|---------:|:----------------|-----------------:|:------------|
| M2       | S1         | transient_minus_ablation | INN005_BAKER2021_PANARELLI2024 | 0.551456 | True            |         0.500000 | False       |

## 18. 主要预测优势方向？

五个剩余单元中5/5取得单元数值资格；零新增拟合阶段5/5通过，实际新增0个温度目标。八项总比较中7/8通过完整门槛。候选总ΔELPD方向全部为正。M2/S1的INN005瞬态减消融研究级配对MCSE保守估计为0.551456，超过0.5；主要来自旧保留消融评分的0.550511误差估计，该参照评分不在本轮五单元内。五单元已全部解决，15个温度额度未动用，不是预算耗尽；没有扩大到未授权的第六评分单元。具体分解及下一步最多三温度的单参照补救建议见REMAINING_COMPARISON_PRECISION_BLOCK.md。尚不具备全部正式预测证据的改写资格；本轮计算范围到此停止。

## 19. 早期覆盖不足仍存在？

是，M2两边界总体85/100，早期23/33=69.7%；全部模型/术式计数及RMSE/MAE见覆盖审计表。

## 20. 正式改写资格？

尚未取得全套正式改写资格；以具体未通过门槛为准，不因优势为正自动通过。

## 21. 历史资产保护完整？

是，8606项+33项+1184项+R1的303项起止核查通过，四份清单自身哈希一致；114正式拟合、159尝试/45失败及全部积分与技术中断历史完整保留。

## 22. 最终唯一裁决？

LIMITED_NUMERICAL_REMEDIATION_REQUIRED。五个剩余单元中5/5取得单元数值资格；零新增拟合阶段5/5通过，实际新增0个温度目标。八项总比较中7/8通过完整门槛。候选总ΔELPD方向全部为正。M2/S1的INN005瞬态减消融研究级配对MCSE保守估计为0.551456，超过0.5；主要来自旧保留消融评分的0.550511误差估计，该参照评分不在本轮五单元内。五单元已全部解决，15个温度额度未动用，不是预算耗尽；没有扩大到未授权的第六评分单元。具体分解及下一步最多三温度的单参照补救建议见REMAINING_COMPARISON_PRECISION_BLOCK.md。尚不具备全部正式预测证据的改写资格；本轮计算范围到此停止。