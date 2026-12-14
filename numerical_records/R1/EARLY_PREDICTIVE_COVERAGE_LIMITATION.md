# Coverage limitation

Original true LOSO predictions, RMSE, MAE and coverage remain unchanged. M2 nominal90% overall coverage=85/100; early=23/33=69.697% under both boundaries. Early is0<day<=30; baseline is excluded. Procedure-specific numerators and denominators follow. Intervals cover reported aggregate mean IOP with observed SE and residual error, not individual safety. No bridge/full-data/intermediate parameter substitutes a true LOSO prediction; no observation likelihood or residual model is changed.

| branch   | boundary   | model     | stratum         |   n |   covered |   fraction |
|:---------|:-----------|:----------|:----------------|----:|----------:|-----------:|
| M2       | S0         | transient | all             | 100 |        85 |   0.85     |
| M2       | S0         | transient | early_day_le30  |  33 |        23 |   0.69697  |
| M2       | S0         | transient | early_PreserFlo |  16 |        14 |   0.875    |
| M2       | S0         | transient | early_Trab      |  11 |         3 |   0.272727 |
| M2       | S0         | transient | early_XEN45     |   5 |         5 |   1        |
| M2       | S0         | transient | early_XEN63     |   1 |         1 |   1        |
| M2       | S1         | transient | all             | 100 |        85 |   0.85     |
| M2       | S1         | transient | early_day_le30  |  33 |        23 |   0.69697  |
| M2       | S1         | transient | early_PreserFlo |  16 |        14 |   0.875    |
| M2       | S1         | transient | early_Trab      |  11 |         3 |   0.272727 |
| M2       | S1         | transient | early_XEN45     |   5 |         5 |   1        |
| M2       | S1         | transient | early_XEN63     |   1 |         1 |   1        |