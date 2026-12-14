# Scoring cross-validation

Analytic normal/shared-latent hierarchical/tail tests, nuisance augmentation and extreme log-space shifts passed; independently coded bracket-root and fixed-point solvers agree. A separate analytic conjugate test validates telescoping across the fixed3temperature targets. All actual intermediate targets verify scaled minus full log joint=(lambda-1)*held joint log likelihood BEFORE sampling. Direct results remain alongside the segmented fallback. No score is chosen because its predictive advantage is larger.

Direct endpoint table:

| branch    | boundary   | model     | method          |   log_score |    MCSE |   seed_range |   chain_range |   max_chain_share | qualified   |
|:----------|:-----------|:----------|:----------------|------------:|--------:|-------------:|--------------:|------------------:|:------------|
| M2        | S0         | ablation  | DIRECT_ENDPOINT |   -41.89011 | 0.04139 |      0.00454 |       0.19630 |           0.28360 | True        |
| M2        | S0         | static    | DIRECT_ENDPOINT |   -39.38068 | 0.03136 |      0.00070 |       0.13417 |           0.26429 | True        |
| M2        | S0         | transient | DIRECT_ENDPOINT |   -38.50260 | 0.45052 |      0.01103 |       1.71322 |           0.43033 | False       |
| M2        | S1         | ablation  | DIRECT_ENDPOINT |   -41.85444 | 0.13229 |      0.00329 |       0.57000 |           0.28879 | True        |
| M2        | S1         | static    | DIRECT_ENDPOINT |   -39.25824 | 0.05138 |      0.00068 |       0.21846 |           0.26631 | True        |
| M2        | S1         | transient | DIRECT_ENDPOINT |   -39.02567 | 0.57500 |      0.03082 |       1.91324 |           0.63357 | False       |
| M3_NO_MMC | S0         | ablation  | DIRECT_ENDPOINT |   -40.55229 | 0.05952 |      0.00096 |       0.13354 |           0.27591 | True        |
| M3_NO_MMC | S0         | static    | DIRECT_ENDPOINT |   -38.39715 | 0.04993 |      0.00171 |       0.10384 |           0.25999 | True        |
| M3_NO_MMC | S0         | transient | DIRECT_ENDPOINT |   -39.60585 | 0.27798 |      0.03336 |       0.82617 |           0.46599 | False       |
| M3_NO_MMC | S1         | ablation  | DIRECT_ENDPOINT |   -40.58931 | 0.03568 |      0.00022 |       0.13956 |           0.25930 | True        |
| M3_NO_MMC | S1         | static    | DIRECT_ENDPOINT |   -38.37116 | 0.03930 |      0.00143 |       0.10666 |           0.26163 | True        |
| M3_NO_MMC | S1         | transient | DIRECT_ENDPOINT |   -38.92915 | 0.22779 |      0.00925 |       0.91382 |           0.35853 | True        |

Segmented table (may be partial when a gate stopped computation):

| branch    | boundary   | model     |   log_score |    MCSE | qualified   |   seed_range |   chain_range |
|:----------|:-----------|:----------|------------:|--------:|:------------|-------------:|--------------:|
| M2        | S1         | transient |   -38.92082 | 0.07937 | True        |      0.00064 |       0.35854 |
| M2        | S1         | static    |   -39.26529 | 0.01518 | True        |      0.00013 |       0.06492 |
| M2        | S1         | ablation  |   -41.85381 | 0.07251 | True        |      0.00015 |       0.10667 |
| M2        | S0         | transient |   -38.92266 | 0.04195 | True        |      0.00267 |       0.13835 |
| M2        | S0         | static    |   -39.36855 | 0.01518 | True        |      0.00007 |       0.05284 |
| M2        | S0         | ablation  |   -41.88748 | 0.06173 | True        |      0.00053 |       0.27933 |
| M3_NO_MMC | S0         | transient |   -39.29023 | 0.03312 | True        |      0.00185 |       0.15778 |
| M3_NO_MMC | S0         | static    |   -38.39946 | 0.01149 | True        |      0.00057 |       0.05297 |
| M3_NO_MMC | S0         | ablation  |   -40.57590 | 0.03867 | True        |      0.00028 |       0.17058 |
| M3_NO_MMC | S1         | transient |   -39.29813 | 0.03828 | True        |      0.00551 |       0.18085 |
| M3_NO_MMC | S1         | static    |   -38.33963 | 0.00745 | True        |      0.00105 |       0.02392 |
| M3_NO_MMC | S1         | ablation  |   -40.59319 | 0.02776 | True        |      0.00049 |       0.07563 |

{
  "qualified": true,
  "new_fits_attempted": 36,
  "cells": [
    {
      "branch": "M2",
      "boundary": "S1",
      "model": "transient",
      "log_score": -38.92081897937909,
      "MCSE": 0.07937313189938142,
      "qualified": true,
      "seed_range": 0.0006389041448926491,
      "chain_range": 0.3585376646361169
    },
    {
      "branch": "M2",
      "boundary": "S1",
      "model": "static",
      "log_score": -39.2652880965229,
      "MCSE": 0.015183020905512165,
      "qualified": true,
      "seed_range": 0.0001279654632639904,
      "chain_range": 0.06492311131701456
    },
    {
      "branch": "M2",
      "boundary": "S1",
      "model": "ablation",
      "log_score": -41.853808079144436,
      "MCSE": 0.07251493625284808,
      "qualified": true,
      "seed_range": 0.00014928854729845398,
      "chain_range": 0.10666982787426349
    },
    {
      "branch": "M2",
      "boundary": "S0",
      "model": "transient",
      "log_score": -38.92266176060097,
      "MCSE": 0.041951362715145726,
      "qualified": true,
      "seed_range": 0.002672865935224422,
      "chain_range": 0.13834867054947608
    },
    {
      "branch": "M2",
      "boundary": "S0",
      "model": "static",
      "log_score": -39.36854857746301,
      "MCSE": 0.015177593577723166,
      "qualified": true,
      "seed_range": 6.762885084299342e-05,
      "chain_range": 0.05284364721076429
    },
    {
      "branch": "M2",
      "boundary": "S0",
      "model": "ablation",
      "log_score": -41.88748188518443,
      "MCSE": 0.06173257018789213,
      "qualified": true,
      "seed_range": 0.0005296694095591192,
      "chain_range": 0.2793304126671643
    },
    {
      "branch": "M3_NO_MMC",
      "boundary": "S0",
      "model": "transient",
      "log_score": -39.29022552936406,
      "MCSE": 0.03311703576365839,
      "qualified": true,
      "seed_range": 0.0018471581937902215,
      "chain_range": 0.15777708589377681
    },
    {
      "branch": "M3_NO_MMC",
      "boundary": "S0",
      "model": "static",
      "log_score": -38.399460634017615,
      "MCSE": 0.011489757217911175,
      "qualified": true,
      "seed_range": 0.0005730459921409192,
      "chain_range": 0.05296583142275324
    },
    {
      "branch": "M3_NO_MMC",
      "boundary": "S0",
      "model": "ablation",
      "log_score": -40.575903253124245,
      "MCSE": 0.03867210851811406,
      "qualified": true,
      "seed_range": 0.00028170888421641394,
      "chain_range": 0.17057864115852794
    },
    {
      "branch": "M3_NO_MMC",
      "boundary": "S1",
      "model": "transient",
      "log_score": -39.29813427447555,
      "MCSE": 0.03828480959059448,
      "qualified": true,
      "seed_range": 0.00550894263355417,
      "chain_range": 0.18084647230051587
    },
    {
      "branch": "M3_NO_MMC",
      "boundary": "S1",
      "model": "static",
      "log_score": -38.33963364442523,
      "MCSE": 0.00744599391987132,
      "qualified": true,
      "seed_range": 0.001052832002862658,
      "chain_range": 0.023916938868083548
    },
    {
      "branch": "M3_NO_MMC",
      "boundary": "S1",
      "model": "ablation",
      "log_score": -40.59318837367839,
      "MCSE": 0.027763495067968887,
      "qualified": true,
      "seed_range": 0.0004850315675781758,
      "chain_range": 0.07563076546146874
    }
  ]
}