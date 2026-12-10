# Time-dependent hydraulic resistance and geometric sensitivity in glaucoma filtration surgery

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25050523.svg)](https://doi.org/10.5281/zenodo.25050523)

Research code, extracted aggregate clinical data and saved results accompanying the manuscript by Sisi Xu, Yu Zhang, Tiantian Zeng, Jiechen Liu and Ling Qiu.

## Contents

- `data/real/`: the clinical calibration dataset, with 117 records comprising 17 baseline anchors and 100 postoperative observations from nine studies and 17 treatment arms (1,648 analysed baseline eyes, not unique patients).
- `specification/`: complete network and heterogeneity definitions, fixed-parameter provenance, source extraction rules, visit-specific sample-size qualifications and reproduction history.
- `src/`, `revisions/`, `R4_1/`: analysis/model code and saved formal outputs, including six model summaries, all 85 accepted-fit diagnostic records and their recorded settings/seeds.
- `frozen_results/`: predictive contributions, mean-displacement and SD diagnostics, paired exploratory outcomes and threshold sensitivity.
- `Figure_Data/`, `Tables/`, `plotting_closure/` and other plotting directories: machine-readable figure/table data and plotting code.

Historical directory names are retained because the original scripts use them as relative execution dependencies. They do not denote alternative current manuscript conclusions. Full papers, manuscript drafts, credentials, local logs and large posterior arrays are not included.

## Quick verification without refitting

Use Python 3.11 and a disposable checkout:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-verification.txt
python verification.py
```

This verifies the SHA256 manifest, clinical and parameter counts, six saved model summaries, all 85 diagnostic records, 36 study-contribution contrasts and resistance-unit calculations. It regenerates core figures 1, 3, 4 and 5 and compares five plot-data tables to saved values. It writes only to `verification_output/`. It does not refit models or generate new virtual-eye simulations. Figure 2 is preserved through its source results/data rather than retrained.

`REPRODUCTION_GUIDE.md` distinguishes Level 1 saved-result verification (tested) from Level 2 analysis replay and Level 3 full inference (commands/settings supplied, not rerun for this release). Full inference requires substantially more computation and regenerates the omitted posterior arrays.

## Interpretation and provenance

The calibration collection was targeted, not a systematic review. Original exact search/extraction dates and complete screening history were not recoverable. Median proxies, model-adjusted intervals, reused group counts, bilateral eyes and missing-medication handling are qualified individually in `specification/`. Some retained historical extraction notes label AlHabash processing as a Wan conversion; the actual implementation retained the median as the mean proxy and used IQR/1.3489795 for SD. The closure extraction dictionary governs this interpretation.

Mean-pressure prediction and geometric sensitivity are the principal findings. Independent hydraulic measurements are component-level evidence. Incomplete dispersion calibration, virtual-eye mean displacement and absence of independent population validation limit individual-risk interpretation. Paired direction in the release simulation follows the matched network structure; effect magnitudes depend on event thresholds and heterogeneity assumptions. No clinically validated safety or optimal release schedule is claimed.

## Licence and citation

Original analysis/plotting code (`*.py`) is licensed under MIT (`LICENSE`). Author-created aggregate data compilations, saved result tables and documentation are licensed under CC BY 4.0 (`LICENSE-DATA`), to the extent of the authors' rights. Citations and extraction anchors identify the original published sources; this licence does not relicense source articles or third-party copyright. See `LICENSING.md` and `CITATION.cff`.

Repository: https://github.com/seefreewind/glaucoma-filtration-hydraulics. Version 1.0.0 (GitHub release tag `1`) is archived on Zenodo: https://doi.org/10.5281/zenodo.25050523. The all-versions DOI is https://doi.org/10.5281/zenodo.25050522. The archived scientific snapshot is commit `ea335fed2d896ac7b3859ebf39f03fe43ba40e0e`; the subsequent repository update adds citation links only. No manuscript acceptance or journal publication is implied.
