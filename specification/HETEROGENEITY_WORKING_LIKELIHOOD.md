# SD working likelihood and optimization

For each postoperative arm–visit ℓ, s_ℓ is the observed or approximately converted working SD, σ_ℓ(θ) the simulated noisy-pressure SD (ddof=1) from2,000 fixed common-random-number eyes, and ν_ℓ=max(n_ℓ−1,2). Both squared SD inputs are bounded below by10^−4 in this calculation. The code sums

$$\ell(\theta)=\sum_\ell\left[\frac{\nu_\ell}{2}\log\frac{\nu_\ell}{2\sigma_\ell^2}-\log\Gamma\left(\frac{\nu_\ell}{2}\right)+\left(\frac{\nu_\ell}{2}-1\right)\log s_\ell^2-\frac{\nu_\ell s_\ell^2}{2\sigma_\ell^2}\right].$$

This is a sample-variance χ² working likelihood, not an individual-eye likelihood. n affects the weight. Source group n, model-based EMM/CI inputs and within-study repeated measurements limit the literal sample-variance interpretation; independent Gaussian samples are not demonstrated by the aggregate data.

The minimized objective is −[ℓ(θ)+pen(θ)]. The penalty equals minus one half the sum of squares of these standardized expressions:

$$(\sigma_m-1.25)/0.16,\quad\log(\sigma_q/0.32)/0.45,\quad\log(\sigma_0/0.75)/0.55,$$

$$\log(\sigma_\Delta/0.35)/0.55,\quad\log(\sigma_s/1.00)/0.50,\quad\log(\sigma_G/0.95)/0.15.$$

V2b adds $(a+2)/1.2$, $(b-3.5)/2.5$ and $\log(M/6)/0.55$. These are retained optimization penalties, not independently measured physiological priors or a full variance-parameter posterior. Powell optimization uses box bounds, two starts, maxiter800 and ftol10^−4; the smaller penalized objective selects the result. Boundary hits are values within1% of any bound range.

AIC-like=2k−2ℓ, with k6(V2a) or9(V2b), uses unpenalized ℓ at the penalized optimum. BIC-like=k log(100)−2ℓ. ΔAIC-like=2Δk−2Δℓ. The positive lower mixture bound prevents an exactly nested zero-mixture null; no likelihood-ratio significance or biological class validation is claimed. Improved score does not cure SD slopes0.220/0.208 or RMSE1.993/1.986 mmHg, and does not establish pressure-mean preservation or individual tail calibration.

Source: `src/virtual_patient_calibrator_v2.py::_chi2_sd_loglik`, `recalibrate_variance.py::_build_crn_packs`, `_eval_pack_crn` and `_fit_crn_model`. Original coefficient/likelihood outputs remain authoritative; closure only documents and reads saved results.
