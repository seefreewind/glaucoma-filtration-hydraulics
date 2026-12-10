# Complete V2a/V2b heterogeneity construction

These are conditional statistical working distributions, not validated individual populations. Let $Z_x$ be mutually independent standard-normal draws for distinct primitive x and $U\sim Uniform(0,1)$ independent of them. Each primitive is shared across all times for an eye. Fixed common random numbers use2,000 eyes per calibration arm and seed50000+101j for zero-based arm index j. Mean-model parameters are plug-in posterior summaries in SD fitting. Staged design instead retains joint posterior vectors; within-vector parameter dependence is not replaced by independent marginal sampling.

## Baseline native resistance and flow

For source arm mean $P_{0j}$, dispersion $S_{0j}$ and measurement SD σ_m, define

$$v_j=\max(S_{0j}^2-\sigma_m^2,0.5),\qquad e_j=\max(P_{0j}-9,3).$$

$$\sigma_{r,j}=\operatorname{clip}_{[0.08,0.75]}\!\left(\sqrt{\max\{\log(1+v_j/e_j^2)-0.65\sigma_q^2,0.01\}}\right).$$

This function is named anchor_sigma_log_rtm_exact in code; its truncations and0.65 allocation are implementation choices, not a proof of exact network mean/variance matching. With clinical baseline-derived r_j,

$$r_{ij}=r_j\exp(\sigma_{r,j}Z_{TM}-\sigma_{r,j}^2/2),\qquad Q_{0i}=2.5\exp(\sigma_q Z_q-\sigma_q^2/2).$$

$$q_{ij}(t)=\max\{Q_{0i}\exp[-0.14N_j(t)]-0.5,0.05\}.$$

Synthetic baseline measurement in design simulations is $P_{0i}^{obs}=9+\max(Q_{0i}-0.5,0.15)r_i+\sigma_m Z_{base}$ for the unmedicated25 mmHg/SD4.5 reference cohort. This separate baseline floor is not used to invert clinical r_j. No IOP clipping is applied. Neither flow centering nor resistance centering guarantees pressure-mean preservation.

## Surgical and bleb heterogeneity

With plug-in means $b_0$, $\overline R_{max,j}$, $\overline k_j$ and fitted log SDs σ_0,σ_Δ,σ_s,σ_G,

$$b_{0i}=b_0\exp(\sigma_0Z_0-\sigma_0^2/2),\qquad D_j=\max(\overline R_{max,j}-b_0,0.25).$$

$$D_i^{(a)}=D_j\exp(\sigma_\Delta Z_\Delta-\sigma_\Delta^2/2),\qquad k_i=\overline k_j\exp(0.40Z_k-0.40^2/2).$$

$$\Delta R_{s,i}=\overline{\Delta R_s}\exp(\sigma_sZ_s-\sigma_s^2/2),\qquad \tau_{lysis,i}=\overline\tau_{lysis}\exp(0.65\sigma_sZ_\tau-(0.65\sigma_s)^2/2).$$

$$R_{flap,\infty,i}=\overline R_{flap,\infty}\exp(0.35\sigma_0Z_f).$$

The last expression has no mean correction and is median-centered. For tubular devices,

$$G_{0i}=\overline G_{0,proc}\exp(\sigma_GZ_G-\sigma_G^2/2),\qquad \tau_{leak,i}=\overline\tau_{leak}\exp(0.35Z_{\tau G}).$$

The leak timescale is also median-centered without exp(−σ²/2). R_lumen is fixed at device nominal geometry; individual bypass G and timescale define effective resistance. V2a sets $R_{max,i}=b_{0i}+D_i^{(a)}$.

## V2b mixture

The additional fitted coefficients are a=logit_p_encap_ref, b=beta_encap_mmc and M=encap_rmax_mult.

$$p_j=\operatorname{logistic}\{\operatorname{clip}_{[-12,12]}[a-b(MMC_j-0.2)]\},\qquad C_i=\mathbf1(U_i<p_j).$$

$$D_i^{(b)}=\begin{cases}D_i^{(a)},&C_i=0,\\D_j M\exp(0.35Z_\Delta),&C_i=1.\end{cases}$$

The high-increment component reuses Z_Δ and has no mean correction. It is not a validated biological encapsulation class. Set R_max,i=b_0i+D_i^(b). In either construction, $R_{bleb,i}(t)=b_{0i}+D_i[1-\exp(-k_it)]$ and combine with the appropriate surgical branch before solving S0/S1.

For the standardized staged PreserFlo cohort, the increment before heterogeneity is $D=\exp(\log\Delta R_{ref}-0.2\gamma+\delta_{PF})$ at MMC0.4, with population study/arm offsets zero, rather than the calibration helper’s max(·,0.25). The design implementation uses this expression directly; it does not apply a new0.25 bound. Post-fit means/risks use exactly the saved implementation.

## Dependence and observation layer

Different primitive normals are independently generated; shared baseline inputs deterministically couple σ_r, r and their cohort characteristics. Eye traits remain constant over time. Shared joint posterior vectors induce further population-parameter dependence in design simulations. $Y_i(t)=P_i(t)+\sigma_m Z_{meas,i,t}$, with independent measurement normals in primary calibration/design; no artificial truncation of noisy observations. The same noise and eye primitives are used for each matched fixed/release comparison. Sensitivity uses $Z_t=\rho Z_{t-1}+\sqrt{1-\rho^2}\epsilon_t$ at scheduled visit index, ρ0.5/0.9; this is visit-order AR(1), not a continuous-time physiological process. Variance coefficients are fixed after optimization, without uncertainty propagation. Release does not feed back into remodeling, so equal postrelease restrictions imply identical late paths.

## Bounds and starts

V2a vector order: (σ_q,σ_0,σ_Δ,σ_s,σ_G,σ_m), with bounds(0.05,0.70),(0.05,1.80),(0.05,1.80),(0.10,2.00),(0.10,1.50),(0.85,1.75). Starts are(0.35,0.70,0.50,1,1,1.25) and(0.45,0.90,0.35,1.15,0.85,1.35). V2b adds bounds a∈[−4.5,0.2], b∈[−2,10], M∈[2,20]. Its first start appends(−3,3,5.5) to the fitted V2a vector from that boundary; the second is(0.38,0.95,0.28,1.15,1.05,1.28,−2.1,4.5,6.5). Unrounded saved coefficients govern comparisons; none was re-estimated during closure.
