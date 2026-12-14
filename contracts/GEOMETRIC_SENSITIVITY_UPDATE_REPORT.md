# Updated posterior mechanical and geometric evidence

Analytic identities remain Reff=R/(1+RG),Lambda=RG,R∝d⁻⁴,anddlnReff/dlnd=−4/(1+Lambda) when bypass conductance,length andviscosity are fixed. If bypass geometry also changes with diameter, this derivative is not universal. Identities do not validate a fitted bypass or biological sealing mechanism.

Recomputed XEN45/XEN63effective-device resistance ratios (median; equal-tail90%joint-posterior intervals):

| branch    | boundary   |   day |   median |    lo90 |    hi90 |
|:----------|:-----------|------:|---------:|--------:|--------:|
| H0        | S0         |     1 |  1.71998 | 1.44226 | 2.10555 |
| H0        | S0         |    42 |  3.55493 | 3.13324 | 3.79644 |
| H0        | S1         |     1 |  1.71931 | 1.44601 | 2.11355 |
| H0        | S1         |    42 |  3.54799 | 3.13217 | 3.79305 |
| M2        | S0         |     1 |  1.72197 | 1.43983 | 2.10568 |
| M2        | S0         |    42 |  3.54280 | 3.11867 | 3.79052 |
| M2        | S1         |     1 |  1.71940 | 1.44621 | 2.08908 |
| M2        | S1         |    42 |  3.54099 | 3.10591 | 3.79203 |
| M3_NO_MMC | S0         |     1 |  1.73253 | 1.44228 | 2.12291 |
| M3_NO_MMC | S0         |    42 |  3.49385 | 2.95725 | 3.78990 |
| M3_NO_MMC | S1         |     1 |  1.73076 | 1.45369 | 2.11424 |
| M3_NO_MMC | S1         |    42 |  3.48532 | 2.91229 | 3.79003 |

POSTERIOR_MECHANISTIC_ROBUSTNESS.csv gives daily1–730time evolution for the ratio,device-specificLambda,Reff,device logarithmic diameter elasticity,reference bleb resistance,pressure,whole-eye derivative and normalized pressure elasticity forH0/M2/M3_NO_MMCunderS0/S1. HYDRAULIC_PARAMETER_COMPARISON.csv gives all applicable full-data shared parameter summaries. Removed gamma/eta are absent inM2/M3,never reported as fittedzero coefficients.

Whole-eye scenarios use fixedbaseline25mmHg,RTM8mmHg·min/µL,netflow2µL/min,p_sub2mmHg,population procedure offsets and no new study/arm random effects. H0includes its historicalMMC0.4and route coefficients; new branches have no exposure conditioning. Differences in referencebleb/pressure therefore compare explicit different model scenarios, not matched biologicalMMCexposure. Device-only ratios/Lambda do not depend on bleb choice. XEN63 is represented by one calibration cohort; its common-bypass geometric ratio is a model-derived posterior quantity, not independent multi-study validation or direct measurement of peri-stent flow.

ForS0,dP/dlnd=[(25−2)8/(8+Reff+Rbleb)²]Reff[−4/(1+Lambda)]. ForS1below9mmHg,dP/dlnd=2Reff[−4/(1+Lambda)];above9theS0expression applies. Pressure is continuous and derivative may kink at9. The dimensionless whole-eye pressure elasticity is (dP/dln d)/P and is separately tabulated as reference_log_pressure_diameter_elasticity; the unnormalized derivative has units mmHg. Thus greaterbleb resistance attenuates theS0pressure response but has no local effect on theS1low-pressure derivative until theboundary changes. The independent finite-difference witness is inMECHANICS_DERIVATIVE_VERIFICATION.json. These areconditional hydraulic scenarios,not patient-level outcome distributions.

The numerical day1/day42ratios must be replaced by the table above in any authorized rewrite. Their original values are retained solely asH0history. Posterior differences are described as model sensitivity; no individual mechanistic or causal clinical validation is inferred.
