"""Gate 2B input preparation & clinically faithful missing-medication handling (Task 1).

Read-only consumer of data/real/rct_longitudinal_master.csv.
Produces:
- Structured JAX/NumPy arrays for hierarchical Bayesian fitting (with study_id + arm_id indices,
  procedure indices [Trab=0 (ref), PreserFlo=1, XEN45=2, XEN63=3], mmc_conc, is_injection,
  baseline R_TM anchored at baseline_meds_at_iop_measurement, SE = iop_sd / sqrt(n_at_timepoint)).
- outputs/gate2b/meds_imputation_audit.csv documenting all 30 missing post-op medication rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import jax.numpy as jnp
import numpy as np
import pandas as pd

from src.physics import (
    DEFAULT_BETA_MED,
    DEFAULT_P_EV,
    DEFAULT_P_SUB,
    DEFAULT_Q_IN_0,
    DEFAULT_Q_U,
    compute_baseline_rtm,
    get_device_resistance,
)

# Reference procedure = Trab (0); tubular MIGS = PreserFlo (1), XEN45 (2), XEN63 (3)
PROC_TO_IDX: Dict[str, int] = {"Trab": 0, "PreserFlo": 1, "XEN45": 2, "XEN63": 3}
IDX_TO_PROC: Dict[int, str] = {v: k for k, v in PROC_TO_IDX.items()}
MMC_REF: float = 0.20


def _impute_postop_meds(
    df: pd.DataFrame,
    meds_mode: str = "postop_zero_anchor",
    all_missing_postop_strategy: str = "zero",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply clinically faithful post-op medication imputation and return (df_out, audit_df)."""
    out = df.copy()
    audit_rows: List[Dict[str, Any]] = []

    # Precompute procedure-level mean post-op meds by time bucket for optional proc_mean fallback
    obs_post = out[(out["time_day"] > 0) & out["meds_mean"].notna()].copy()

    def _proc_time_mean(proc: str, t_day: float) -> float:
        sub = obs_post[obs_post["procedure"] == proc]
        if sub.empty:
            return 0.0
        # Nearest time window within log-time distance
        dists = np.abs(np.log1p(sub["time_day"].to_numpy(dtype=float)) - np.log1p(t_day))
        nearest_mask = dists <= np.min(dists) + 0.45
        return float(sub.loc[nearest_mask, "meds_mean"].mean())

    out["meds_imputed"] = out["meds_mean"].astype(float)
    out["meds_imputation_rule"] = np.where(out["meds_mean"].notna(), "observed", "missing")

    for (sid, aid), grp in out.groupby(["study_id", "arm_id"], sort=True):
        post_idx = grp[grp["time_day"] > 0].sort_values("time_day").index.tolist()
        post_grp = out.loc[post_idx]
        obs_mask = post_grp["meds_mean"].notna()
        proc = str(grp["procedure"].iloc[0])

        if meds_mode == "unadjusted_postop":
            for idx in post_idx:
                out.at[idx, "meds_imputed"] = 0.0
                out.at[idx, "meds_imputation_rule"] = "unadjusted_postop_zero"
            continue

        if obs_mask.all():
            continue

        if obs_mask.any():
            # Anchor t=1 day at 0.0 if t<=1 is not already observed
            obs_t = post_grp.loc[obs_mask, "time_day"].to_numpy(dtype=float)
            obs_m = post_grp.loc[obs_mask, "meds_mean"].to_numpy(dtype=float)
            anchor_t = obs_t.tolist()
            anchor_m = obs_m.tolist()
            if obs_t.min() > 1.0:
                anchor_t = [1.0] + anchor_t
                anchor_m = [0.0] + anchor_m
            anchor_t_arr = np.asarray(anchor_t, dtype=float)
            anchor_m_arr = np.asarray(anchor_m, dtype=float)
            max_obs_t = float(obs_t.max())

            for idx in post_idx:
                if pd.isna(out.at[idx, "meds_mean"]):
                    td = float(out.at[idx, "time_day"])
                    if td <= 1.0:
                        val = 0.0
                        rule = "postop_day1_zero_anchor"
                    elif td > max_obs_t:
                        val = float(obs_m[-1])
                        rule = "postop_locf"
                    else:
                        val = float(np.interp(td, anchor_t_arr, anchor_m_arr))
                        rule = "postop_piecewise_linear_from_zero_anchor"
                    out.at[idx, "meds_imputed"] = round(val, 4)
                    out.at[idx, "meds_imputation_rule"] = rule
                    audit_rows.append(
                        {
                            "study_id": sid,
                            "arm_id": aid,
                            "procedure": proc,
                            "time_day": td,
                            "imputed_primary": round(val, 4),
                            "imputed_proc_mean_alt": round(_proc_time_mean(proc, td), 4),
                            "imputation_rule": rule,
                        }
                    )
        else:
            # All post-op visits missing for this arm (e.g., KATAKAMI_2026)
            for idx in post_idx:
                td = float(out.at[idx, "time_day"])
                pmean = _proc_time_mean(proc, td)
                if all_missing_postop_strategy == "proc_mean":
                    val = pmean
                    rule = "all_postop_missing_proc_mean"
                else:
                    val = 0.0
                    rule = "all_postop_missing_zero"
                out.at[idx, "meds_imputed"] = round(val, 4)
                out.at[idx, "meds_imputation_rule"] = rule
                audit_rows.append(
                    {
                        "study_id": sid,
                        "arm_id": aid,
                        "procedure": proc,
                        "time_day": td,
                        "imputed_primary": round(val, 4),
                        "imputed_proc_mean_alt": round(pmean, 4),
                        "imputation_rule": rule,
                    }
                )

    audit_df = pd.DataFrame(audit_rows)
    return out, audit_df


def prepare_gate2b_data(
    master_csv: str | Path = "data/real/rct_longitudinal_master.csv",
    meds_mode: str = "postop_zero_anchor",
    all_missing_postop_strategy: str = "zero",
    exclude_studies: Optional[Iterable[str]] = None,
    include_designs: Optional[Iterable[str]] = None,
    p_sub: float = DEFAULT_P_SUB,
    beta_med: float = DEFAULT_BETA_MED,
    write_audit: bool = False,
) -> Dict[str, Any]:
    """Load frozen master CSV and prepare JAX-ready arrays for hierarchical Bayesian fitting."""
    df = pd.read_csv(master_csv, dtype={"pmid": str})

    if exclude_studies:
        excl_set = set(exclude_studies)
        df = df[~df["study_id"].isin(excl_set)].copy()

    if include_designs:
        des_set = set(include_designs)
        df = df[df["design"].isin(des_set)].copy()

    if meds_mode == "complete_meds_arms_only":
        post_complete_arms = []
        for aid, grp in df.groupby("arm_id"):
            post = grp[grp["time_day"] > 0]
            if not post.empty and post["meds_mean"].notna().all():
                post_complete_arms.append(aid)
        df = df[df["arm_id"].isin(post_complete_arms)].copy()

    df_imp, audit_df = _impute_postop_meds(
        df,
        meds_mode=meds_mode,
        all_missing_postop_strategy=all_missing_postop_strategy,
    )
    if write_audit:
        out_dir = Path("outputs/gate2b")
        out_dir.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(out_dir / "meds_imputation_audit.csv", index=False)

    # Arm-level metadata (one row per arm)
    arm_meta = (
        df_imp.sort_values(["study_id", "arm_id", "time_day"])
        .groupby("arm_id", as_index=False)
        .first()
        .sort_values(["study_id", "arm_id"])
        .reset_index(drop=True)
    )
    arm_ids = arm_meta["arm_id"].tolist()
    arm_to_idx = {aid: i for i, aid in enumerate(arm_ids)}

    study_ids = sorted(arm_meta["study_id"].unique().tolist())
    study_to_idx = {sid: i for i, sid in enumerate(study_ids)}
    arm_study_idx = np.array([study_to_idx[s] for s in arm_meta["study_id"]], dtype=int)

    # Baseline R_TM anchored strictly at baseline_meds_at_iop_measurement
    r_tm_arm = np.array(
        [
            compute_baseline_rtm(
                float(row["baseline_iop_mean"]),
                n_med_baseline=float(row["baseline_meds_at_iop_measurement"]),
                q_in_0=DEFAULT_Q_IN_0,
                q_u=DEFAULT_Q_U,
                p_ev=DEFAULT_P_EV,
                beta_med=beta_med,
            )
            for _, row in arm_meta.iterrows()
        ],
        dtype=float,
    )
    arm_meta["r_tm_est"] = r_tm_arm
    arm_meta["arm_idx"] = np.arange(len(arm_meta))
    arm_meta["study_idx"] = arm_study_idx

    proc_idx_arm = np.array([PROC_TO_IDX[p] for p in arm_meta["procedure"]], dtype=int)
    mmc_arm = arm_meta["mmc_conc_mg_ml"].to_numpy(dtype=float)
    is_inj_arm = (arm_meta["mmc_route"].astype(str) == "Injection").to_numpy(dtype=float)

    # Postoperative observations (t > 0)
    post = df_imp[df_imp["time_day"] > 0.0].copy()
    post["arm_idx"] = post["arm_id"].map(arm_to_idx)
    post["study_idx"] = post["study_id"].map(study_to_idx)
    post["iop_se"] = post["iop_sd"].astype(float) / np.sqrt(post["n_at_timepoint"].astype(float))
    post = post.sort_values(["arm_idx", "time_day"]).reset_index(drop=True)

    return {
        "meds_mode": meds_mode,
        "all_missing_postop_strategy": all_missing_postop_strategy,
        "p_sub": float(p_sub),
        "beta_med": float(beta_med),
        "n_studies": len(study_ids),
        "n_arms": len(arm_ids),
        "n_obs": len(post),
        "study_ids": study_ids,
        "arm_ids": arm_ids,
        "arm_meta": arm_meta,
        "post_df": post,
        "audit_df": audit_df,
        "arm_study_idx": jnp.array(arm_study_idx),
        "r_tm_arm": jnp.array(r_tm_arm),
        "proc_idx_arm": jnp.array(proc_idx_arm),
        "mmc_arm": jnp.array(mmc_arm),
        "is_inj_arm": jnp.array(is_inj_arm),
        "r_preserflo": float(get_device_resistance("PreserFlo")),
        "r_xen45": float(get_device_resistance("XEN45")),
        "r_xen63": float(get_device_resistance("XEN63")),
        "obs_arm_idx": jnp.array(post["arm_idx"].to_numpy(dtype=int)),
        "obs_study_idx": jnp.array(post["study_idx"].to_numpy(dtype=int)),
        "obs_t": jnp.array(post["time_day"].to_numpy(dtype=float)),
        "obs_iop": jnp.array(post["iop_mean"].to_numpy(dtype=float)),
        "obs_se": jnp.array(post["iop_se"].to_numpy(dtype=float)),
        "obs_meds": jnp.array(post["meds_imputed"].to_numpy(dtype=float)),
    }


def main() -> None:
    d_primary = prepare_gate2b_data(meds_mode="postop_zero_anchor", write_audit=True)
    d_unadj = prepare_gate2b_data(meds_mode="unadjusted_postop")
    d_comp = prepare_gate2b_data(meds_mode="complete_meds_arms_only")
    summary = {
        "primary": {
            "n_studies": d_primary["n_studies"],
            "n_arms": d_primary["n_arms"],
            "n_obs": d_primary["n_obs"],
            "n_imputed_rows": len(d_primary["audit_df"]),
            "rule_counts": d_primary["audit_df"]["imputation_rule"].value_counts().to_dict(),
        },
        "unadjusted_postop": {"n_studies": d_unadj["n_studies"], "n_arms": d_unadj["n_arms"], "n_obs": d_unadj["n_obs"]},
        "complete_meds_arms_only": {"n_studies": d_comp["n_studies"], "n_arms": d_comp["n_arms"], "n_obs": d_comp["n_obs"]},
    }
    Path("outputs/gate2b/meds_modes_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
