"""End-to-end modeling, 2026 holdout audit, 2031 anchored forecast, and €50M portfolio analysis.

Run from the article directory or repo root:
    SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk \
    conda run -n the_roads_have_to_hold python articles/the_roads_have_to_hold/src/run_pipeline.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import arviz as az
import lightgbm as lgb
import numpy as np
import pandas as pd
import pymc as pm
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.linear_model import Ridge

ARTICLE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARTICLE_DIR))

from src.data import ruc_per_km
from src.model import (
    FAMILIES,
    REGIONS,
    RoadEncoder,
    build_deterioration_model,
    extract_global_draws,
    forecast_anchored,
    predict_unseen_segments,
)


def make_design_matrix(df: pd.DataFrame, enc: RoadEncoder) -> pd.DataFrame:
    """Shared feature table for OLS and LightGBM baselines (identical info to Bayesian model)."""
    X = pd.DataFrame({
        "age": df["age_at_survey"].to_numpy(dtype=float),
        "log_age": np.log(df["age_at_survey"].to_numpy(dtype=float)),
        "heavy_z": enc.encode_heavy(df),
        "frost": df["frost"].to_numpy(dtype=float),
    }, index=df.index)
    for fam in enc.families:
        X[f"fam_{fam}"] = (df["family"] == fam).astype(float)
    for reg in enc.regions:
        X[f"reg_{reg}"] = (df["regioon_nimi"] == reg).astype(float)
    for rc in enc.road_classes:
        X[f"cls_{rc}"] = (df["road_class"] == rc).astype(float)
    return X


def fit_and_predict_ols(train: pd.DataFrame, test: pd.DataFrame, enc: RoadEncoder) -> dict[str, np.ndarray]:
    """Log-linear OLS baseline with per-family residual SD for intervals & threshold probabilities."""
    X_tr = make_design_matrix(train, enc)
    X_te = make_design_matrix(test, enc)
    y_tr = np.log(train["iri"].to_numpy(dtype=float))

    ols = Ridge(alpha=1e-6, fit_intercept=True)
    ols.fit(X_tr, y_tr)
    mu_tr = ols.predict(X_tr)
    mu_te = ols.predict(X_te)

    # Family-specific residual SD
    resid = y_tr - mu_tr
    fam_sd = {}
    for fam in enc.families:
        m = train["family"].to_numpy() == fam
        fam_sd[fam] = float(np.std(resid[m], ddof=1))
    sd_te = test["family"].map(fam_sd).to_numpy(dtype=float)

    pred_med = np.exp(mu_te)
    q10 = np.exp(mu_te + norm.ppf(0.10) * sd_te)
    q90 = np.exp(mu_te + norm.ppf(0.90) * sd_te)
    p_crit = 1.0 - norm.cdf((np.log(test["iri_crit"].to_numpy(dtype=float)) - mu_te) / sd_te)

    # Counterfactual +5 years
    test5 = test.copy()
    test5["age_at_survey"] = test5["age_at_survey"] + 5.0
    mu_te5 = ols.predict(make_design_matrix(test5, enc))
    delta_5yr = np.exp(mu_te5) - pred_med

    return {
        "pred_median": pred_med,
        "q10": q10,
        "q90": q90,
        "p_crit": np.clip(p_crit, 1e-6, 1.0 - 1e-6),
        "delta_5yr_median": delta_5yr,
        "mu_log": mu_te,
        "sd_log": sd_te,
    }


def fit_and_predict_lgbm(train: pd.DataFrame, test: pd.DataFrame, enc: RoadEncoder) -> dict[str, np.ndarray]:
    """LightGBM suite: dedicated median regressor, q10/q90 quantile regressors, and critical classifier."""
    X_tr = make_design_matrix(train, enc)
    X_te = make_design_matrix(test, enc)
    y_tr = train["iri"].to_numpy(dtype=float)
    y_crit_tr = train["is_critical"].to_numpy(dtype=int)

    common = dict(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    m_med = lgb.LGBMRegressor(objective="regression_l1", **common)
    m_med.fit(X_tr, y_tr)
    pred_med = np.clip(m_med.predict(X_te), 0.2, None)

    m_q10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **common)
    m_q10.fit(X_tr, y_tr)
    q10 = np.clip(m_q10.predict(X_te), 0.2, None)

    m_q90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **common)
    m_q90.fit(X_tr, y_tr)
    q90 = np.maximum(m_q90.predict(X_te), q10 + 0.05)

    # Give classifier the maintenance group's official threshold so it has full information
    X_tr_c = X_tr.copy()
    X_te_c = X_te.copy()
    X_tr_c["iri_crit"] = train["iri_crit"].to_numpy(dtype=float)
    X_te_c["iri_crit"] = test["iri_crit"].to_numpy(dtype=float)
    m_clf = lgb.LGBMClassifier(objective="binary", **common)
    m_clf.fit(X_tr_c, y_crit_tr)
    p_crit = np.clip(m_clf.predict_proba(X_te_c)[:, 1], 1e-6, 1.0 - 1e-6)

    # Counterfactual +5 years
    test5 = test.copy()
    test5["age_at_survey"] = test5["age_at_survey"] + 5.0
    pred_med5 = np.clip(m_med.predict(make_design_matrix(test5, enc)), 0.2, None)
    delta_5yr = pred_med5 - pred_med

    return {
        "pred_median": pred_med,
        "q10": q10,
        "q90": q90,
        "p_crit": p_crit,
        "delta_5yr_median": delta_5yr,
    }


def calibration_slope(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Logistic recalibration slope: logit(P(y=1)) = a + b * logit(p_pred)."""
    p_c = np.clip(p_pred, 1e-5, 1.0 - 1e-5)
    lp = logit(p_c)
    y = y_true.astype(float)

    def nll(theta: np.ndarray) -> float:
        eta = theta[0] + theta[1] * lp
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    res = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
    return float(res.x[1])


def realised_excess_ruc_1yr(df: pd.DataFrame) -> np.ndarray:
    """Realised annual excess road-user cost (EUR/yr) from measured IRI above post-repair fresh IRI."""
    c_obs = ruc_per_km(
        df["iri"].to_numpy(dtype=float),
        df["share_sapa"].to_numpy(dtype=float),
        df["share_vaab"].to_numpy(dtype=float),
        df["share_ar"].to_numpy(dtype=float),
    )
    c_fresh = ruc_per_km(
        df["repair_fresh_iri"].to_numpy(dtype=float),
        df["share_sapa"].to_numpy(dtype=float),
        df["share_vaab"].to_numpy(dtype=float),
        df["share_ar"].to_numpy(dtype=float),
    )
    ann_vkm = df["kal"].to_numpy(dtype=float) * 365.0 * (df["pikkus"].to_numpy(dtype=float) / 1000.0)
    return np.maximum(c_obs - c_fresh, 0.0) * ann_vkm


def budget_frontier(
    df: pd.DataFrame,
    scores: dict[str, np.ndarray],
    value_col: np.ndarray,
    max_budget_eur: float = 100e6,
    step_eur: float = 2e6,
) -> pd.DataFrame:
    """Evaluate cumulative benefit and selected network stats along each ranking up to max_budget_eur."""
    cost = df["repair_cost_eur"].to_numpy(dtype=float)
    length_km = df["pikkus"].to_numpy(dtype=float) / 1000.0
    aadt = df["kal"].to_numpy(dtype=float)

    budgets = np.arange(0.0, max_budget_eur + 1.0, step_eur)
    rows = []
    for name, sc in scores.items():
        order = np.argsort(-sc)
        c_cum = np.cumsum(cost[order])
        v_cum = np.cumsum(value_col[order])
        l_cum = np.cumsum(length_km[order])
        vkm_cum = np.cumsum(aadt[order] * length_km[order])
        for b in budgets:
            k = int(np.searchsorted(c_cum, b, side="right"))
            if k == 0:
                rows.append({
                    "ranking": name, "budget_meur": b / 1e6,
                    "benefit_meur": 0.0, "km": 0.0, "mean_aadt": 0.0,
                })
            else:
                rows.append({
                    "ranking": name,
                    "budget_meur": b / 1e6,
                    "benefit_meur": float(v_cum[k - 1] / 1e6),
                    "km": float(l_cum[k - 1]),
                    "mean_aadt": float(vkm_cum[k - 1] / l_cum[k - 1]),
                })
    return pd.DataFrame(rows)


def main() -> None:
    res_dir = ARTICLE_DIR / "results"
    res_dir.mkdir(exist_ok=True)

    df_all = pd.read_parquet(ARTICLE_DIR / "data" / "estonia_roads.parquet")
    n_raw = len(df_all)
    n_cobble = int((df_all["family"] == "other").sum())
    df = df_all[df_all["family"] != "other"].reset_index(drop=True)

    train = df[df["iriaasta"] <= 2025].reset_index(drop=True)
    test = df[df["iriaasta"] == 2026].reset_index(drop=True)
    print(f"Total register: {n_raw:,} (excluded {n_cobble} cobblestone) -> modeled: {len(df):,}")
    print(f"Train (<=2025): {len(train):,} | Held-out test (2026): {len(test):,}")

    enc = RoadEncoder.fit(train)

    # 1. Fit Bayesian pymc.dims model on <=2025 waves (or load cached global draws if --reuse-fit)
    draws_path = res_dir / "posterior_global_draws.npz"
    summ_path = res_dir / "posterior_summary.csv"
    reuse_fit = "--reuse-fit" in sys.argv and draws_path.exists() and summ_path.exists()

    if reuse_fit:
        print("\n--- Reusing cached global posterior draws ---")
        draws = {k: np.asarray(v) for k, v in np.load(draws_path).items()}
        summ = pd.read_csv(summ_path, index_col=0)
        prev_meta = json.loads((res_dir / "fit_meta.json").read_text()) if (res_dir / "fit_meta.json").exists() else {}
        fit_sec = float(prev_meta.get("fit_seconds", 0.0))
        divs = int(prev_meta.get("divergences", 0))
        max_rhat = float(summ["r_hat"].max())
        min_ess = float(summ["ess_bulk"].min())
    else:
        print("\n--- Fitting pymc.dims model on <=2025 training waves with nutpie ---")
        t0 = time.time()
        model = build_deterioration_model(train, enc)
        with model:
            idata = pm.sample(
                nuts_sampler="nutpie",
                draws=2000,
                tune=1500,
                chains=4,
                target_accept=0.85,
                progressbar=False,
                random_seed=42,
            )
        fit_sec = time.time() - t0
        print(f"Fit completed in {fit_sec:.1f}s")

        # Save global draws immediately before summary formatting
        draws = extract_global_draws(idata, max_draws=400, seed=42)
        np.savez_compressed(draws_path, **draws)

        global_vars = ["iri0", "r0", "r_fam", "sigma_reg", "u_reg", "u_cls", "b_heavy", "b_frost", "s_eta", "gamma", "sigma"]
        summ = az.summary(idata, var_names=global_vars, kind="all")
        summ.to_csv(summ_path)
        print("\nGlobal posterior summary:")
        print(summ.to_string())

        divs = int(idata.sample_stats["diverging"].sum().item())
        max_rhat = float(summ["r_hat"].max())
        min_ess = float(summ["ess_bulk"].min())
        (res_dir / "fit_meta.json").write_text(
            json.dumps({"fit_seconds": fit_sec, "divergences": divs, "max_rhat": max_rhat, "min_ess_bulk": min_ess}, indent=2),
            encoding="utf-8",
        )
        print(f"\nDiagnostics: divergences={divs}, max_rhat={max_rhat:.3f}, min_ess_bulk={min_ess:.0f}")

    # 2. Held-out 2026 cross-sectional audit (strictly unseen segments, covariates only)
    print("\n--- Running held-out 2026 audit ---")
    pred_bayes = predict_unseen_segments(test, enc, draws, seed=123)
    pred_ols = fit_and_predict_ols(train, test, enc)
    pred_lgb = fit_and_predict_lgbm(train, test, enc)

    y_iri = test["iri"].to_numpy(dtype=float)
    y_crit = test["is_critical"].to_numpy(dtype=int)
    real_ruc = realised_excess_ruc_1yr(test)

    # Also compute expected 1-yr excess RUC from Bayesian unseen predictive (for traffic-weighted ranking check)
    audit_metrics = {}
    for name, p in [("OLS", pred_ols), ("LightGBM", pred_lgb), ("Bayesian (pymc.dims)", pred_bayes)]:
        mae = float(np.mean(np.abs(y_iri - p["pred_median"])))
        cov80 = float(np.mean((y_iri >= p["q10"]) & (y_iri <= p["q90"])))
        brier_vec = (y_crit - p["p_crit"]) ** 2
        brier = float(np.mean(brier_vec))
        cslope = calibration_slope(y_crit, p["p_crit"])
        heal_pct = float(np.mean(p["delta_5yr_median"] < 0) * 100.0)

        # Top-10% ranking by unweighted P(critical)
        k10 = int(0.10 * len(test))
        ord_p = np.argsort(-p["p_crit"])
        top10_crit_share = float(y_crit[ord_p[:k10]].sum() / y_crit.sum())
        top10_ruc_share = float(real_ruc[ord_p[:k10]].sum() / real_ruc.sum())

        # Top-10% ranking by P(critical) * annual traffic (traffic-weighted risk)
        ord_pw = np.argsort(-(p["p_crit"] * test["kal"].to_numpy(dtype=float)))
        top10_pw_ruc_share = float(real_ruc[ord_pw[:k10]].sum() / real_ruc.sum())

        audit_metrics[name] = {
            "mae": mae,
            "cov80": cov80,
            "brier": brier,
            "calib_slope": cslope,
            "heal_5yr_pct": heal_pct,
            "top10_crit_capture": top10_crit_share,
            "top10_ruc_capture_unweighted_rank": top10_ruc_share,
            "top10_ruc_capture_traffic_weighted_rank": top10_pw_ruc_share,
        }
    print("\n2026 Held-out Audit Metrics:")
    print(pd.DataFrame(audit_metrics).T.to_string())

    # Paired Brier difference (Bayesian - LightGBM) and (Bayesian - OLS)
    b_bayes = (y_crit - pred_bayes["p_crit"]) ** 2
    b_lgb = (y_crit - pred_lgb["p_crit"]) ** 2
    b_ols = (y_crit - pred_ols["p_crit"]) ** 2
    diff_lgb = b_bayes - b_lgb
    diff_ols = b_bayes - b_ols
    paired_stats = {
        "bayes_minus_lgb_mean": float(diff_lgb.mean()),
        "bayes_minus_lgb_se": float(diff_lgb.std(ddof=1) / np.sqrt(len(diff_lgb))),
        "bayes_minus_ols_mean": float(diff_ols.mean()),
        "bayes_minus_ols_se": float(diff_ols.std(ddof=1) / np.sqrt(len(diff_ols))),
    }
    print("Paired Brier diffs:", paired_stats)

    # Save audit predictions for plotting calibration curves, realised capture curves, & dot-vs-shape
    audit_df = test[["oid", "tee_number", "tee_nimi", "family", "regioon_nimi", "road_class",
                     "maint_group", "age_at_survey", "kal", "heavy_aadt", "iri", "iri_crit",
                     "is_critical", "pikkus", "repair_fresh_iri", "share_sapa", "share_vaab", "share_ar"]].copy()
    audit_df["real_ruc_1yr"] = real_ruc
    for tag, p in [("ols", pred_ols), ("lgb", pred_lgb), ("bayes", pred_bayes)]:
        audit_df[f"{tag}_med"] = p["pred_median"]
        audit_df[f"{tag}_q10"] = p["q10"]
        audit_df[f"{tag}_q90"] = p["q90"]
        audit_df[f"{tag}_p_crit"] = p["p_crit"]
        audit_df[f"{tag}_d5"] = p["delta_5yr_median"]
    audit_df.to_parquet(res_dir / "audit_2026.parquet", index=False)

    # 3. Full-network anchored 2031 projection (5 years from 2026 snapshot)
    print("\n--- Computing anchored 2031 forecasts across full 126,933-segment network ---")
    fc = forecast_anchored(df, enc, draws, target_year=2031, horizon_years=5, zero_heavy=False, seed=2026)
    fc_no_heavy = forecast_anchored(df, enc, draws, target_year=2031, horizon_years=5, zero_heavy=True, seed=2026)

    fc_df = df[["oid", "tee_number", "tee_nimi", "alguskm", "loppkm", "pikkus", "family",
                "regioon_nimi", "road_class", "maint_group", "iriaasta", "kataasta",
                "age_at_survey", "kal", "heavy_aadt", "frost", "iri", "iri_warn", "iri_crit",
                "is_critical", "repair_cost_eur", "repair_fresh_iri",
                "share_sapa", "share_vaab", "share_ar", "x_3301", "y_3301"]].copy()
    for k, v in fc.items():
        fc_df[k] = v
    fc_df["p_crit_2031_no_heavy"] = fc_no_heavy["p_crit_target"]

    # Static 5-yr avoided RUC (using today's file IRI flat over 5 years — traffic-weighted non-Bayesian baseline!)
    c_today = ruc_per_km(
        fc_df["iri"].to_numpy(dtype=float),
        fc_df["share_sapa"].to_numpy(dtype=float),
        fc_df["share_vaab"].to_numpy(dtype=float),
        fc_df["share_ar"].to_numpy(dtype=float),
    )
    c_fresh = ruc_per_km(
        fc_df["repair_fresh_iri"].to_numpy(dtype=float),
        fc_df["share_sapa"].to_numpy(dtype=float),
        fc_df["share_vaab"].to_numpy(dtype=float),
        fc_df["share_ar"].to_numpy(dtype=float),
    )
    ann_vkm_all = fc_df["kal"].to_numpy(dtype=float) * 365.0 * (fc_df["pikkus"].to_numpy(dtype=float) / 1000.0)
    fc_df["static_avoided_ruc_5yr"] = np.maximum(c_today - c_fresh, 0.0) * ann_vkm_all * 5.0
    fc_df.to_parquet(res_dir / "forecast_2031.parquet", index=False)

    # Silent km & road-class breakdown (exact 100% sum!)
    fc_df["len_km"] = fc_df["pikkus"] / 1000.0
    high_risk = fc_df[fc_df["p_crit_target"] >= 0.50]
    silent = fc_df[(fc_df["is_critical"] == 0) & (fc_df["p_crit_target"] >= 0.50)]
    high_risk_no_heavy = fc_df[fc_df["p_crit_2031_no_heavy"] >= 0.50]

    print("\n--- 2031 High-Risk (>=50% P(critical)) km by road_class ---")
    print("Total >=50% km:", round(high_risk["len_km"].sum(), 1))
    print(high_risk.groupby("road_class")["len_km"].sum().round(1))
    print("\nTotal >=50% km (zero heavy coef):")
    print(high_risk_no_heavy.groupby("road_class")["len_km"].sum().round(1))
    print("\n--- Silent-Risk (acceptable today, >=50% by 2031) km by road_class ---")
    print("Total silent km:", round(silent["len_km"].sum(), 1))
    print(silent.groupby("road_class")["len_km"].sum().round(1))

    # 4. €50M Budget Frontier (4 rankings: Worst-first, Threshold-first, Static benefit/EUR, Bayesian benefit/EUR)
    cost = fc_df["repair_cost_eur"].to_numpy(dtype=float)
    scores_frontier = {
        "Worst first (file IRI)": fc_df["iri"].to_numpy(dtype=float),
        "Threshold first (past critical, roughest)": fc_df["is_critical"].to_numpy(dtype=float) * 100.0 + fc_df["iri"].to_numpy(dtype=float),
        "Static benefit / EUR (file IRI x traffic)": fc_df["static_avoided_ruc_5yr"].to_numpy(dtype=float) / cost,
        "Bayesian benefit / EUR (2026-2031 posterior)": fc_df["exp_avoided_ruc_5yr"].to_numpy(dtype=float) / cost,
    }
    frontier = budget_frontier(fc_df, scores_frontier, fc_df["exp_avoided_ruc_5yr"].to_numpy(dtype=float))
    frontier.to_csv(res_dir / "budget_frontier.csv", index=False)
    print("\n--- €50M Portfolio Comparison (scored on posterior expected 5-yr avoided RUC) ---")
    print(frontier[frontier["budget_meur"] == 50.0].to_string(index=False))

    # Also score the same 4 rankings on STATIC 5-yr avoided RUC (non-circular sensitivity check!)
    frontier_static_val = budget_frontier(fc_df, scores_frontier, fc_df["static_avoided_ruc_5yr"].to_numpy(dtype=float))
    frontier_static_val.to_csv(res_dir / "budget_frontier_static_scored.csv", index=False)
    print("\n--- €50M Portfolio Comparison (scored on static file-IRI 5-yr avoided RUC) ---")
    print(frontier_static_val[frontier_static_val["budget_meur"] == 50.0].to_string(index=False))

    # Save top-level summary metadata JSON
    summary_meta = {
        "n_raw": n_raw,
        "n_cobble_excluded": n_cobble,
        "n_modeled": len(df),
        "total_km": float(fc_df["len_km"].sum()),
        "n_train": len(train),
        "n_test_2026": len(test),
        "train_crit_share": float(train["is_critical"].mean()),
        "test_2026_crit_share": float(test["is_critical"].mean()),
        "overall_crit_share": float(fc_df["is_critical"].mean()),
        "fit_seconds": fit_sec,
        "divergences": divs,
        "max_rhat": max_rhat,
        "min_ess_bulk": min_ess,
        "audit_metrics": audit_metrics,
        "paired_brier": paired_stats,
        "high_risk_2031_km_total": float(high_risk["len_km"].sum()),
        "high_risk_2031_km_by_class": {k: float(v) for k, v in high_risk.groupby("road_class")["len_km"].sum().items()},
        "high_risk_2031_no_heavy_by_class": {k: float(v) for k, v in high_risk_no_heavy.groupby("road_class")["len_km"].sum().items()},
        "silent_2031_km_total": float(silent["len_km"].sum()),
        "silent_2031_km_by_class": {k: float(v) for k, v in silent.groupby("road_class")["len_km"].sum().items()},
    }
    (res_dir / "summary.json").write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")
    print("\nPipeline complete! Saved results to", res_dir)


if __name__ == "__main__":
    main()
