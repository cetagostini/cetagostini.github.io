"""Refit from the committed snapshot and regenerate the audit, forecast, and portfolio results.

Run from the repository root:
    conda run -n when_old_roads_look_fine python articles/when_old_roads_look_fine/src/run_pipeline.py
"""
from __future__ import annotations

import argparse
import json
import sys
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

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
if not __package__:
    sys.path.insert(0, str(ARTICLE_DIR))

from src.data import ruc_per_km
from src.model import (
    RoadEncoder,
    build_deterioration_model,
    cohort_index,
    extract_global_draws,
    forecast_anchored,
    predict_unseen_segments,
)

SNAPSHOT = "data/estonia_roads.parquet"
DRAWS_FILE = "results/posterior_global_draws.npz"
POSTERIOR_TABLE = "results/posterior_summary.csv"
FRONTIER_TABLE = "results/budget_frontier.csv"
STATIC_FRONTIER_TABLE = "results/budget_frontier_static_scored.csv"
SUMMARY_FILE = "results/summary.json"

FIT_INPUTS = (SNAPSHOT, "src/data.py", "src/model.py", "src/run_pipeline.py")
FIT_OUTPUTS = (DRAWS_FILE, POSTERIOR_TABLE, FRONTIER_TABLE, STATIC_FRONTIER_TABLE)

TARGET_YEAR = 2031
COST_HORIZON_YEARS = 5
RISK_THRESHOLD = 0.50
SEED = 42


def _sha256(relative_path: str) -> str:
    with (ARTICLE_DIR / relative_path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def verify_results() -> dict:
    """Load the run summary only if its inputs and release artifacts still match."""
    try:
        summary = json.loads((ARTICLE_DIR / SUMMARY_FILE).read_text(encoding="utf-8"))
        digests = summary.get("sha256", {})
        for path in (*FIT_INPUTS, *FIT_OUTPUTS):
            if path not in digests or digests[path] != _sha256(path):
                raise RuntimeError(f"Missing or mismatched SHA-256 for {path}; rerun the snapshot refit.")
    except FileNotFoundError as exc:
        raise RuntimeError(f"Missing file {exc.filename}; rerun the snapshot refit.") from exc
    return summary


def check_fit(idata) -> dict[str, int | float]:
    """Enforce the release gates on all parameters and chains before thinning."""
    posterior = az.convert_to_dataset(idata["posterior"])
    for name, param in posterior.data_vars.items():
        if not np.isfinite(param.to_numpy()).all():
            raise RuntimeError(f"Nonfinite posterior draws for {name}.")

    def extreme(stats, label, reducer) -> float:
        extrema = []
        for name, param in stats.data_vars.items():
            values = param.to_numpy()
            if not np.isfinite(values).all():
                raise RuntimeError(f"Nonfinite {label} for {name}.")
            extrema.append(reducer(values))
        return float(reducer(extrema))

    sample_stats = idata["sample_stats"]
    diverging = sample_stats["diverging"].to_numpy()
    energy = sample_stats["energy"].transpose("chain", "draw").to_numpy()
    if not np.isfinite(diverging).all() or not np.isfinite(energy).all():
        raise RuntimeError("Nonfinite divergence or energy samples.")

    energy_var = energy.var(axis=1, ddof=1)
    if not np.isfinite(energy_var).all() or np.any(energy_var <= 0.0):
        raise RuntimeError("E-BFMI requires finite, positive energy variance in every chain.")
    bfmi = np.mean(np.diff(energy, axis=1) ** 2, axis=1) / energy_var
    if not np.isfinite(bfmi).all():
        raise RuntimeError("Nonfinite E-BFMI.")

    diagnostics = {
        "divergences": int(np.count_nonzero(diverging)),
        "max_rhat": extreme(az.rhat(posterior), "R-hat", np.max),
        "min_ess_bulk": extreme(az.ess(posterior, method="bulk"), "bulk ESS", np.min),
        "min_ess_tail": extreme(az.ess(posterior, method="tail"), "tail ESS", np.min),
        "min_bfmi": float(bfmi.min()),
    }
    if (
        diagnostics["divergences"] != 0
        or diagnostics["max_rhat"] >= 1.01
        or diagnostics["min_ess_bulk"] < 400
        or diagnostics["min_ess_tail"] < 400
        or diagnostics["min_bfmi"] < 0.30
    ):
        raise RuntimeError(
            "Fit failed the release gates (zero divergences, R-hat < 1.01, "
            f"bulk/tail ESS >= 400, E-BFMI >= 0.30): {diagnostics}"
        )
    return diagnostics


def make_design_matrix(df: pd.DataFrame, enc: RoadEncoder) -> pd.DataFrame:
    """Shared segment-level feature table for OLS and LightGBM."""
    # Unlike the Bayesian model, these benchmarks use heavy traffic for each segment,
    # not the mean of the encoded heavy traffic across its cohort.
    codes, _, log_size = cohort_index(df)
    X = pd.DataFrame({
        "log_size": log_size[codes],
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
    p_crit = norm.sf((np.log(test["iri_crit"].to_numpy(dtype=float)) - mu_te) / sd_te)

    # Counterfactual +5 years
    age5 = X_te["age"] + 5
    mu_te5 = ols.predict(X_te.assign(age=age5, log_age=np.log(age5)))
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
        random_state=SEED,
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

    # Give the classifier the segment's assigned rural critical limit explicitly.
    X_tr_c = X_tr.copy()
    X_te_c = X_te.copy()
    X_tr_c["iri_crit"] = train["iri_crit"].to_numpy(dtype=float)
    X_te_c["iri_crit"] = test["iri_crit"].to_numpy(dtype=float)
    m_clf = lgb.LGBMClassifier(objective="binary", **common)
    m_clf.fit(X_tr_c, y_crit_tr)
    p_crit = np.clip(m_clf.predict_proba(X_te_c)[:, 1], 1e-6, 1.0 - 1e-6)

    # Counterfactual +5 years
    age5 = X_te["age"] + 5
    pred_med5 = np.clip(m_med.predict(X_te.assign(age=age5, log_age=np.log(age5))), 0.2, None)
    delta_5yr = pred_med5 - pred_med

    return {
        "pred_median": pred_med,
        "q10": q10,
        "q90": q90,
        "p_crit": p_crit,
        "delta_5yr_median": delta_5yr,
    }


def reliability_bins(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean predicted and observed prevalence in nonempty probability quantile bins."""
    if len(p) == 0:
        return np.empty(0), np.empty(0)

    # Use interior cutoffs so extrema are included. Equal scores always stay together.
    cutoffs = np.quantile(p, np.arange(1, 10) / 10)
    bins = np.searchsorted(cutoffs, p, side="right")
    counts = np.bincount(bins)
    nonempty = counts > 0
    return (
        np.bincount(bins, weights=p)[nonempty] / counts[nonempty],
        np.bincount(bins, weights=y)[nonempty] / counts[nonempty],
    )


def _logistic_recalibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Fit an intercept and slope against the original probabilities on the logit scale."""
    # Clip only for the logit, not for the audit scores or reliability bins.
    lp = logit(np.clip(p, 1e-5, 1.0 - 1e-5))

    def loss_and_gradient(coef: np.ndarray) -> tuple[float, np.ndarray]:
        eta = coef[0] + coef[1] * lp
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
        residual = expit(eta) - y
        gradient = np.array([residual.mean(), (lp @ residual) / len(y)])
        return float(loss), gradient

    res = minimize(loss_and_gradient, [0.0, 1.0], jac=True, method="BFGS", options={"gtol": 1e-8})
    if not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x).all():
        raise RuntimeError(f"Logistic recalibration did not converge: {res.message}")
    return float(res.x[0]), float(res.x[1])


def realised_excess_ruc_1yr(df: pd.DataFrame) -> np.ndarray:
    """Estimate annual excess user cost from measured IRI and the post-repair reference."""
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


def audit_table(
    train: pd.DataFrame,
    test: pd.DataFrame,
    enc: RoadEncoder,
    draws: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Add covariate-only holdout predictions and measured-IRI cost estimates to all test rows."""
    predictions = {
        "ols": fit_and_predict_ols(train, test, enc),
        "lgb": fit_and_predict_lgbm(train, test, enc),
        "bayes": predict_unseen_segments(test, enc, draws),
    }
    fields = {
        "med": "pred_median",
        "q10": "q10",
        "q90": "q90",
        "p_crit": "p_crit",
        "d5": "delta_5yr_median",
    }
    return test.assign(
        real_ruc_1yr=realised_excess_ruc_1yr(test),
        **{f"{tag}_{col}": pred[field] for tag, pred in predictions.items() for col, field in fields.items()},
    )


def _audit_scores(audit_df: pd.DataFrame) -> tuple[dict[str, dict[str, float]], dict[str, float], int]:
    y_iri = audit_df["iri"].to_numpy(dtype=float)
    y_crit = audit_df["is_critical"].to_numpy(dtype=int)
    real_ruc = audit_df["real_ruc_1yr"].to_numpy()
    aadt = audit_df["kal"].to_numpy(dtype=float)
    n_crit = y_crit.sum()
    total_ruc = real_ruc.sum()
    k10 = len(audit_df) // 10

    audit_metrics = {}
    brier_errors = {}
    for tag, name in [("ols", "OLS"), ("lgb", "LightGBM"), ("bayes", "Bayesian (pymc.dims)")]:
        p = audit_df[f"{tag}_p_crit"].to_numpy()
        brier_errors[tag] = (y_crit - p) ** 2
        intercept, slope = _logistic_recalibration(y_crit, p)
        bin_p, bin_y = reliability_bins(y_crit, p)

        # The capture metrics spend a fixed segment-count budget, unlike reliability bins.
        top10_p = np.argsort(-p)[:k10]
        top10_pw = np.argsort(-(p * aadt))[:k10]
        audit_metrics[name] = {
            "mae": float(np.mean(np.abs(y_iri - audit_df[f"{tag}_med"].to_numpy()))),
            "cov80": float(np.mean((y_iri >= audit_df[f"{tag}_q10"]) & (y_iri <= audit_df[f"{tag}_q90"]))),
            "brier": float(brier_errors[tag].mean()),
            "calib_intercept": intercept,
            "calib_slope": slope,
            "observed_prevalence": float(n_crit / len(y_crit)),
            "predicted_prevalence": float(p.mean()),
            "top_decile_predicted": float(bin_p[-1]),
            "top_decile_observed": float(bin_y[-1]),
            "heal_5yr_pct": float(np.mean(audit_df[f"{tag}_d5"] < 0) * 100.0),
            "top10_crit_capture": float(y_crit[top10_p].sum() / n_crit),
            "top10_ruc_capture_unweighted_rank": float(real_ruc[top10_p].sum() / total_ruc),
            "top10_ruc_capture_traffic_weighted_rank": float(real_ruc[top10_pw].sum() / total_ruc),
        }

    road_codes, roads = pd.factorize(audit_df["tee_number"])
    n_roads = len(roads)
    paired_brier = {}
    for tag in ("lgb", "ols"):
        diff = brier_errors["bayes"] - brier_errors[tag]
        mean = diff.mean()
        cluster_residuals = np.bincount(road_codes, weights=diff - mean)
        # CR1 for a regression on an intercept only: (n - 1)/(n - 1) cancels.
        se = np.sqrt(n_roads / (n_roads - 1)) * np.linalg.norm(cluster_residuals) / len(diff)
        paired_brier[f"bayes_minus_{tag}_mean"] = float(mean)
        paired_brier[f"bayes_minus_{tag}_se"] = float(se)

    return audit_metrics, paired_brier, n_roads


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
    input_digests = {path: _sha256(path) for path in FIT_INPUTS}
    df_all = pd.read_parquet(ARTICLE_DIR / SNAPSHOT)
    n_raw = len(df_all)
    df = df_all.loc[df_all["family"] != "other"].reset_index(drop=True)
    del df_all

    train = df.loc[df["iriaasta"] <= 2025]
    test = df.loc[df["iriaasta"] == 2026]
    print(f"Register: {n_raw:,} rows, {n_raw - len(df)} cobblestone excluded, {len(df):,} modeled.")
    print(f"Train (<=2025): {len(train):,} | Held-out test (2026): {len(test):,}")

    enc = RoadEncoder.fit(train)

    print("\n--- Fitting the cohort model with nutpie ---")
    start = perf_counter()
    model = build_deterioration_model(train, enc)
    with model:
        idata = pm.sample(
            nuts_sampler="nutpie",
            draws=4000,
            tune=1500,
            chains=4,
            target_accept=0.90,
            progressbar=False,
            random_seed=SEED,
        )
    fit_sec = perf_counter() - start
    diagnostics = check_fit(idata)
    n_chains = int(idata["posterior"].sizes["chain"])
    n_draws_per_chain = int(idata["posterior"].sizes["draw"])
    print(f"Fit completed in {fit_sec:.1f}s ({n_chains} chains × {n_draws_per_chain} draws).")
    print("Full posterior diagnostics:", diagnostics)

    draws = extract_global_draws(idata, max_draws=400, seed=SEED)
    global_vars = [
        "iri0", "r0", "r_fam", "sigma_reg", "u_reg", "u_cls",
        "b_heavy", "b_frost", "b_size", "rho", "s_eta", "gamma", "sigma",
    ]
    posterior_summary = az.summary(
        idata, var_names=global_vars, kind="all", ci_prob=0.89, ci_kind="eti", round_to="none",
    )
    del idata, model
    print("\nGlobal posterior summary:\n", posterior_summary.to_string())

    print("\n--- Running the covariate-only 2026 holdout audit ---")
    audit_df = audit_table(train, test, enc, draws)
    audit_metrics, paired_brier, n_test_roads = _audit_scores(audit_df)
    test_ruc = float(audit_df["real_ruc_1yr"].sum())
    del audit_df
    print(pd.DataFrame(audit_metrics).T.to_string())
    print(f"Paired Brier differences (CR1 SEs, {n_test_roads} road clusters):", paired_brier)
    print(f"Annual excess user cost estimated from 2026 IRI: €{test_ruc:,.0f} (not observed expenditure).")

    print(f"\n--- Anchored {TARGET_YEAR} no-resurfacing scenario across {len(df):,} segments ---")
    forecast = forecast_anchored(
        df, enc, draws, target_year=TARGET_YEAR, horizon_years=COST_HORIZON_YEARS, n_chains=n_chains,
    )
    p_crit_by_chain = forecast.pop("p_crit_by_chain")
    p_crit_no_heavy = forecast_anchored(
        df, enc, draws, target_year=TARGET_YEAR, horizon_years=0, zero_heavy=True,
    )["p_crit_target"]
    fc_df = df.assign(**forecast)

    length_km = fc_df["pikkus"] / 1000.0
    classes = fc_df["road_class"]
    acceptable = fc_df["is_critical"].to_numpy() == 0
    high_risk = fc_df["p_crit_target"].to_numpy() >= RISK_THRESHOLD
    high_risk_no_heavy = p_crit_no_heavy >= RISK_THRESHOLD
    silent = acceptable & high_risk
    silent_km_by_chain = [
        float(length_km[acceptable & (chain_p >= RISK_THRESHOLD)].sum()) for chain_p in p_crit_by_chain
    ]

    def km_by_class(km: pd.Series) -> dict[str, float]:
        return km.groupby(classes).sum().reindex(enc.road_classes, fill_value=0.0).to_dict()

    high_risk_by_class = km_by_class(length_km[high_risk])
    silent_by_class = km_by_class(length_km[silent])
    no_heavy_by_class = km_by_class(length_km[high_risk_no_heavy])
    print(f"High-risk km by class (P(critical) >= {RISK_THRESHOLD:.0%}):", high_risk_by_class)
    print("High-risk km by class with the heavy-traffic coefficient set to zero:", no_heavy_by_class)
    print("Silent-risk km by class:", silent_by_class)
    print(
        f"Silent-risk km range across chains: {min(silent_km_by_chain):,.1f}–"
        f"{max(silent_km_by_chain):,.1f} km (Monte Carlo sensitivity, not a population interval)."
    )

    # The static budget score holds the measured, possibly older, file IRI flat.
    annual_file_ruc = realised_excess_ruc_1yr(fc_df)
    static_value = annual_file_ruc * COST_HORIZON_YEARS
    expected_value = fc_df["exp_avoided_ruc_5yr"].to_numpy()
    cost = fc_df["repair_cost_eur"].to_numpy(dtype=float)
    iri = fc_df["iri"].to_numpy(dtype=float)
    scores_frontier = {
        "Worst first (file IRI)": iri,
        "Threshold first (past critical, roughest)": fc_df["is_critical"].to_numpy() * 100.0 + iri,
        "Static benefit / EUR (file IRI x traffic)": static_value / cost,
        "Bayesian benefit / EUR (2026-2031 posterior)": expected_value / cost,
    }
    frontier = budget_frontier(fc_df, scores_frontier, expected_value)
    frontier_static = budget_frontier(fc_df, scores_frontier, static_value)

    # A recorded count may describe both carriageways. Change user exposure only:
    # keep the fitted wear, repair specifications and rural thresholds fixed.
    directions = fc_df.groupby(
        ["tee_number", "alguskm", "loppkm", "kal"], sort=False
    )["soidutee_nr"].transform("nunique").to_numpy()
    shared_value = expected_value / directions
    shared = budget_frontier(
        fc_df,
        {"static": static_value / directions / cost, "projected": shared_value / cost},
        shared_value, max_budget_eur=50e6, step_eur=50e6,
    )
    shared_benefits = shared.loc[shared["budget_meur"] == 50].set_index("ranking")["benefit_meur"]
    print("€50M benefit (millions), splitting traffic across matching carriageways:", shared_benefits.to_dict())
    print("\n--- €50M portfolios scored on modeled five-year avoided user cost ---")
    print(frontier.loc[frontier["budget_meur"] == 50.0].to_string(index=False))
    print("\n--- Same rankings scored on static file-IRI cost estimates ---")
    print(frontier_static.loc[frontier_static["budget_meur"] == 50.0].to_string(index=False))

    summary = {
        "n_raw": n_raw,
        "n_cobble_excluded": n_raw - len(df),
        "n_modeled": len(df),
        "total_km": float(length_km.sum()),
        "total_km_by_class": km_by_class(length_km),
        "n_train": len(train),
        "n_test_2026": len(test),
        "n_test_2026_roads": n_test_roads,
        "train_crit_share": float(train["is_critical"].mean()),
        "test_2026_crit_share": float(test["is_critical"].mean()),
        "overall_crit_share": float(df["is_critical"].mean()),
        "fit_seconds": fit_sec,
        "n_chains": n_chains,
        "n_draws_per_chain": n_draws_per_chain,
        "n_prediction_draws": len(draws["r0"]),
        **diagnostics,
        "audit_metrics": audit_metrics,
        "paired_brier": paired_brier,
        "test_2026_excess_ruc_eur": test_ruc,
        "snapshot_excess_ruc_eur_per_year": float(annual_file_ruc.sum()),
        "shared_traffic_sensitivity": {
            "n_segments": int(np.count_nonzero(directions > 1)),
            "benefit_meur_at_50m": shared_benefits.to_dict(),
        },
        "high_risk_2031_km_total": float(length_km[high_risk].sum()),
        "high_risk_2031_km_by_class": high_risk_by_class,
        "high_risk_2031_no_heavy_by_class": no_heavy_by_class,
        "silent_2031_km_total": float(length_km[silent].sum()),
        "silent_2031_km_by_class": silent_by_class,
        "silent_2031_km_by_chain": silent_km_by_chain,
    }

    summary_path = ARTICLE_DIR / SUMMARY_FILE
    summary_path.parent.mkdir(exist_ok=True)
    np.savez_compressed(ARTICLE_DIR / DRAWS_FILE, **draws)
    posterior_summary.to_csv(ARTICLE_DIR / POSTERIOR_TABLE)
    frontier.to_csv(ARTICLE_DIR / FRONTIER_TABLE, index=False)
    frontier_static.to_csv(ARTICLE_DIR / STATIC_FRONTIER_TABLE, index=False)
    summary["sha256"] = {**input_digests, **{path: _sha256(path) for path in FIT_OUTPUTS}}
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\nPipeline complete. Wrote the results manifest to", summary_path)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
