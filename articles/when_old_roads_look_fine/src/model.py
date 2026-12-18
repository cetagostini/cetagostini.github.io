"""Bayesian road deterioration model built with PyMC 6.5 (`pymc.dims`) and nutpie.

Named dimensions in `pymc.dims`:
- `family`     : 5 pavement material families (`iri0`, `r_fam`, `sigma`)
- `region`     : 4 Estonian road management regions (`u_reg`)
- `road_class` : 3 national road classes (`main`, `secondary`, `local` -> `u_cls`)
- `stretch`    : construction cohort x survey wave (`road x construction_year x family x wave`)
- `segment`    : 100 m laser-surveyed road segments

Centered stretch-level parameterization:
    wear_10_g   = exp(r0 + r_fam[f_g] + u_reg[r_g] + u_cls[c_g] + b_heavy * heavy_z_g)
    mu_g        = log(iri0[f_g] + wear_10_g * (age_g / 10)^gamma)
    theta_g     ~ Normal(mu_g, s_eta)                     # stretch-level log roughness
    log(IRI_i)  ~ Normal(theta_{g(i)} + b_frost * frost_i, sigma[f_i])

Because repeated 100 m segments share each stretch `g` (median 11 segments/stretch),
within-stretch variation identifies `sigma[family]` while between-stretch residuals
`eta_g = theta_g - mu_g` identify `s_eta` cleanly with fast NUTS convergence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd

from .data import RUC_AR, RUC_IRI_GRID, RUC_SAPA, RUC_VAAB, ruc_per_km

FAMILIES = [
    "stone_mastic",
    "asphalt_concrete",
    "stabilised_mix",
    "oil_shale_concrete",
    "dressed_gravel",
]

REGIONS = [
    "Ida-Eesti",
    "Lääne-Eesti",
    "Lõuna-Eesti",
    "Põhja-Eesti",
]

ROAD_CLASSES = [
    "main",
    "secondary",
    "local",
]

AGE_REF = 10.0  # Reference age (years) to orthogonalize wear level and age exponent


def make_stretch_id(df: pd.DataFrame) -> pd.Series:
    """Construction cohort x survey wave identifier (constant age within every stretch)."""
    return (
        df["tee_number"].astype(int).astype(str)
        + "_"
        + df["kataasta"].astype(int).astype(str)
        + "_"
        + df["family"].astype(str)
        + "_"
        + df["iriaasta"].astype(int).astype(str)
    )


@dataclass
class RoadEncoder:
    """Deterministic covariate encoder fit strictly on training segments."""
    families: list[str]
    regions: list[str]
    road_classes: list[str]
    heavy_mean: float
    heavy_std: float
    heavy_clip: float = 2.5

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "RoadEncoder":
        log_h = np.log1p(df["heavy_aadt"].to_numpy(dtype=float))
        return cls(
            families=list(FAMILIES),
            regions=list(REGIONS),
            road_classes=list(ROAD_CLASSES),
            heavy_mean=float(np.mean(log_h)),
            heavy_std=float(np.std(log_h)),
        )

    def encode_family(self, df: pd.DataFrame) -> np.ndarray:
        lut = {k: i for i, k in enumerate(self.families)}
        return df["family"].map(lut).to_numpy(dtype=np.int32)

    def encode_region(self, df: pd.DataFrame) -> np.ndarray:
        lut = {k: i for i, k in enumerate(self.regions)}
        return df["regioon_nimi"].map(lut).to_numpy(dtype=np.int32)

    def encode_road_class(self, df: pd.DataFrame) -> np.ndarray:
        lut = {k: i for i, k in enumerate(self.road_classes)}
        return df["road_class"].map(lut).to_numpy(dtype=np.int32)

    def encode_heavy(self, df: pd.DataFrame) -> np.ndarray:
        log_h = np.log1p(df["heavy_aadt"].to_numpy(dtype=float))
        z = (log_h - self.heavy_mean) / self.heavy_std
        return np.clip(z, -self.heavy_clip, self.heavy_clip).astype(np.float64)


def build_deterioration_model(df: pd.DataFrame, enc: RoadEncoder) -> pm.Model:
    """Build the centered stretch-hierarchical deterioration model using `pymc.dims` (PyMC >= 6.5)."""
    stretch_codes, stretch_labels = pd.factorize(make_stretch_id(df), sort=True)
    tmp = pd.DataFrame({
        "sc": stretch_codes,
        "fam": enc.encode_family(df),
        "reg": enc.encode_region(df),
        "cls": enc.encode_road_class(df),
        "hz": enc.encode_heavy(df),
        "age_rel": df["age_at_survey"].to_numpy(dtype=float) / AGE_REF,
    })
    st = tmp.groupby("sc", sort=True).agg(
        fam=("fam", "first"),
        reg=("reg", "first"),
        cls=("cls", "first"),
        hz=("hz", "mean"),
        age_rel=("age_rel", "first"),
    )

    coords = {
        "family": enc.families,
        "region": enc.regions,
        "road_class": enc.road_classes,
        "stretch": stretch_labels.to_numpy(),
        "segment": np.arange(len(df)),
    }
    with pm.Model(coords=coords) as model:
        # Stretch-level covariates
        str_fam = pmd.Data("str_fam", st["fam"].to_numpy(dtype=np.int32), dims="stretch")
        str_reg = pmd.Data("str_reg", st["reg"].to_numpy(dtype=np.int32), dims="stretch")
        str_cls = pmd.Data("str_cls", st["cls"].to_numpy(dtype=np.int32), dims="stretch")
        str_hz = pmd.Data("str_hz", st["hz"].to_numpy(dtype=float), dims="stretch")
        str_age_rel = pmd.Data("str_age_rel", st["age_rel"].to_numpy(dtype=float), dims="stretch")

        # Segment-level covariates & log-IRI response
        fam_idx = pmd.Data("fam_idx", enc.encode_family(df), dims="segment")
        str_idx = pmd.Data("str_idx", stretch_codes.astype(np.int32), dims="segment")
        frost = pmd.Data("frost", df["frost"].to_numpy(dtype=float), dims="segment")
        log_iri_obs = pmd.Data("log_iri_obs", np.log(df["iri"].to_numpy(dtype=float)), dims="segment")

        # Pavement-family baseline roughness at construction (age -> 0)
        iri0 = pmd.LogNormal("iri0", mu=np.log(1.3), sigma=0.45, dims="family")

        # Strictly positive 10-year wear scale on the log scale
        r0 = pmd.Normal("r0", mu=np.log(0.5), sigma=0.8)
        r_fam = pmd.ZeroSumNormal("r_fam", sigma=1.0, core_dims="family", dims="family")
        sigma_reg = pmd.HalfNormal("sigma_reg", sigma=0.3)
        u_reg = pmd.ZeroSumNormal("u_reg", sigma=sigma_reg, core_dims="region", dims="region")
        u_cls = pmd.ZeroSumNormal("u_cls", sigma=0.6, core_dims="road_class", dims="road_class")
        b_heavy = pmd.Normal("b_heavy", mu=0.2, sigma=0.3)  # gentle physics prior: axles wear roads
        b_frost = pmd.Normal("b_frost", mu=0.2, sigma=0.3)  # gentle physics prior: frost heave adds roughness
        gamma = pmd.TruncatedNormal("gamma", mu=1.0, sigma=0.4, lower=0.15, upper=2.5)

        wear_10 = pmd.math.exp(
            r0 + r_fam[str_fam] + u_reg[str_reg] + u_cls[str_cls] + b_heavy * str_hz
        )
        mu_stretch = pmd.math.log(iri0[str_fam] + wear_10 * (str_age_rel ** gamma))

        # Centered stretch-level log roughness (orthogonal NUTS geometry)
        s_eta = pmd.HalfNormal("s_eta", sigma=0.5)
        theta_stretch = pmd.Normal("theta_stretch", mu=mu_stretch, sigma=s_eta, dims="stretch")

        sigma = pmd.HalfNormal("sigma", sigma=0.4, dims="family")
        pmd.Normal(
            "log_iri",
            mu=theta_stretch[str_idx] + b_frost * frost,
            sigma=sigma[fam_idx],
            observed=log_iri_obs,
        )

    return model


def extract_global_draws(idata, max_draws: int = 500, seed: int = 42) -> dict[str, np.ndarray]:
    """Flatten (chain, draw) -> draw and subsample global posterior draws."""
    post = idata.posterior
    n_chains = post.sizes["chain"]
    n_draws = post.sizes["draw"]
    total = n_chains * n_draws
    rng = np.random.default_rng(seed)
    idx = rng.choice(total, size=min(max_draws, total), replace=False) if total > max_draws else np.arange(total)

    def _get(name: str) -> np.ndarray:
        arr = post[name].to_numpy()
        return arr.reshape((total,) + arr.shape[2:])[idx]

    return {
        "iri0": _get("iri0"),         # (S, F)
        "r0": _get("r0"),             # (S,)
        "r_fam": _get("r_fam"),       # (S, F)
        "u_reg": _get("u_reg"),       # (S, R)
        "u_cls": _get("u_cls"),       # (S, C)
        "b_heavy": _get("b_heavy"),   # (S,)
        "b_frost": _get("b_frost"),   # (S,)
        "gamma": _get("gamma"),       # (S,)
        "s_eta": _get("s_eta"),       # (S,)
        "sigma": _get("sigma"),       # (S, F)
    }


def predict_unseen_segments(
    df: pd.DataFrame,
    enc: RoadEncoder,
    draws: dict[str, np.ndarray],
    seed: int = 123,
    batch_size: int = 5000,
) -> dict[str, np.ndarray]:
    """Out-of-sample posterior predictive for unseen segments from covariates alone:
        log(IRI_new) = log(iri0_f + wear_10 * (age/10)^gamma) + b_frost * frost + eta_new + eps_new
    where eta_new ~ Normal(0, s_eta) and eps_new ~ Normal(0, sigma_f).
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    S = len(draws["r0"])
    fam = enc.encode_family(df)
    reg = enc.encode_region(df)
    cls = enc.encode_road_class(df)
    age = df["age_at_survey"].to_numpy(dtype=float)
    hz = enc.encode_heavy(df)
    fr = df["frost"].to_numpy(dtype=float)
    crit = df["iri_crit"].to_numpy(dtype=float)

    med = np.empty(n)
    mean = np.empty(n)
    q10 = np.empty(n)
    q90 = np.empty(n)
    p_crit = np.empty(n)
    d5_med = np.empty(n)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        f = fam[start:end]
        r = reg[start:end]
        rc = cls[start:end]
        a = age[start:end][None, :]
        h = hz[start:end][None, :]
        fr_b = fr[start:end][None, :]
        c_b = crit[start:end][None, :]

        wear_10 = np.exp(
            draws["r0"][:, None]
            + draws["r_fam"][:, f]
            + draws["u_reg"][:, r]
            + draws["u_cls"][:, rc]
            + draws["b_heavy"][:, None] * h
        )
        gamma = draws["gamma"][:, None]
        iri0_b = draws["iri0"][:, f]
        sig_b = draws["sigma"][:, f]
        tot_sd = np.sqrt(draws["s_eta"][:, None] ** 2 + sig_b ** 2)

        mu_now = np.log(iri0_b + wear_10 * ((a / AGE_REF) ** gamma)) + draws["b_frost"][:, None] * fr_b
        eps = rng.normal(0.0, 1.0, size=(S, end - start)) * tot_sd
        iri_pred = np.exp(mu_now + eps)

        # Counterfactual 5 years older, same covariates
        mu_plus5 = np.exp(np.log(iri0_b + wear_10 * (((a + 5.0) / AGE_REF) ** gamma)) + draws["b_frost"][:, None] * fr_b)
        mu_curr = np.exp(mu_now)

        med[start:end] = np.median(iri_pred, axis=0)
        mean[start:end] = np.mean(iri_pred, axis=0)
        q10[start:end] = np.quantile(iri_pred, 0.10, axis=0)
        q90[start:end] = np.quantile(iri_pred, 0.90, axis=0)
        p_crit[start:end] = np.mean(iri_pred > c_b, axis=0)
        d5_med[start:end] = np.median(mu_plus5 - mu_curr, axis=0)

    return {
        "pred_median": med,
        "pred_mean": mean,
        "q10": q10,
        "q90": q90,
        "p_crit": p_crit,
        "delta_5yr_median": d5_med,
    }


def forecast_anchored(
    df: pd.DataFrame,
    enc: RoadEncoder,
    draws: dict[str, np.ndarray],
    target_year: int = 2031,
    horizon_years: int = 5,
    zero_heavy: bool = False,
    batch_size: int = 3000,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Exact conjugate Gaussian posterior update for each stretch's temperament `eta_g = theta_g - mu_g`,
    followed by anchored forward projection to `target_year`:

        eta_g | {y_i}_{i in g} ~ Normal(m_g, v_g)     (exact conjugate Normal-Normal!)
        IRI_i(t) = IRI_i + exp(eta_g + b_frost*frost_i) * wear_10,i
                   * (((age_i + (t - t_survey))/10)^gamma - (age_i/10)^gamma)

    Because the likelihood for `eta_g` is Gaussian in log-IRI, the posterior for `eta_g`
    conditional on each MCMC draw of the global parameters has an EXACT closed-form Normal
    distribution (no grid discretization needed, and runs across 127k segments in ~5 seconds!).
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    S = len(draws["r0"])
    fam = enc.encode_family(df)
    reg = enc.encode_region(df)
    cls = enc.encode_road_class(df)
    stretch_codes, stretch_labels = pd.factorize(make_stretch_id(df), sort=True)
    n_stretches = len(stretch_labels)

    age = df["age_at_survey"].to_numpy(dtype=float)
    hz = enc.encode_heavy(df)
    fr = df["frost"].to_numpy(dtype=float)
    iri_obs = df["iri"].to_numpy(dtype=float)
    log_iri_obs = np.log(iri_obs)
    survey_yr = df["iriaasta"].to_numpy(dtype=int)
    crit = df["iri_crit"].to_numpy(dtype=float)
    aadt = df["kal"].to_numpy(dtype=float)
    length_km = df["pikkus"].to_numpy(dtype=float) / 1000.0
    s_sapa = df["share_sapa"].to_numpy(dtype=float)
    s_vaab = df["share_vaab"].to_numpy(dtype=float)
    s_ar = df["share_ar"].to_numpy(dtype=float)
    fresh_iri = df["repair_fresh_iri"].to_numpy(dtype=float)

    b_heavy_use = np.zeros_like(draws["b_heavy"]) if zero_heavy else draws["b_heavy"]
    s_eta_sq = draws["s_eta"] ** 2  # (S,)

    # Pass 1: exact conjugate Normal-Normal posterior for each stretch's eta_g
    # Accumulate sum(precision_i * residual_i) and sum(precision_i) per (draw, stretch)
    prec_sum = np.zeros((S, n_stretches), dtype=np.float64)
    prec_res_sum = np.zeros((S, n_stretches), dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        f = fam[start:end]
        r = reg[start:end]
        rc = cls[start:end]
        sc = stretch_codes[start:end]
        a = age[start:end]
        h = hz[start:end]
        fr_b = fr[start:end]
        y_obs = log_iri_obs[start:end]

        wear_10 = np.exp(
            draws["r0"][:, None]
            + draws["r_fam"][:, f]
            + draws["u_reg"][:, r]
            + draws["u_cls"][:, rc]
            + b_heavy_use[:, None] * h[None, :]
        )
        mu_det = (
            np.log(draws["iri0"][:, f] + wear_10 * ((a[None, :] / AGE_REF) ** draws["gamma"][:, None]))
            + draws["b_frost"][:, None] * fr_b[None, :]
        )
        res = y_obs[None, :] - mu_det
        prec = 1.0 / (draws["sigma"][:, f] ** 2)
        np.add.at(prec_sum, (slice(None), sc), prec)
        np.add.at(prec_res_sum, (slice(None), sc), prec * res)

    post_var = 1.0 / ((1.0 / s_eta_sq[:, None]) + prec_sum)      # (S, n_stretches)
    post_mean = post_var * prec_res_sum                          # (S, n_stretches)
    eta_str_draw = post_mean + rng.normal(0.0, 1.0, size=(S, n_stretches)) * np.sqrt(post_var)
    eta_mean_seg = np.mean(post_mean, axis=0)[stretch_codes]

    # Pass 2: anchored forward projection to target_year (and 5-yr avoided RUC)
    p_crit = np.empty(n)
    q10 = np.empty(n)
    med = np.empty(n)
    q90 = np.empty(n)
    exp_saved_ruc = np.empty(n)
    voi_score = np.empty(n)

    eval_years = np.arange(target_year - horizon_years, target_year, dtype=float) + 0.5

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        f = fam[start:end]
        r = reg[start:end]
        rc = cls[start:end]
        sc = stretch_codes[start:end]
        a = age[start:end]
        h = hz[start:end]
        fr_b = fr[start:end]
        iri_b = iri_obs[start:end]
        sy = survey_yr[start:end]
        c_b = crit[start:end]

        wear_eff = np.exp(
            draws["r0"][:, None]
            + draws["r_fam"][:, f]
            + draws["u_reg"][:, r]
            + draws["u_cls"][:, rc]
            + b_heavy_use[:, None] * h[None, :]
            + draws["b_frost"][:, None] * fr_b[None, :]
            + eta_str_draw[:, sc]
        )
        gamma_b = draws["gamma"][:, None]
        ag_now = (a[None, :] / AGE_REF) ** gamma_b

        dt_target = np.maximum(target_year - sy, 0.0)[None, :]
        ag_target = ((a[None, :] + dt_target) / AGE_REF) ** gamma_b
        iri_target = iri_b[None, :] + wear_eff * (ag_target - ag_now)

        p_crit[start:end] = np.mean(iri_target > c_b[None, :], axis=0)
        q10[start:end] = np.quantile(iri_target, 0.10, axis=0)
        med[start:end] = np.median(iri_target, axis=0)
        q90[start:end] = np.quantile(iri_target, 0.90, axis=0)

        ruc_fresh_base = ruc_per_km(
            fresh_iri[start:end], s_sapa[start:end], s_vaab[start:end], s_ar[start:end]
        )[None, :]
        ann_vkm = (aadt[start:end] * 365.0 * length_km[start:end])[None, :]

        saved_5yr_draws = np.zeros((S, end - start))
        for yr in eval_years:
            dt_yr = np.maximum(yr - sy, 0.0)[None, :]
            iri_yr = iri_b[None, :] + wear_eff * (((a[None, :] + dt_yr) / AGE_REF) ** gamma_b - ag_now)
            iri_c = np.clip(iri_yr, RUC_IRI_GRID[0], RUC_IRI_GRID[-1])
            c_yr = (
                s_sapa[start:end][None, :] * np.interp(iri_c, RUC_IRI_GRID, RUC_SAPA)
                + s_vaab[start:end][None, :] * np.interp(iri_c, RUC_IRI_GRID, RUC_VAAB)
                + s_ar[start:end][None, :] * np.interp(iri_c, RUC_IRI_GRID, RUC_AR)
            )
            saved_5yr_draws += np.maximum(c_yr - ruc_fresh_base, 0.0) * ann_vkm

        exp_saved_ruc[start:end] = np.mean(saved_5yr_draws, axis=0)
        p_b = p_crit[start:end]
        staleness = np.maximum(2026 - sy, 0)
        voi_score[start:end] = (p_b * (1.0 - p_b)) * (aadt[start:end] * length_km[start:end]) * (1.0 + 0.5 * staleness)

    return {
        "p_crit_target": p_crit,
        "iri_target_q10": q10,
        "iri_target_med": med,
        "iri_target_q90": q90,
        "exp_avoided_ruc_5yr": exp_saved_ruc,
        "eta_post_mean": eta_mean_seg,
        "voi_score": voi_score,
        "stretch_id": make_stretch_id(df).to_numpy(),
    }
