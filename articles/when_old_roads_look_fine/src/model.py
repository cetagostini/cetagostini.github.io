"""Bayesian road deterioration model built with PyMC 6.5 (`pymc.dims`) and nutpie.

Named dimensions in `pymc.dims`:
- `family`     : 5 pavement material families (`iri0`, `r_fam`, `sigma`)
- `region`     : 4 Estonian road management regions (`u_reg`)
- `road_class` : 3 national road classes (`main`, `secondary`, `local` -> `u_cls`)
- `stretch`    : road, construction year, material, wave, region and road class
- `segment`    : 100 m laser-surveyed road segments

Centered stretch-level parameterization:
    wear_10_g   = exp(r0 + r_fam[f_g] + u_reg[r_g] + u_cls[c_g] + b_heavy * heavy_z_g)
    mu_g        = log(iri0[f_g] + wear_10_g * (age_g / 10)^gamma) + b_size * log(n_g / 10)
    theta_g     ~ Normal(mu_g, s_eta)
    log(IRI_i)  = theta_{g(i)} + b_frost * frost_i + epsilon_i

Within a cohort, contiguous segments of one carriageway have stationary AR(1)
residuals with marginal SD sigma[f_i]. Gaps and carriageway changes reset the lag.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd

from scipy.special import ndtr, ndtri, roots_hermitenorm

from .data import ruc_per_km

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

AGE_REF = 10.0  # Wear scale in years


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
        + "_"
        + df["regioon_nimi"]
        + "_"
        + df["road_class"]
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


def cohort_index(df):
    """Count complete survey cohorts without consulting any roughness readings."""
    codes, labels = pd.factorize(make_stretch_id(df), sort=True)
    return codes, labels, np.log(np.bincount(codes) / 10.0)


def contiguous_pairs(df, codes):
    """Return positional indices of touching segments on the same carriageway and cohort."""
    carriageway = df["soidutee_nr"].to_numpy()
    start = df["alguskm"].to_numpy()
    end = df["loppkm"].to_numpy()
    order = np.lexsort((start, carriageway, codes))
    left, right = order[:-1], order[1:]
    linked = (
        (codes[left] == codes[right]) & (carriageway[left] == carriageway[right])
        & (end[left] == start[right])
    )
    return left[linked], right[linked]


def cohort_design(df: pd.DataFrame, enc: RoadEncoder) -> tuple[np.ndarray, pd.DataFrame]:
    """Encode complete cohorts before batching. Only traffic varies within the design keys."""
    stretch_codes, stretch_labels, log_size = cohort_index(df)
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

    st["log_size"] = log_size
    st.index = stretch_labels
    return stretch_codes, st


def build_deterioration_model(df: pd.DataFrame, enc: RoadEncoder) -> pm.Model:
    """Build the centered stretch-hierarchical deterioration model using `pymc.dims`."""
    stretch_codes, st = cohort_design(df, enc)
    left, right = contiguous_pairs(df, stretch_codes)
    lag = np.arange(len(df), dtype=np.int32)
    lag[right] = left
    coords = {
        "family": enc.families,
        "region": enc.regions,
        "road_class": enc.road_classes,
        "stretch": st.index.to_numpy(),
        "segment": np.arange(len(df)),
    }
    with pm.Model(coords=coords) as model:
        # Stretch-level covariates
        str_fam = pmd.Data("str_fam", st["fam"].to_numpy(dtype=np.int32), dims="stretch")
        str_reg = pmd.Data("str_reg", st["reg"].to_numpy(dtype=np.int32), dims="stretch")
        str_cls = pmd.Data("str_cls", st["cls"].to_numpy(dtype=np.int32), dims="stretch")
        str_hz = pmd.Data("str_hz", st["hz"].to_numpy(dtype=float), dims="stretch")
        log_size = pmd.Data("log_size", st["log_size"].to_numpy(), dims="stretch")
        str_age_rel = pmd.Data("str_age_rel", st["age_rel"].to_numpy(dtype=float), dims="stretch")

        # Segment-level covariates & log-IRI response
        fam_idx = pmd.Data("fam_idx", enc.encode_family(df), dims="segment")
        str_idx = pmd.Data("str_idx", stretch_codes.astype(np.int32), dims="segment")
        frost = pmd.Data("frost", df["frost"].to_numpy(dtype=float), dims="segment")
        log_iri_obs = pmd.Data("log_iri_obs", np.log(df["iri"].to_numpy(dtype=float)), dims="segment")
        prev = pmd.Data("prev", lag, dims="segment")
        linked = pmd.Data("linked", (lag != np.arange(len(df))).astype(float), dims="segment")

        # Pavement-family baseline roughness at construction (age -> 0)
        iri0 = pmd.LogNormal("iri0", mu=np.log(1.3), sigma=0.45, dims="family")

        # Strictly positive 10-year wear scale on the log scale
        r0 = pmd.Normal("r0", mu=np.log(0.5), sigma=0.8)
        r_fam = pmd.ZeroSumNormal("r_fam", sigma=1.0, core_dims="family", dims="family")
        sigma_reg = pmd.HalfNormal("sigma_reg", sigma=0.3)
        # The four regional offsets can collapse toward zero in small samples.
        z_reg = pmd.ZeroSumNormal("z_reg", sigma=1.0, core_dims="region", dims="region")
        u_reg = pmd.Deterministic("u_reg", sigma_reg * z_reg)
        u_cls = pmd.ZeroSumNormal("u_cls", sigma=0.6, core_dims="road_class", dims="road_class")
        b_heavy = pmd.Normal("b_heavy", mu=0.2, sigma=0.3)  # gentle physics prior: axles wear roads
        b_frost = pmd.Normal("b_frost", mu=0.2, sigma=0.3)  # gentle physics prior: frost heave adds roughness
        gamma = pmd.TruncatedNormal("gamma", mu=1.0, sigma=0.4, lower=0.15, upper=2.5)

        wear_10 = pmd.math.exp(
            r0 + r_fam[str_fam] + u_reg[str_reg] + u_cls[str_cls] + b_heavy * str_hz
        )
        b_size = pmd.Normal("b_size", mu=0, sigma=0.2)
        mu_stretch = pmd.math.log(iri0[str_fam] + wear_10 * (str_age_rel ** gamma)) + b_size * log_size

        # Each reading in a cohort shares this latent log roughness.
        s_eta = pmd.HalfNormal("s_eta", sigma=0.5)
        theta_stretch = pmd.Normal("theta_stretch", mu=mu_stretch, sigma=s_eta, dims="stretch")

        # Exact AR(1) likelihood factored in road order. Previous readings are
        # conditioned on here only, never supplied to unseen-wave predictions.
        sigma = pmd.HalfNormal("sigma", sigma=0.4, dims="family")
        rho = pmd.Beta("rho", alpha=2, beta=2)
        r = rho * linked
        theta = theta_stretch[str_idx]
        previous_error = log_iri_obs[prev] - theta - b_frost * frost[prev]
        pmd.Normal(
            "log_iri",
            mu=theta + b_frost * frost + r * previous_error,
            sigma=sigma[fam_idx] * pmd.math.sqrt(1 - r**2),
            observed=log_iri_obs,
        )

    return model


def extract_global_draws(idata, max_draws: int = 500, seed: int = 42) -> dict[str, np.ndarray]:
    """Take an equal, reproducible subsample from each chain in chain-major order."""
    post = idata.posterior
    n_chains = post.sizes["chain"]
    n_draws = post.sizes["draw"]
    total = n_chains * n_draws
    rng = np.random.default_rng(seed)
    count = min(max_draws // n_chains, n_draws)
    idx = np.concatenate([
        chain * n_draws + rng.choice(n_draws, size=count, replace=False)
        for chain in range(n_chains)
    ])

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
        "b_size": _get("b_size"),
        "rho": _get("rho"),
        "gamma": _get("gamma"),       # (S,)
        "s_eta": _get("s_eta"),       # (S,)
        "sigma": _get("sigma"),       # (S, F)
    }


def _cohort_means(st, draws, zero_heavy=False):
    """Return log wear and log median IRI for each draw and cohort, before frost."""
    fam = st["fam"].to_numpy()
    log_wear = (
        draws["r0"][:, None] + draws["r_fam"][:, fam]
        + draws["u_reg"][:, st["reg"].to_numpy()]
        + draws["u_cls"][:, st["cls"].to_numpy()]
    )
    if not zero_heavy:
        log_wear += draws["b_heavy"][:, None] * st["hz"].to_numpy()
    mu = np.log(
        draws["iri0"][:, fam]
        + np.exp(log_wear) * st["age_rel"].to_numpy() ** draws["gamma"][:, None]
    )
    size_effect = draws["b_size"][:, None] * st["log_size"].to_numpy()
    return log_wear + size_effect, mu + size_effect


def _frost_groups(codes, frost, mu, sd, draws):
    """Exploit the binary frost flag: at most two distributions per cohort."""
    key, group = np.unique(2 * codes + frost, return_inverse=True)
    loc = mu[:, key // 2] + draws["b_frost"][:, None] * (key % 2)
    return loc, sd[:, key // 2], group


def _unseen_mixture(codes, st, frost, draws):
    _, mu = _cohort_means(st, draws)
    sd = np.hypot(draws["s_eta"][:, None], draws["sigma"][:, st["fam"].to_numpy()])
    return _frost_groups(codes, frost, mu, sd, draws)


def unseen_components(df, enc, draws):
    """Marginal log-IRI mixture for a new wave, without conditioning on any of its IRI."""
    return _unseen_mixture(*cohort_design(df, enc), df["frost"].to_numpy(dtype=int), draws)


def mixture_quantiles(mu, sd, probs=(0.1, 0.5, 0.9)):
    """Invert the equal-weight lognormal mixture CDF on the original scale."""
    result = []
    for p in probs:
        # The mixture quantile lies between the extreme component quantiles.
        q = mu + ndtri(p) * sd
        lo, hi = q.min(axis=0), q.max(axis=0)
        for _ in range(24):
            mid = (lo + hi) / 2
            below = ndtr((mid - mu) / sd).mean(axis=0) < p
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        result.append(np.exp((lo + hi) / 2))
    return np.array(result)


def predict_unseen_segments(df, enc, draws):
    """Score each segment marginally under the complete wave's cohort design."""
    codes, st = cohort_design(df, enc)
    frost = df["frost"].to_numpy(dtype=int)
    mu, sd, group = _unseen_mixture(codes, st, frost, draws)
    q10, med, q90 = mixture_quantiles(mu, sd)
    risk = np.empty(len(df))
    limits = df["iri_crit"].to_numpy()
    for limit in np.unique(limits):
        idx = limits == limit
        cols, inverse = np.unique(group[idx], return_inverse=True)
        risk[idx] = ndtr((mu[:, cols] - np.log(limit)) / sd[:, cols]).mean(axis=0)[inverse]

    st["age_rel"] += 5 / AGE_REF
    older_mu, _, _ = _unseen_mixture(codes, st, frost, draws)
    older_med, = mixture_quantiles(older_mu, sd, probs=(0.5,))
    return {
        "pred_median": med[group],
        "pred_mean": np.exp(mu + 0.5 * sd**2).mean(axis=0)[group],
        "q10": q10[group],
        "q90": q90[group],
        "p_crit": risk,
        "delta_5yr_median": (older_med - med)[group],
    }


def anchored_components(df, enc, draws, zero_heavy=False):
    """Conditional log wear by draw and cohort/frost group, given the latest surveys.

    In each contiguous run, every edge reduces the precision weight of both
    endpoints by rho/(1+rho). This is R^{-1} @ 1 for the AR correlation R.
    """
    codes, st = cohort_design(df, enc)
    log_wear, mu = _cohort_means(st, draws, zero_heavy)
    frost = df["frost"].to_numpy(dtype=int)
    left, right = contiguous_pairs(df, codes)
    degree = np.bincount(left, minlength=len(df)) + np.bincount(right, minlength=len(df))
    rho = draws["rho"][:, None]
    discount = rho / (1 + rho)

    def weighted_sum(values):
        return np.bincount(codes, weights=values) - discount * np.bincount(codes, weights=degree * values)

    count = np.bincount(codes) - discount * np.bincount(codes, weights=degree)
    sigma2 = draws["sigma"][:, st["fam"].to_numpy()] ** 2
    var = 1 / (1 / draws["s_eta"][:, None] ** 2 + count / sigma2)
    residual = weighted_sum(np.log(df["iri"].to_numpy())) - count * mu
    residual -= draws["b_frost"][:, None] * weighted_sum(frost)
    eta = var * residual / sigma2
    return _frost_groups(codes, frost, log_wear + eta, np.sqrt(var), draws)


def log_increment(mu, gamma, age, dt):
    """Log location of positive no-repair wear over dt years from survey age."""
    power = gamma[:, None]
    return mu + np.log(((age + dt) / AGE_REF) ** power - (age / AGE_REF) ** power)


def _expected_savings(df, mu, sd, group, gamma, years, batch_size, nodes=10):
    """Integrate the nonlinear user-cost table over conditional wear at each midpoint."""
    z, weights = roots_hermitenorm(nodes)
    weights /= weights.sum()
    shares = [df[c].to_numpy() for c in ("share_sapa", "share_vaab", "share_ar")]
    fresh = ruc_per_km(df["repair_fresh_iri"].to_numpy(), *shares)
    iri = df["iri"].to_numpy()
    first = np.unique(group, return_index=True)[1]
    age = df["age_at_survey"].to_numpy()[first]
    survey = df["iriaasta"].to_numpy()[first]
    savings = np.zeros(len(df))
    for year in years:
        loc = log_increment(mu, gamma, age, year - survey)
        for node, weight in zip(z, weights):
            increment = np.exp(loc + node * sd)
            for start in range(0, len(df), batch_size):
                sl = slice(start, start + batch_size)
                future = iri[sl] + increment[:, group[sl]]
                cost = ruc_per_km(future, *(s[sl] for s in shares))
                savings[sl] += weight * np.maximum(cost - fresh[sl], 0).mean(axis=0)
    return savings * df["kal"].to_numpy() * 365 * df["pikkus"].to_numpy() / 1000


def forecast_anchored(
    df: pd.DataFrame,
    enc: RoadEncoder,
    draws: dict[str, np.ndarray],
    target_year: int = 2031,
    horizon_years: int = 5,
    zero_heavy: bool = False,
    batch_size: int = 3000,
    n_chains: int | None = None,
) -> dict[str, np.ndarray]:
    """Project measured IRI under no repair. Integrate the cohort residual analytically."""
    mu, sd, group = anchored_components(df, enc, draws, zero_heavy)
    first = np.unique(group, return_index=True)[1]
    survey = df["iriaasta"].to_numpy()[first]
    age = df["age_at_survey"].to_numpy()[first]
    if target_year <= survey.max() or (horizon_years and target_year - horizon_years < survey.max()):
        raise ValueError("The projection must start at or after the last survey and end later.")
    loc = log_increment(mu, draws["gamma"], age, target_year - survey)
    iri = df["iri"].to_numpy()
    margin = df["iri_crit"].to_numpy() - iri
    # Positive wear guarantees a strict exceedance even at exact equality today.
    risk = np.ones(len(df))
    result = {"p_crit_target": risk}
    if n_chains is not None:
        result["p_crit_by_chain"] = np.ones((n_chains, len(df)))
    above = np.flatnonzero(margin > 0)
    for start in range(0, len(above), batch_size):
        idx = above[start:start + batch_size]
        cols = group[idx]
        survival = ndtr((loc[:, cols] - np.log(margin[idx])) / sd[:, cols])
        risk[idx] = survival.mean(axis=0)
        if n_chains is not None:
            result["p_crit_by_chain"][:, idx] = survival.reshape(n_chains, -1, len(idx)).mean(axis=1)
    if zero_heavy:
        return result

    q10, med, q90 = mixture_quantiles(loc, sd)
    result.update(
        iri_target_q10=iri + q10[group],
        iri_target_med=iri + med[group],
        iri_target_q90=iri + q90[group],
        voi_score=risk * (1 - risk) * df["kal"].to_numpy() * df["pikkus"].to_numpy()
        / 1000 * (1 + 0.5 * (2026 - df["iriaasta"].to_numpy())),
        stretch_id=make_stretch_id(df).to_numpy(),
    )
    if horizon_years:
        years = np.arange(target_year - horizon_years, target_year) + 0.5
        result["exp_avoided_ruc_5yr"] = _expected_savings(
            df, mu, sd, group, draws["gamma"], years, batch_size
        )
    return result
