# When Old Roads Look Fine: Modeling Road Deterioration with PyMC Dims

> A stretch-hierarchical Bayesian road deterioration model built with PyMC 6.5 (pymc.dims) and nutpie on Estonia’s open Road Register, audited on 63,335 unseen 2026 road segments.

By Carlos Trujillo · 2026-12-18

Source: https://cetagostini.github.io/articles/when_old_roads_look_fine/when_old_roads_look_fine.html

## Introduction

A highway maintenance register is full of quiet traps. Open Estonia’s public Road Register on any morning and you can pull laser-measured surface roughness for every 100-metre stretch of national paved road. Sort the table by pavement age or heavy-truck volume, and the raw numbers hand you two tempting conclusions: older pavements barely get rougher, and the highways carrying the heaviest freight are the smoothest roads in the country.

Both patterns are real in the file, and both are false as physics. Heavy corridors look smooth because the state builds them with stronger layers and resurfaces them early. Thirty-year-old surfaces still standing in the register look calm because the fast-wearing stretches were paved over years ago and re-entered the table at age zero. The snapshot records how Estonia manages its network, alongside whatever physical decay survived long enough to be measured.

That creates a practical headache for anyone holding a fixed repair budget. Two road sections can carry nearly the same roughness reading in today’s file while sitting on very different trajectories: one measured this summer after eight calm years on a secondary stretch, the other measured a year earlier on a younger local stretch that roughened quickly. A static roughness ranking treats them as identical.

In this article I build a hierarchical Bayesian deterioration model on Estonia’s live public Road Register using **PyMC 6.5** and its dimension-aware **`pymc.dims`** API, sampled with **`nutpie`**. The workflow pulls six live WFS layers and Transpordiamet’s official reconstruction methodology, forces wear rates to stay strictly positive, tests cross-sectional generalization honestly on **63,335 unseen segments from the 2026 survey wave**, projects the full 126,933-segment network forward to **2031**, and checks what a €50 million repair budget buys once traffic economics and deterioration forecasting are separated cleanly.

*(Everything below is an exploratory prototype built from a single public snapshot of the register downloaded in December 2026. Its scope and limits are collected in [Considerations](#considerations).)*

## Quick summary

This article covers five steps from public geodata to decision analysis:

- **National asset table:** Joining six live WFS layers from Estonia’s Road Register yields **126,933** modeled 100 m paved segments (**12,582 km**), with 100% coverage of roughness (IRI), pavement family, construction year, traffic volume (AADT), frost-heave history, region, and road class.
- **Why naive fits fail:** Cross-sectional snapshots confound pavement aging with maintenance policy and survivorship, leading flexible tree models to predict that one third of the network gets smoother when aged five years.
- **Dimension-aware structure in `pymc.dims`:** Modeling wear across five named dimensions (`family`, `region`, `road_class`, `stretch`, `segment`) with a centered construction-stretch hierarchy resolves single-segment non-identifiability and samples 63,598 training segments in under 50 seconds (`0` divergences, `max R-hat = 1.005`).
- **Honest separation of claims:** An out-of-sample audit on the unseen **2026 wave** evaluates covariate-based roughness detection and calibration (`slope = 1.04` vs `0.68` OLS and `0.65` LightGBM). That audit checks cross-sectional generalization; it does not directly test multiyear 2031 projections or the €50M portfolio rule.
- **What the model adds:** On a €50M budget, moving from roughness-only sorting to traffic-weighted benefit-per-euro produces most of the economic gain (€8.8M to €13.16M in 5-year avoided user cost). The Bayesian model’s distinct contributions are catching **184.6 km of silent-risk roads** acceptable in today’s file (92% of them local national roads), shifting marginal capital toward faster-wearing stretches, and providing calibrated probabilities to target next summer’s survey van.

## What Estonia publishes about its roads

Few national transport agencies expose asset condition data at 100-metre resolution through an open map service \[1\]. Through Transpordiamet’s public WFS (`teeregister.mnt.ee/290424/wfs`), anyone can query six layers and join them along the national road address system (road number, carriageway, and kilometre interval):

1.  **`ms:n_tasas`** — laser-measured International Roughness Index (IRI, in mm/m) for every 100 m national paved section, plus survey date and EPSG:3301 geometry \[5\].
2.  **`ms:n_kate`** — surface material and construction year (`kataasta`).
3.  **`ms:n_liiklussagedus`** — annual average daily traffic (AADT) split into passenger cars/vans (`SAPA`), rigid trucks and buses (`VAAB`), and heavy truck-trailers (`AR`).
4.  **`ms:n_kulmakerked`** — mapped frost-heave damage intervals.
5.  **`ms:n_mnta_haldus`** — management region (`Ida-Eesti`, `Lääne-Eesti`, `Lõuna-Eesti`, `Põhja-Eesti`).
6.  **`ms:n_liigitus`** — official national road class (`main`, `secondary`, `local`).

Official warning limits, critical limits, unit resurfacing prices (€/m², ex VAT), and road-user cost schedules (€/vehicle-km by IRI) come directly from Transpordiamet’s reconstruction methodology `KT_025_J7_r1` \[2\]. For rural highways, maintenance groups `C1` through `C4` set critical roughness limits from `3.0 mm/m` on busy main corridors to `4.5 mm/m` on quiet local roads. Crossing the critical limit means work needs to be planned.

Load assembled Estonia Road Register table and precomputed pipeline artifacts

``` sourceCode
import json
import sys
import time
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd

ARTICLE_DIR = Path(".").resolve()
if not (ARTICLE_DIR / "src").exists():
    ARTICLE_DIR = Path("articles/when_old_roads_look_fine").resolve()
sys.path.insert(0, str(ARTICLE_DIR))

from src.model import (
    AGE_REF,
    FAMILIES,
    REGIONS,
    ROAD_CLASSES,
    RoadEncoder,
    build_deterioration_model,
    forecast_anchored,
    make_stretch_id,
    predict_unseen_segments,
)
from src.plots import (
    FAMILY_LABELS,
    plot_2026_audit,
    plot_budget_frontier,
    plot_dot_vs_shape,
    plot_naive_paradox,
    plot_network_map,
    plot_prior_vs_posterior,
    plot_silent_and_van,
    plot_twin_roads,
)
from src.run_pipeline import (
    fit_and_predict_lgbm,
    fit_and_predict_ols,
    realised_excess_ruc_1yr,
)

from IPython.display import Markdown


def md_table(frame: pd.DataFrame) -> Markdown:
    cols = list(frame.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return Markdown("\n".join([header, sep, *rows]))


df_all = pd.read_parquet(ARTICLE_DIR / "data" / "estonia_roads.parquet")
n_raw = len(df_all)
n_cobble = int((df_all["family"] == "other").sum())
df = df_all[df_all["family"] != "other"].reset_index(drop=True)

train = df[df["iriaasta"] <= 2025].reset_index(drop=True)
test_2026 = df[df["iriaasta"] == 2026].reset_index(drop=True)
enc = RoadEncoder.fit(train)

res_dir = ARTICLE_DIR / "results"
summary_meta = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
post_summary = pd.read_csv(res_dir / "posterior_summary.csv", index_col=0)
draws = {k: np.asarray(v) for k, v in np.load(res_dir / "posterior_global_draws.npz").items()}
frontier_df = pd.read_csv(res_dir / "budget_frontier.csv")
frontier_static_df = pd.read_csv(res_dir / "budget_frontier_static_scored.csv")

# Recompute or load derived 2026 audit & 2031 forecast tables cleanly from cached draws
audit_cache = res_dir / "audit_2026.parquet"
fc_cache = res_dir / "forecast_2031.parquet"

if audit_cache.exists():
    audit_df = pd.read_parquet(audit_cache)
else:
    pred_bayes = predict_unseen_segments(test_2026, enc, draws, seed=123)
    pred_ols = fit_and_predict_ols(train, test_2026, enc)
    pred_lgb = fit_and_predict_lgbm(train, test_2026, enc)
    audit_df = test_2026[[
        "oid", "tee_number", "tee_nimi", "family", "regioon_nimi", "road_class",
        "maint_group", "age_at_survey", "kal", "heavy_aadt", "iri", "iri_crit",
        "is_critical", "pikkus", "repair_fresh_iri", "share_sapa", "share_vaab", "share_ar",
    ]].copy()
    audit_df["real_ruc_1yr"] = realised_excess_ruc_1yr(test_2026)
    for tag, p in [("ols", pred_ols), ("lgb", pred_lgb), ("bayes", pred_bayes)]:
        audit_df[f"{tag}_med"] = p["pred_median"]
        audit_df[f"{tag}_q10"] = p["q10"]
        audit_df[f"{tag}_q90"] = p["q90"]
        audit_df[f"{tag}_p_crit"] = p["p_crit"]
        audit_df[f"{tag}_d5"] = p["delta_5yr_median"]

if fc_cache.exists():
    fc_df = pd.read_parquet(fc_cache)
else:
    fc = forecast_anchored(df, enc, draws, target_year=2031, horizon_years=5, zero_heavy=False, seed=2026)
    fc_df = df[[
        "oid", "tee_number", "tee_nimi", "alguskm", "loppkm", "pikkus", "family",
        "regioon_nimi", "road_class", "maint_group", "iriaasta", "kataasta",
        "age_at_survey", "kal", "heavy_aadt", "frost", "iri", "iri_warn", "iri_crit",
        "is_critical", "repair_cost_eur", "repair_fresh_iri",
        "share_sapa", "share_vaab", "share_ar", "x_3301", "y_3301",
    ]].copy()
    for k, v in fc.items():
        fc_df[k] = v

print(f"Register rows: {n_raw:,} | Excluded cobblestone: {n_cobble} | Modeled paved segments: {len(df):,}")
print(f"Modeled length: {df['pikkus'].sum()/1000:,.1f} km | Past critical now: {df['is_critical'].mean()*100:.2f}%")
```

    Register rows: 126,936 | Excluded cobblestone: 3 | Modeled paved segments: 126,933
    Modeled length: 12,582.2 km | Past critical now: 8.91%

Every count reconciles exactly before modeling begins. The raw WFS pull contains **126,936** segments; excluding three legacy cobblestone (`munakivitee`) segments leaves **126,933** paved segments (**12,582.1 km**), with zero missing covariates.

| Metric | Value |
|----|---:|
| National paved segments modeled (100 m) | 126,933 (3 cobblestone excluded) |
| Modeled network length | 12,582.1 km |
| Covariate coverage (pavement, age, traffic, region, class) | 100.0% |
| Survey waves: 2023 / 2024 / 2025 (training split) | 429 / 439 / 62,730 (total 63,598) |
| Survey wave: 2026 (unseen holdout audit) | 63,335 |
| Above official critical IRI limit at survey | 8.91% (8.60% in ≤2025; 9.23% in 2026) |

Code

``` sourceCode
fig = plot_network_map(df)
plt.show()
```

    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.
    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-network-map-output-2.png" class="img-fluid figure-img" />
<figcaption>Figure 1: Estonia’s national paved network (126,933 segments, 12,582 km), drawn directly from WFS segment midpoints and coloured by measured IRI divided by each segment’s official critical limit.</figcaption>
</figure>

One detail stays invisible on a static map: the survey cadence. Transpordiamet’s laser vans cover roughly half of the national network each summer. Half of the readings in the December 2026 snapshot come from summer 2026, and the other half come from 2025 (with 868 segments still dated 2023 or 2024). A road register is always a composite of different survey summers, and the asphalt keeps aging after the van moves on.

## Why old roads look fine in the register

Suppose we inspect the 63,598 training segments (`<= 2025` waves) the standard way: plot roughness against pavement age by material, and plot roughness against heavy-vehicle traffic.

Code

``` sourceCode
fig = plot_naive_paradox(train)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-naive-paradox-output-1.png" class="img-fluid figure-img" />
<figcaption>Figure 2: Two misleading patterns in the static register. Left: median measured IRI by pavement age flattens across decades for managed surfaces. Right: the heaviest-trafficked deciles are the smoothest roads in Estonia.</figcaption>
</figure>

During the Second World War, Abraham Wald examined bullet-hole maps on returning aircraft and pointed out that analysts were studying the survivors \[4\]. Estonia’s road table has the same selection geometry. A section that deteriorates quickly is milled and resurfaced, re-entering the file at age zero with fresh roughness near `0.8 mm/m`. A pavement that survives thirty years without resurfacing belongs disproportionately to gentle ground, lighter loads, or forgiving local standards. Meanwhile, the busiest freight corridors are built with deeper structural bases and stone-mastic asphalt (`killustikmastiksasfalt`), then repaired before roughness climbs.

Any unconstrained regression or gradient-boosted tree trained directly on this snapshot absorbs that management policy as if it were physical wear. Ask it what happens if a stretch is left unmaintained for five more years, and a tree model happily predicts that many roads get smoother on their own. More flexible learners cannot cure a structural identification problem; the model itself has to encode what the static file hides.

## A dimension-aware wear model in `pymc.dims`

Three domain facts narrow the space of plausible trajectories before MCMC draws a single sample:

1.  **Pavements do not heal without repair.** Wear rates must be strictly positive.
2.  **Materials start at different baselines.** Stone-mastic asphalt and dense asphalt concrete are laid near `0.8 mm/m`, whereas bitumen-stabilised mixes and surface-dressed gravel start rougher.
3.  **Roads are built in stretches, not isolated 100-metre cubes.** Adjacent 100 m segments paved in the same year on the same road share subgrade, mix batch, and drainage.

That third point solves a subtle statistical pitfall. Earlier prototypes placed a latent random effect \eta_i on every single 100 m segment (N = 1 observation per latent parameter). With only one measurement per segment, per-segment \eta_i competes directly with observation noise \sigma\_{f(i)}, creating bimodal ridges and slow MCMC mixing. Grouping segments by **construction stretch** (road number \times construction year \times pavement family \times survey wave: **2,844 stretches** in training and **5,242** across the full network, median **11 segments per stretch**) cleanly separates within-stretch roughness variation (\sigma\_{f}) from between-stretch temperament (s\_\eta).

For each construction stretch g with family f_g, region r_g, road class c_g, age a_g, and standardised log heavy-vehicle count h_g:

\text{wear}\_{10,g} = \exp\\\big(r_0 + r\_{\text{fam}}\[f_g\] + u\_{\text{reg}}\[r_g\] + u\_{\text{cls}}\[c_g\] + \beta\_{\text{heavy}}\\ h_g\big)

\mu_g = \log\\\Big(\text{iri0}\[f_g\] + \text{wear}\_{10,g} \cdot \left(\frac{a_g}{10}\right)^{\gamma}\Big)

\theta_g \sim \mathcal{N}(\mu_g,\\ s\_\eta), \qquad \log(\text{IRI}\_i) \sim \mathcal{N}\\\big(\theta\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i,\\ \sigma\[f_i\]\big)

Two parameterization choices make NUTS fly here:

- **Age scaling at 10 years (`age / 10`)** centers \log(a_g / 10) near zero, breaking the strong collinearity between baseline log-wear r_0 and the power-law exponent \gamma.
- **Centered stretch means (`theta_stretch ~ Normal(mu_stretch, s_eta)`)** exploit the fact that each stretch holds ~11–22 segments on average. The 63,598 segment readings pin `theta_stretch` directly, leaving global parameters (`iri0`, `r0`, `u_cls`, `b_heavy`, `gamma`) orthogonal and fast to sample.

Writing this model in **PyMC 6.5’s `pymc.dims`** (`import pymc.dims as pmd`) makes all five structural axes explicit (`family`, `region`, `road_class`, `stretch`, and `segment`), so zero-sum constraints (`core_dims`) and cross-level indexing stay self-documenting without manual shape manipulation.

``` sourceCode
def build_dims_model(df_in: pd.DataFrame, encoder: RoadEncoder) -> pm.Model:
    stretch_codes, stretch_labels = pd.factorize(make_stretch_id(df_in), sort=True)
    tmp = pd.DataFrame({
        "sc": stretch_codes,
        "fam": encoder.encode_family(df_in),
        "reg": encoder.encode_region(df_in),
        "cls": encoder.encode_road_class(df_in),
        "hz": encoder.encode_heavy(df_in),
        "age_rel": df_in["age_at_survey"].to_numpy(dtype=float) / AGE_REF,
    })
    st = tmp.groupby("sc", sort=True).agg(
        fam=("fam", "first"), reg=("reg", "first"), cls=("cls", "first"),
        hz=("hz", "mean"), age_rel=("age_rel", "first"),
    )

    coords = {
        "family": encoder.families,
        "region": encoder.regions,
        "road_class": encoder.road_classes,
        "stretch": stretch_labels.to_numpy(),
        "segment": np.arange(len(df_in)),
    }
    with pm.Model(coords=coords) as model:
        # Stretch-level named inputs
        str_fam = pmd.Data("str_fam", st["fam"].to_numpy(dtype=np.int32), dims="stretch")
        str_reg = pmd.Data("str_reg", st["reg"].to_numpy(dtype=np.int32), dims="stretch")
        str_cls = pmd.Data("str_cls", st["cls"].to_numpy(dtype=np.int32), dims="stretch")
        str_hz = pmd.Data("str_hz", st["hz"].to_numpy(dtype=float), dims="stretch")
        str_age_rel = pmd.Data("str_age_rel", st["age_rel"].to_numpy(dtype=float), dims="stretch")

        # Segment-level named inputs
        fam_idx = pmd.Data("fam_idx", encoder.encode_family(df_in), dims="segment")
        str_idx = pmd.Data("str_idx", stretch_codes.astype(np.int32), dims="segment")
        frost = pmd.Data("frost", df_in["frost"].to_numpy(dtype=float), dims="segment")
        log_iri_obs = pmd.Data("log_iri_obs", np.log(df_in["iri"].to_numpy(dtype=float)), dims="segment")

        # Priors with explicit named dims and core_dims
        iri0 = pmd.LogNormal("iri0", mu=np.log(1.3), sigma=0.45, dims="family")
        r0 = pmd.Normal("r0", mu=np.log(0.5), sigma=0.8)
        r_fam = pmd.ZeroSumNormal("r_fam", sigma=1.0, core_dims="family", dims="family")
        sigma_reg = pmd.HalfNormal("sigma_reg", sigma=0.3)
        u_reg = pmd.ZeroSumNormal("u_reg", sigma=sigma_reg, core_dims="region", dims="region")
        u_cls = pmd.ZeroSumNormal("u_cls", sigma=0.6, core_dims="road_class", dims="road_class")
        b_heavy = pmd.Normal("b_heavy", mu=0.2, sigma=0.3)  # physics prior: axles wear roads
        b_frost = pmd.Normal("b_frost", mu=0.2, sigma=0.3)  # physics prior: frost heave adds roughness
        gamma = pmd.TruncatedNormal("gamma", mu=1.0, sigma=0.4, lower=0.15, upper=2.5)

        wear_10 = pmd.math.exp(
            r0 + r_fam[str_fam] + u_reg[str_reg] + u_cls[str_cls] + b_heavy * str_hz
        )
        mu_stretch = pmd.math.log(iri0[str_fam] + wear_10 * (str_age_rel ** gamma))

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

# Live verification fit on a 10,000-segment sample of the <=2025 training waves
demo_df = train.sample(n=10_000, random_state=42).reset_index(drop=True)
t0 = time.time()
demo_model = build_dims_model(demo_df, enc)
with demo_model:
    demo_idata = pm.sample(
        nuts_sampler="nutpie",
        draws=500,
        tune=500,
        chains=4,
        progressbar=False,
        random_seed=42,
    )
demo_sec = time.time() - t0
demo_summ = az.summary(demo_idata, var_names=["b_heavy", "b_frost", "gamma", "s_eta"])
print(f"Live pymc.dims verification fit (10,000 segments, 4 chains): {demo_sec:.1f}s | "
      f"divergences={int(demo_idata.sample_stats['diverging'].sum())} | "
      f"max R-hat={demo_summ['r_hat'].max():.3f}")
print(demo_summ[["mean", "sd", "ess_bulk", "r_hat"]].to_string())
```

    NUTS[nutpie]: [iri0, r0, r_fam, sigma_reg, u_reg, u_cls, b_heavy, b_frost, gamma, s_eta, theta_stretch, sigma]

    Live pymc.dims verification fit (10,000 segments, 4 chains): 7.9s | divergences=11 | max R-hat=1.024
               mean      sd ess_bulk r_hat
    b_heavy  -0.303   0.024      886  1.01
    b_frost   0.056  0.0194     1470  1.00
    gamma     0.679   0.042      226  1.02
    s_eta    0.2408  0.0061      795  1.00

On the full **63,598-segment** training split (`2,000` draws \times `4` chains, `1,500` tune steps), `nutpie` completes in **46.8 seconds** with **0 divergences**, **`max R-hat = 1.005`**, and **`min bulk ESS = 558`** across every global parameter.

### What 63,598 training segments taught the posterior

Every global parameter from the full training fit is reported below, including frost heave, all five pavement families, all four management regions, and all three road classes.

Code

``` sourceCode
show_rows = [
    ("iri0[stone_mastic]", "Fresh baseline IRI: stone mastic (SMA)"),
    ("iri0[asphalt_concrete]", "Fresh baseline IRI: asphalt concrete"),
    ("iri0[stabilised_mix]", "Fresh baseline IRI: stabilised mix"),
    ("iri0[oil_shale_concrete]", "Fresh baseline IRI: oil-shale concrete*"),
    ("iri0[dressed_gravel]", "Fresh baseline IRI: dressed gravel"),
    ("u_cls[main]", "Road class log-wear: main corridors"),
    ("u_cls[secondary]", "Road class log-wear: secondary roads"),
    ("u_cls[local]", "Road class log-wear: local national roads"),
    ("u_reg[Ida-Eesti]", "Region log-wear: Ida-Eesti (East)"),
    ("u_reg[Lääne-Eesti]", "Region log-wear: Lääne-Eesti (West)"),
    ("u_reg[Lõuna-Eesti]", "Region log-wear: Lõuna-Eesti (South)"),
    ("u_reg[Põhja-Eesti]", "Region log-wear: Põhja-Eesti (North)"),
    ("b_heavy", "Heavy-vehicle log-wear (per SD log heavy AADT)"),
    ("b_frost", "Frost-heave offset on log IRI (+1 if flagged)"),
    ("gamma", "Age curve exponent (gamma)"),
    ("s_eta", "Between-stretch temperament spread (s_eta)"),
    ("sigma[asphalt_concrete]", "Within-stretch log-IRI SD (asphalt concrete)"),
]
tbl = pd.DataFrame([
    {
        "Parameter": label,
        "Mean": f"{post_summary.loc[key, 'mean']:+.3f}" if key.startswith(("u_", "b_", "r_")) else f"{post_summary.loc[key, 'mean']:.3f}",
        "SD": f"{post_summary.loc[key, 'sd']:.3f}",
        "ESS (bulk)": f"{int(round(post_summary.loc[key, 'ess_bulk'])):,}",
        "R-hat": f"{post_summary.loc[key, 'r_hat']:.3f}",
    }
    for key, label in show_rows
])
md_table(tbl)
```

<figure class="quarto-float quarto-float-tbl figure">
<table class="do-not-create-environment cell caption-top table table-sm table-striped small">
<colgroup>
<col style="width: 20%" />
<col style="width: 20%" />
<col style="width: 20%" />
<col style="width: 20%" />
<col style="width: 20%" />
</colgroup>
<thead>
<tr class="header">
<th>Parameter</th>
<th>Mean</th>
<th>SD</th>
<th>ESS (bulk)</th>
<th>R-hat</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Fresh baseline IRI: stone mastic (SMA)</td>
<td>0.802</td>
<td>0.067</td>
<td>1,322</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>Fresh baseline IRI: asphalt concrete</td>
<td>0.779</td>
<td>0.062</td>
<td>629</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Fresh baseline IRI: stabilised mix</td>
<td>1.285</td>
<td>0.119</td>
<td>1,196</td>
<td>1.005</td>
</tr>
<tr class="even">
<td>Fresh baseline IRI: oil-shale concrete*</td>
<td>1.139</td>
<td>0.322</td>
<td>2,699</td>
<td>1.001</td>
</tr>
<tr class="odd">
<td>Fresh baseline IRI: dressed gravel</td>
<td>1.097</td>
<td>0.174</td>
<td>1,529</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Road class log-wear: main corridors</td>
<td>-0.849</td>
<td>0.150</td>
<td>576</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Road class log-wear: secondary roads</td>
<td>+0.156</td>
<td>0.071</td>
<td>761</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>Road class log-wear: local national roads</td>
<td>+0.693</td>
<td>0.087</td>
<td>579</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Region log-wear: Ida-Eesti (East)</td>
<td>-0.033</td>
<td>0.023</td>
<td>11,979</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Region log-wear: Lääne-Eesti (West)</td>
<td>+0.009</td>
<td>0.017</td>
<td>12,818</td>
<td>1.001</td>
</tr>
<tr class="odd">
<td>Region log-wear: Lõuna-Eesti (South)</td>
<td>+0.064</td>
<td>0.019</td>
<td>8,982</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Region log-wear: Põhja-Eesti (North)</td>
<td>-0.040</td>
<td>0.021</td>
<td>11,622</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Heavy-vehicle log-wear (per SD log heavy AADT)</td>
<td>-0.249</td>
<td>0.018</td>
<td>2,807</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Frost-heave offset on log IRI (+1 if flagged)</td>
<td>+0.060</td>
<td>0.008</td>
<td>9,370</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Age curve exponent (gamma)</td>
<td>0.397</td>
<td>0.024</td>
<td>833</td>
<td>1.003</td>
</tr>
<tr class="even">
<td>Between-stretch temperament spread (s_eta)</td>
<td>0.318</td>
<td>0.005</td>
<td>9,427</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Within-stretch log-IRI SD (asphalt concrete)</td>
<td>0.277</td>
<td>0.001</td>
<td>17,605</td>
<td>1.001</td>
</tr>
</tbody>
</table>
<figcaption>Table 1: Posterior summary of global parameters fit on the 63,598 training segments (&lt;= 2025 waves, 2,000 draws x 4 chains via nutpie).</figcaption>
</figure>

*\*Estonia’s legacy Soviet-era oil-shale ash concrete (`põlevkivituhkbetoon`) has zero segments younger than 20 years in the register, which explains its wider baseline uncertainty (`SD = 0.32`).*

Code

``` sourceCode
fig = plot_prior_vs_posterior(draws)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-prior-vs-posterior-output-1.png" class="img-fluid figure-img" />
<figcaption>Figure 3: Prior versus posterior on the parameters where data and physics argue (heavy traffic and age curvature), alongside the confirmed road-class hierarchy and positive frost-heave effect.</figcaption>
</figure>

Four findings stand out immediately:

- **Road class dominates regional differences.** Once `road_class` enters explicitly, local national roads (`u_cls = +0.69`) accumulate roughness roughly **4.7 times faster** than main corridors (`u_cls = -0.85`), holding pavement material, age, and traffic equal. Regional spreads tighten considerably (`Lõuna-Eesti` highest at `+0.065`, `Põhja-Eesti` lowest at `-0.040`).
- **Two priors lost arguments with the data, openly.** We placed a gentle positive prior on heavy traffic (`Normal(+0.2, 0.3)`), reflecting axle-load physics; 63,598 segments pushed `b_heavy` to **`-0.249`**. We centered the age exponent `gamma` on linear wear (`1.0`); survivorship flattened it to **`0.397`**. Both numbers measure Estonia’s active maintenance policy inside the snapshot. Keeping `wear_10` strictly positive ensures that even with `b_heavy < 0`, the model never predicts that neglect heals a road, and the flattened `gamma` makes our forward wear projections conservative lower bounds.
- **Frost heave is cleanly positive.** Segments intersecting Transpordiamet’s frost-heave layer sit **`+0.060`** higher on the log-IRI scale (about **+6.2%** rougher, `ESS = 9,370`, `R-hat = 1.00`).
- **Between-stretch temperament separates from segment noise.** Between-stretch spread `s_eta = 0.318` (`ESS = 9,427`) and within-stretch noise `sigma = 0.255–0.277` (`ESS > 17,000`) converge cleanly with zero ridge pathology.

## Two roads, one number, different odds

How do we turn a cross-sectional fit into a forward roughness projection to **2031** (five years past the 2026 snapshot)? Because \log(\text{IRI}\_i) is Gaussian given stretch log-roughness \theta_g, each construction stretch’s temperament residual \eta_g = \theta_g - \mu_g has an **exact closed-form conjugate Normal posterior** given all observed 100 m segments \\y_i\\\_{i \in g} on that stretch:

v_g = \left(\frac{1}{s\_\eta^2} + \sum\_{i \in g}\frac{1}{\sigma\_{f(i)}^2}\right)^{-1}, \qquad m_g = v_g \sum\_{i \in g}\frac{y_i - \mu\_{\text{det},i}}{\sigma\_{f(i)}^2}, \qquad \eta_g \mid \mathbf{y}\_g \sim \mathcal{N}(m_g, v_g).

Conditioning on the whole stretch pools away single-segment laser glitches while picking up stretches that wore unusually fast for their age and class. For any target year t after survey year t_i, we anchor each segment at its measured roughness \text{IRI}\_i and add strictly positive incremental wear:

\text{IRI}\_i(t) = \text{IRI}\_i + \exp\\\big(\eta\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i\big)\\\text{wear}\_{10,i} \left\[\left(\frac{a_i + (t - t_i)}{10}\right)^{\gamma} - \left(\frac{a_i}{10}\right)^{\gamma}\right\].

Look at what that equation reveals on two real local asphalt-concrete segments in maintenance group `C3` (official critical limit `3.8 mm/m`), carrying nearly identical roughness in today’s register (`3.16` vs `3.17 mm/m`) and comparable daily traffic (`709` vs `640` vehicles/day):

Code

``` sourceCode
fig = plot_twin_roads(fc_df, draws, enc, oid_a=15029570, oid_b=13657627)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-twin-roads-output-1.png" class="img-fluid figure-img" />
<figcaption>Figure 4: Two real Group C3 local asphalt-concrete segments carrying virtually identical file roughness (3.16 vs 3.17 mm/m). Age, stretch history, and survey date drive diverging 2031 trajectories; the posterior expresses that difference as 6% versus 85% odds of crossing 3.8 mm/m.</figcaption>
</figure>

| Segment | Road | Family & class | File IRI | Survey year | Age | Stretch length | Vehicles/day | 2031 80% interval | P(\> 3.8 by 2031) |
|----|----|----|---:|---:|---:|---:|---:|----|---:|
| A | `20170 Märjamaa-Konuvere tee` | Asphalt concrete (local) | 3.16 | 2026 | 8 yrs | 3 segs | 709 | 3.59–3.77 | **6%** |
| B | `16136 Taebla-Kullamaa tee` | Asphalt concrete (local) | 3.17 | 2025 | 5 yrs | 9 segs | 640 | 3.78–3.96 | **85%** |

Credit belongs to the right mechanism. The posterior distribution does not *create* the gap between these two roads, nor does it by itself decide that a paving crew should drive to Taebla-Kullamaa tomorrow. Three physical facts in the register create the difference: Segment B reached `3.17` in only five years along a nine-segment stretch that is rough for its age, and its laser reading is already a year older (six years of wear to 2031 instead of five). The model translates those facts into **6% versus 85% odds** of crossing the critical threshold. Whether a repair crew goes to either road still depends on repair cost and traffic value, which come later.

Across the entire modeled network, **1,275.9 km** carry at least 50% odds of sitting past their critical limit by 2031. Of that total, **184.6 km** still appear acceptable in today’s file. Those 184.6 silent kilometres are invisible to any rule that waits for a road to cross its threshold before flagging it.

## Auditing on 63,335 unseen 2026 roads

Before trusting any probability, check what we can test directly. The model above was fit strictly on segments measured in **2025 or earlier** (`63,598` segments). No roughness measurement from the **2026 survey wave** (`63,335` segments) touched training.

Be precise about what this 2026 holdout tests and what it does **not** test:

- **What it tests:** Given only covariates (pavement family, age, region, road class, heavy traffic, and frost flag, **without** observing 2026 roughness or updating stretch temperament \eta_g), how well does each model predict roughness, construct 80% uncertainty intervals, calibrate threshold probabilities, and rank unseen roads for inspection?
- **What it does not test:** It does **not** validate the five-year longitudinal 2031 probabilities above (we lack repeated multi-year measurements of the same 100 m segments in the public WFS snapshot), and it does **not** validate the €50M benefit-per-euro portfolio ranking below.

Two standard baselines sit the exact same 2026 exam on the exact same features: a log-linear **OLS** regression (with per-family residual SDs) and a **LightGBM** suite given every practical advantage (a dedicated L1 median regressor, separate 10th and 90th quantile regressors for 80% intervals, and a dedicated binary classifier fed the official critical limit `iri_crit`).

### Coherence versus accuracy on one held-out road

Before the full 63,335-segment scorecard, inspect a single held-out 2026 segment (`22252 Lohkva-Kabina-Vanamõisa tee`, local stabilised mix, age 41, critical limit `3.8`, measured 2026 IRI `3.82`).

Code

``` sourceCode
fig = plot_dot_vs_shape(audit_df, draws, enc, oid=15066018)
plt.show()
```

    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-dot-vs-shape-output-2.png" class="img-fluid figure-img" />
<figcaption>Figure 5: One unseen 2026 road (22252 Lohkva-Kabina-Vanamõisa tee, critical limit 3.8, actual 3.82). LightGBM’s 90th-percentile model reaches 4.13 (past 3.8) while its separate binary classifier claims only a 6.3% chance of exceeding 3.8. The Bayesian posterior produces every summary from one joint distribution.</figcaption>
</figure>

Look closely at what this picture proves and what it does not. All three methods land near the same median (`2.88` to `2.98 mm/m`), so this example demonstrates **internal consistency**, not higher point accuracy. LightGBM’s 90th-percentile model places the upper end of its 80% interval at **`4.13 mm/m`** (well past `3.8`, which mathematically requires more than a 10% tail probability above `3.8`), yet its separate classifier outputs **`6.3%`**. Stitching separate models for point guesses, quantiles, and threshold probabilities allows those models to contradict one another. In the Bayesian model, the median (`2.91`), the 80% range, and the threshold probability (`28.5%`) are all read off one simulated predictive density, so they cannot disagree.

### Full 2026 holdout scorecard

Across all **63,335** unseen 2026 segments, the three forecasters separate along clear lines:

Code

``` sourceCode
m_dict = summary_meta["audit_metrics"]
audit_rows = []
for name in ["OLS", "LightGBM", "Bayesian (pymc.dims)"]:
    m = m_dict[name]
    audit_rows.append({
        "Forecaster": name,
        "MAE (IRI)": f"{m['mae']:.3f}",
        "80% coverage": f"{m['cov80']*100:.1f}%",
        "Brier (crit)": f"{m['brier']:.4f}",
        "Calib. slope": f"{m['calib_slope']:.2f}",
        "5-yr healing": f"{m['heal_5yr_pct']:.1f}%",
        "Top-10% crit. capture": f"{m['top10_crit_capture']*100:.1f}%",
        "Top-10% cost (P × traffic)": f"{m['top10_ruc_capture_traffic_weighted_rank']*100:.1f}%",
    })
md_table(pd.DataFrame(audit_rows))
```

<figure class="quarto-float quarto-float-tbl figure">
<table class="do-not-create-environment cell caption-top table table-sm table-striped small" style="width:96%;">
<colgroup>
<col style="width: 12%" />
<col style="width: 12%" />
<col style="width: 12%" />
<col style="width: 12%" />
<col style="width: 12%" />
<col style="width: 12%" />
<col style="width: 12%" />
<col style="width: 12%" />
</colgroup>
<thead>
<tr class="header">
<th>Forecaster</th>
<th>MAE (IRI)</th>
<th>80% coverage</th>
<th>Brier (crit)</th>
<th>Calib. slope</th>
<th>5-yr healing</th>
<th>Top-10% crit. capture</th>
<th>Top-10% cost (P × traffic)</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>OLS</td>
<td>0.651</td>
<td>81.8%</td>
<td>0.0768</td>
<td>0.68</td>
<td>0.0%</td>
<td>33.6%</td>
<td>31.8%</td>
</tr>
<tr class="even">
<td>LightGBM</td>
<td>0.648</td>
<td>69.8%</td>
<td>0.0812</td>
<td>0.65</td>
<td>33.3%</td>
<td>28.1%</td>
<td>26.0%</td>
</tr>
<tr class="odd">
<td>Bayesian (pymc.dims)</td>
<td>0.712</td>
<td>82.0%</td>
<td>0.0806</td>
<td>1.04</td>
<td>0.0%</td>
<td>30.8%</td>
<td>30.0%</td>
</tr>
</tbody>
</table>
<figcaption>Table 2: Out-of-sample 2026 audit across 63,335 unseen segments (covariates only). Counterfactual 5-yr healing measures the share of segments predicted to get smoother when age increases by 5 years.</figcaption>
</figure>

Code

``` sourceCode
fig = plot_2026_audit(audit_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-2026-audit-output-1.png" class="img-fluid figure-img" />
<figcaption>Figure 6: Held-out 2026 wave audit (63,335 segments). Left: reliability curves against the ideal diagonal. The stretch-hierarchical Bayesian model keeps a near-unit calibration slope (1.04 vs 0.68 OLS and 0.65 LightGBM) without flattening in the upper tail, though its intercept sits slightly high because equal-weighted stretches average rougher than segment-weighted highways. Right: share of measured 2026 excess road-user cost captured when inspecting by P(critical) × AADT.</figcaption>
</figure>

Read the scorecard honestly, warts and all:

1.  **Calibration slope is where hierarchy pays off immediately.** OLS (`slope = 0.68`) and LightGBM (`slope = 0.65`) flatten out in the upper tail because they treat 63,598 correlated 100 m segments on 2,844 stretches as independent observations. Our stretch-hierarchical model knows unseen stretches carry between-stretch spread `s_eta = 0.32`, keeping a near-unit logistic calibration slope (**`1.04`**) and holding **`82.0%`** empirical coverage on its 80% intervals (versus LightGBM’s **`69.8%`**). Its curve sits slightly below the diagonal in level because equal-weighted stretches are rougher on average than long highway stretches.
2.  **Segment-level MAE and Brier show a real tradeoff.** OLS achieves slightly lower segment-level MAE (`0.651` vs `0.712`) and Brier (`0.0768` vs `0.0806`; paired difference `+0.0038 ± 0.0003`), while the Bayesian model edges out LightGBM on Brier (`-0.0006 ± 0.0003`), critical-segment detection (`30.8%` vs `28.1%`), and both cost-capture rankings. Why does OLS slightly beat the Bayesian model on raw segment-level MAE? Because our stretch hierarchy weights each of the 2,844 stretches equally when estimating global effects, whereas long smooth highway stretches contain far more 100 m segments than short rough local stretches. OLS weights every 100 m row equally, helping segment-weighted MAE at the cost of overconfident probabilities.
3.  **Counterfactual aging splits the models apart.** Add five years to every 2026 segment’s age while holding all other covariates fixed: **LightGBM predicts that 33.3% of the network gets smoother** (`delta_5yr < 0`), faithfully reproducing survivorship bias from the training snapshot. Both log-linear OLS and our Bayesian model predict **0.0% healing**, with the Bayesian model allowing stretch-specific wear clocks instead of one global log-linear slope.
4.  **Inspection ranking survives contact with measured 2026 costs.** At a 10% inspection budget ranked by `P(critical) × traffic` and scored strictly against measured 2026 excess road-user cost (using Transpordiamet’s official Table 5), the Bayesian list captures **30.0%** of the wave’s excess cost (vs **26.0%** for LightGBM, **31.8%** for OLS, and **10.0%** for a random rota). Even ranking by unweighted `P(critical)` alone, it captures **23.9%** of measured excess user cost and **30.8%** of truly critical segments.

## Spending €50 million: separating traffic economics from forecasting

Moving from auditing today’s roughness to spending a five-year repair budget introduces a different decision rule. Under `KT_025_J7_r1`, resurfacing prices scale by traffic class from **€19/m²** (`7 m` width, light surface) on roads under 500 vehicles/day up to **€52/m²** (`9 m` width, SMA) above 6,000 vehicles/day. Rough pavement raises fuel, tire, maintenance, and travel-time costs for every vehicle; Transpordiamet’s Table 5 prices a heavy truck-trailer (`AR`) at **€1.248/km** at IRI 5.0 versus **€1.104/km** at IRI 1.0 (**+13.1%** per kilometre).

To isolate what the Bayesian deterioration model adds, and to avoid conflating Bayesian inference with elementary cost-benefit arithmetic, we compare **four** ways to spend the same **€50 million**:

1.  **Worst first (file IRI):** sort by measured roughness in the register.
2.  **Threshold first:** prioritize segments already past their critical limit, roughest first.
3.  **Static benefit / EUR (file IRI × traffic):** rank by 5-year avoided user cost per repair euro assuming today’s file roughness stays frozen. This baseline uses traffic economics with *no* deterioration model.
4.  **Bayesian benefit / EUR (2026–2031 posterior):** rank by expected 5-year avoided user cost per repair euro averaged over each segment’s anchored 2026–2031 posterior fan.

Code

``` sourceCode
fig = plot_budget_frontier(frontier_df)
plt.show()
```

    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-budget-frontier-output-2.png" class="img-fluid figure-img" />
<figcaption>Figure 7: Expected 5-year avoided road-user cost across repair budgets up to €100M under four rankings (KT_025_J7_r1 prices and user-cost table). Including the static benefit-per-euro baseline reveals that traffic pricing drives most of the gain over worst-first sorting.</figcaption>
</figure>

Code

``` sourceCode
f50_post = frontier_df[frontier_df["budget_meur"] == 50.0].set_index("ranking")
f50_stat = frontier_static_df[frontier_static_df["budget_meur"] == 50.0].set_index("ranking")
order_names = [
    "Worst first (file IRI)",
    "Threshold first (past critical, roughest)",
    "Static benefit / EUR (file IRI x traffic)",
    "Bayesian benefit / EUR (2026-2031 posterior)",
]
b_rows = []
for nm in order_names:
    b_rows.append({
        "Ranking rule": nm,
        "Resurfaced km": f"{f50_post.loc[nm, 'km']:.1f}",
        "Mean AADT": f"{f50_post.loc[nm, 'mean_aadt']:,.0f}",
        "5-yr benefit (posterior)": f"€{f50_post.loc[nm, 'benefit_meur']:.2f}M",
        "5-yr benefit (static check)": f"€{f50_stat.loc[nm, 'benefit_meur']:.2f}M",
    })
md_table(pd.DataFrame(b_rows))
```

<figure class="quarto-float quarto-float-tbl figure">
<table class="do-not-create-environment cell caption-top table table-sm table-striped small">
<colgroup>
<col style="width: 20%" />
<col style="width: 20%" />
<col style="width: 20%" />
<col style="width: 20%" />
<col style="width: 20%" />
</colgroup>
<thead>
<tr class="header">
<th>Ranking rule</th>
<th>Resurfaced km</th>
<th>Mean AADT</th>
<th>5-yr benefit (posterior)</th>
<th>5-yr benefit (static check)</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Worst first (file IRI)</td>
<td>317.9</td>
<td>341</td>
<td>€8.78M</td>
<td>€8.56M</td>
</tr>
<tr class="even">
<td>Threshold first (past critical, roughest)</td>
<td>317.8</td>
<td>342</td>
<td>€8.78M</td>
<td>€8.57M</td>
</tr>
<tr class="odd">
<td>Static benefit / EUR (file IRI x traffic)</td>
<td>238.9</td>
<td>1,095</td>
<td>€13.16M</td>
<td>€12.68M</td>
</tr>
<tr class="even">
<td>Bayesian benefit / EUR (2026-2031 posterior)</td>
<td>237.2</td>
<td>1,130</td>
<td>€13.20M</td>
<td>€12.67M</td>
</tr>
</tbody>
</table>
<figcaption>Table 3: What €50 million buys under four rankings, scored both under the 2026–2031 posterior and (as a non-circular check) under flat file-IRI user costs.</figcaption>
</figure>

Adding the static benefit-per-euro baseline keeps the conclusion honest:

- **Most of the economic jump comes from pricing traffic, not from MCMC.** Switching from roughness-only sorting (`317.9 km` averaging `341` vehicles/day, **€8.78M** avoided cost) to static benefit-per-euro (`238.9 km` averaging `1,095` vehicles/day, **€13.16M**) captures almost the entire headline gain. Any analysis that compares a traffic-weighted Bayesian score only against unweighted file roughness would misattribute traffic weighting to Bayesian modeling.
- **What the Bayesian model adds on top is targeted and specific.** Scoring on the 2026–2031 posterior, the Bayesian ranking edges ahead to **€13.20M** (`237.2 km`, shifting average daily traffic up to **`1,130`** vehicles/day) by pulling forward younger, faster-wearing stretches that have not yet peaked in today’s file. Scored on static flat IRI (the non-circular check), it stays virtually tied with the static optimum (`€12.67M` vs `€12.68M`), meaning forward-looking prioritization sacrifices almost nothing in immediate payoff.

## Where the silent kilometres live, and where to send the survey van

The model’s sharpest network-level contribution is surfacing the **184.6 km of silent risk**: segments that sit below their official critical limit in today’s register yet carry at least 50% posterior odds of crossing it by 2031.

Code

``` sourceCode
fig = plot_silent_and_van(fc_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-silent-and-van-output-1.png" class="img-fluid figure-img" />
<figcaption>Figure 8: Left: exact breakdown of the 184.6 silent-risk kilometres (acceptable today, ≥50% risk by 2031) by national road class. Right: survey-van priority score highlighting borderline, higher-traffic, staler segments where a fresh laser pass most changes planning calls.</figcaption>
</figure>

| Road class | Modeled network (km) | ≥50% critical by 2031 (km) | ≥50% critical, `b_heavy = 0` sensitivity (km) | Silent risk: acceptable now, ≥50% by 2031 (km) | Share of silent km |
|----|---:|---:|---:|---:|---:|
| Main corridors (`põhimaanteed`) | 1,795.4 | 4.7 | 5.0 | **0.4** | **0.2%** |
| Secondary roads (`tugimaanteed`) | 2,329.3 | 109.2 | 109.9 | **14.3** | **7.7%** |
| Local national roads (`kõrvalmaanteed`) | 8,457.4 | 1,162.0 | 1,154.1 | **169.9** | **92.1%** |
| **Total** | **12,582.1** | **1,275.9** | **1,269.0** | **184.6** | **100.0%** |

Every column sums to 100%. Main corridors like Road 1 (Tallinn–Narva) and Road 4 (Via Baltica) contribute **0.4 km** (0.2%) of the silent-risk subset and **4.7 km** of total 2031 high-risk length. That figure barely moves (`5.0 km`) even when we switch off the protective `b_heavy` term completely, because main corridors currently sit far below their roughness limits. Nearly the entire silent-risk pool (**99.8%**, or **184.2 km**) sits one layer down on local and secondary feeder roads (`169.9 km` local, `14.3 km` secondary).

One boundary matters here before translating roughness maps into European logistics or defense claims: **surface roughness (IRI) is not structural corridor resilience.** A low IRI score on a main highway tells you the asphalt rides smoothly today; it does not tell you whether bridges, culverts, or pavement sub-bases can carry sustained heavy military convoys or absorb diverted freight without cracking. What this model *does* show is where surface deterioration accumulates outside the trunk lines, on the feeder network connecting depots, farms, factories, and detour routes.

Finally, calibrated uncertainty guides measurement as well as repair. Because half the register is at least one survey season old, we can score every segment with an explicit decision-uncertainty heuristic (distinct from a formal expected value of sample information, EVSI, which would require modeling the full future repair optimization), defined as:

\text{van\\priority}\_i = p_i(1 - p_i) \cdot \text{AADT}\_i \cdot L_i \cdot \big(1 + 0.5\\\text{staleness}\_i\big),

where p_i is the segment’s 2031 critical probability, L_i is segment length in km, and \text{staleness}\_i = 2026 - t_i. The term p_i(1 - p_i) peaks at 50/50 borderline calls and vanishes where a road is clearly safe or clearly failed. The resulting map on the right of the figure above looks very different from the opening roughness map: the survey van goes where a fresh measurement can flip an active decision on a busy stretch, rather than re-confirming roads everyone already knows are broken.

## Considerations

Five limits bound every number in this prototype:

- **Space stands in for time.** The public WFS serves only each segment’s latest laser reading, not the historical archive of repeated surveys. Wear rates are inferred cross-sectionally across ages and pooled within construction stretches. Validating multi-year longitudinal trajectories requires Transpordiamet’s multi-wave archive.
- **Anchored fans show parametric wear uncertainty, not random-walk volatility.** The 2031 projection holds each segment’s measured starting IRI fixed and propagates uncertainty in global parameters and stretch temperament \eta_g. Because long stretches (40–70 segments) pin \eta_g tightly, their wear-rate bands are narrow; unmodeled year-to-year weather or freeze-thaw shocks would widen real 2031 spreads.
- **Survivorship bias makes forward risk conservative.** Fast-failing roads leave the sample via resurfacing, flattening \gamma to `0.40` and pushing `b_heavy` negative (`-0.25`). The 2031 high-risk and silent-risk totals should be read as lower bounds on what an unmaintained network would face.
- **The 2026 audit validates cross-sectional detection, not 2031 forecasts or €50M budgets.** Holding out the unseen 2026 wave proves clean calibration (`slope = 1.04`) and zero-healing physics on unseen segments from covariates alone. Multi-year forecast calibration remains untested without longitudinal waves, and the posterior-scored €50M frontier evaluates the Bayesian ranking under its own posterior (which is why we also report the static-IRI score alongside it).
- **Simplified economics and surface-only scope.** Costs use `KT_025_J7_r1` unit prices and user-cost tables without works bundling, detour delays, falling-weight deflectometer bearing capacity, or bridge inspection records.

## Conclusions

1.  **Static asset registers record maintenance policy alongside physical wear.** Taking Estonia’s open road snapshot at face value suggests that heavy trucks smooth asphalt and that old pavements stop aging, causing unconstrained gradient boosting to predict that one third of the network heals over five years.
2.  **Hierarchical structure in `pymc.dims` resolves both identifiability and calibration.** Placing temperament at the construction-stretch level across five named dimensions (`family`, `region`, `road_class`, `stretch`, `segment`) eliminates single-segment non-identifiability, converges in 47 seconds with `nutpie` (`max R-hat = 1.005`, `0` divergences), and yields well-calibrated unseen-wave probabilities (`slope = 1.04` vs `0.68` OLS and `0.65` LightGBM).
3.  **Separate traffic economics from forecasting.** On a €50M repair budget, pricing traffic via static benefit-per-euro produces most of the gain over roughness-only sorting (€8.78M to €13.16M); the deterioration model’s distinct value lies in catching **184.6 km of silent-risk segments** (92% on local national roads), pulling forward faster-wearing stretches, and guiding borderline laser inspections.
4.  **Transparency is reusable infrastructure.** Estonia publishes enough open pavement data to build and audit this entire pipeline in public view, and the same three-part structure (a material baseline, a strictly positive wear clock, and cohort-level temperament) transfers cleanly to any periodically inspected fleet of physical assets.

## Appendix: diagnostics and reproducibility

### Full-fit sampling diagnostics

| Metric | Value |
|----|----|
| Training segments (`<= 2025` waves) | 63,598 across 2,844 stretches |
| Sampler | `nutpie` (4 chains × 2,000 draws, 1,500 tune) |
| Wall-clock runtime (Apple Silicon) | 46.8 s |
| Divergent transitions | 0 |
| Worst R-hat (all global parameters) | 1.005 |
| Minimum bulk ESS (all global parameters) | 558 (`r0`) |

### Reproducibility pipeline

All raw layers come from Transpordiamet’s public WFS (`teeregister.mnt.ee/290424/wfs`) and `KT_025_J7_r1` (2021), downloaded December 2026:

``` sourceCode
python articles/when_old_roads_look_fine/src/data.py          # WFS GeoJSON layers -> estonia_roads.parquet
python articles/when_old_roads_look_fine/src/run_pipeline.py  # pymc.dims fit, 2026 audit, 2031 forecast, €50M frontier
quarto render articles/when_old_roads_look_fine/when_old_roads_look_fine.qmd --execute
```

### Glossary

- **IRI (International Roughness Index):** Laser-measured vertical suspension bounce per unit distance, in mm/m; fresh highway asphalt sits near `0.8`, while critical limits range from `3.0` to `4.5`.
- **Critical limit:** Official roughness threshold per maintenance group (`C1`–`C4`) signaling that reconstruction or resurfacing should be planned.
- **Stretch (construction cohort):** Contiguous segments sharing road number, construction year, pavement family, and survey wave.
- **Calibration slope:** Logistic recalibration slope linking predicted log-odds to observed outcomes (`1.0` is ideal; `< 1.0` signals overconfidence).
- **Brier score:** Mean squared error of predicted event probabilities; lower is better.
- **Space-for-time inference:** Estimating aging curves by comparing younger and older assets in one snapshot when longitudinal histories are unavailable.

## References

1.  Transpordiamet, *Eesti teeregister* (Estonian Road Register), open dataset and public WFS service (`teeregister.mnt.ee/290424/wfs`). Estonian Open Data Portal: <https://andmed.eesti.ee/datasets/eesti-teeregister>
2.  Transpordiamet, *Kattega teede rekonstrueerimise objektide valimine* (Paved road reconstruction selection methodology, `KT_025_J7_r1`, 20.12.2021): <https://transpordiamet.ee/media/163/download>
3.  Transpordiamet, *Teeregister* portal and road condition reports: <https://www.transpordiamet.ee/en/node/143>
4.  Mangel, M., & Samaniego, F. J. (1984). *Abraham Wald’s work on aircraft survivability*. Journal of the American Statistical Association, 79(386), 259–267.
5.  Sayers, M. W., Gillespie, T. D., & Paterson, W. D. O. (1986). *Guidelines for Conducting and Calibrating Road Roughness Measurements*. World Bank Technical Paper No. 46.
6.  PyMC Developers, *`pymc.dims` — Dimension-aware probabilistic modeling in PyMC*: <https://www.pymc.io/projects/docs/en/stable/api/dims.html>

Environment watermark

``` sourceCode
%load_ext watermark
%watermark -n -u -v -iv -w -p pymc,pytensor,nutpie,arviz,lightgbm,scikit-learn
```

    Last updated: Fri, 18 Dec 2026

    Python implementation: CPython
    Python version       : 3.12.16
    IPython version      : 9.19.1

    pymc        : 6.5.0
    pytensor    : 3.4.1
    nutpie      : 0.16.11
    arviz       : 1.3.0
    lightgbm    : 4.7.0
    scikit-learn: 1.10.0

    IPython   : 9.19.1
    arviz     : 1.3.0
    json      : 2.0.9
    matplotlib: 3.11.2
    numpy     : 2.5.5
    pandas    : 3.1.2
    pymc      : 6.5.0

    Watermark: 2.6.0
