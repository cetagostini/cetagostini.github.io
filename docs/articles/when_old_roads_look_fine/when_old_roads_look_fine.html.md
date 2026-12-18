# When Old Roads Look Fine: Modeling Road Deterioration with PyMC Dims

> How well does a Bayesian road model in PyMC 6.5 predict roughness? A comparison with 63,335 readings from Estonia’s 2026 survey that the models did not use for fitting.

By Carlos Trujillo · 2026-12-18

Source: https://cetagostini.github.io/articles/when_old_roads_look_fine/when_old_roads_look_fine.html

## Introduction

Two Estonian road segments have almost the same surface roughness: 3.16 and 3.17 mm/m. A repair list sorted by roughness puts them side by side. But the first reading dates from 2026, when the pavement was eight years old. The second dates from 2025, when the pavement was only five.

Which road should the survey van visit next? Estonia’s public Road Register gives a laser reading for each segment, but only the latest one. A new surface replaces an old one in the file. The older pavements that remain tell a story about maintenance as well as wear.

A Bayesian model in **PyMC 6.5** pools readings from roads of similar construction. It can flag segments that look acceptable today under a scenario with no further repairs. It cannot turn a single snapshot into evidence of how fast either road will deteriorate.

The December 2026 snapshot allows a check against measurements. The model comes close to the right count overall, yet overstates risk for the segments it ranks highest. That matters when deciding where to send the van or how to spend **€50 million**.

## Quick summary

- **The comparison:** The Bayesian model predicts a crossing rate of 8.71% for 63,335 readings left out of fitting. The observed rate is 9.23%. The errors informed model revisions, so this comparison is exploratory.
- **The projection:** Without repairs, the model flags 208.0 km that met the threshold at their last survey. The register cannot verify how many will cross it by 2031.
- **The budget:** Ranking repairs by estimated benefit per euro accounts for most of the gain over sorting by roughness. Projecting wear adds about €32,000 in modeled benefits on a €50 million budget.

## What Estonia publishes about its roads

[Transpordiamet’s public WFS](https://andmed.eesti.ee/datasets/eesti-teeregister) supplies six layers. Road numbers, carriageways and kilometre intervals link the records. The join falls back to road number and interval when carriageway data do not match.

1.  **`ms:n_tasas`** — International Roughness Index (IRI, mm/m), survey date and geometry in EPSG:3301. The laser survey reports roughness for sections of about 100 m.
2.  **`ms:n_kate`** — surface material and construction year (`kataasta`).
3.  **`ms:n_liiklussagedus`** — annual average daily traffic (AADT) for 2025. The vehicle groups are cars and vans (`SAPA`), rigid trucks and buses (`VAAB`), and truck-trailers (`AR`).
4.  **`ms:n_kulmakerked`** — mapped frost-heave damage. Any overlap on the same road sets a flag, regardless of the record date.
5.  **`ms:n_mnta_haldus`** — management region (`Ida-Eesti`, `Lääne-Eesti`, `Lõuna-Eesti`, `Põhja-Eesti`).
6.  **`ms:n_liigitus`** — every retained row says `riigitee` (national road). The analysis treats roads 1–11 and 92 as main roads. It groups the other numbers from 12 to 95 as secondary roads. The remaining roads in the snapshot have four or five digits and count as local.

**What counts as critical?** Transpordiamet sets separate IRI limits for rural and built-up sections in [KT_025_J7_r1, sections 10.1–10.3](https://transpordiamet.ee/media/163/download). Above 6,000 vehicles per day, the rural C1 limit is 3.0 mm/m. The built-up D1 limit is 4.0 mm/m.

The snapshot lacks that distinction. This analysis uses **rural thresholds as a proxy** across the network. The C1–C4 cutoffs are 3.0, 3.5, 3.8 and 4.5 mm/m. Table 1 leaves main roads with at most 500 vehicles per day unclassified. The analysis assigns C3 to those 19 segments.

Here, “critical” means that IRI strictly exceeds the proxy threshold. It does not mean that the agency selected the segment for repair.

Load assembled Estonia Road Register table and precomputed pipeline artifacts

``` sourceCode
import inspect
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from IPython.display import Markdown, display

ARTICLE_DIR = Path(".").resolve()
if not (ARTICLE_DIR / "src").exists():
    ARTICLE_DIR = Path("articles/when_old_roads_look_fine").resolve()
sys.path.insert(0, str(ARTICLE_DIR))

from src.model import (
    RoadEncoder,
    build_deterioration_model,
    cohort_design,
    cohort_index,
    contiguous_pairs,
    forecast_anchored,
    make_stretch_id,
)
from src.plots import (
    plot_2026_audit,
    plot_budget_frontier,
    plot_dot_vs_shape,
    plot_naive_paradox,
    plot_network_map,
    plot_prior_vs_posterior,
    plot_silent_and_van,
    plot_twin_roads,
)
from src.run_pipeline import audit_table, check_fit, verify_results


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
summary_meta = verify_results()
post_summary = pd.read_csv(res_dir / "posterior_summary.csv", index_col=0)
with np.load(res_dir / "posterior_global_draws.npz") as archive:
    draws = dict(archive)
frontier_df = pd.read_csv(res_dir / "budget_frontier.csv")
frontier_static_df = pd.read_csv(res_dir / "budget_frontier_static_scored.csv")

# Rebuild the plotted predictions from the verified full fit.
audit_df = audit_table(train, test_2026, enc, draws)
fc_df = df.assign(**forecast_anchored(df, enc, draws, horizon_years=0))

print(f"Register rows: {n_raw:,} | Excluded cobblestone: {n_cobble} | Modeled paved segments: {len(df):,}")
print(f"Modeled length: {df['pikkus'].sum()/1000:,.1f} km | Above proxy at survey: {df['is_critical'].mean()*100:.2f}%")
```

    Register rows: 126,936 | Excluded cobblestone: 3 | Modeled paved segments: 126,933
    Modeled length: 12,582.2 km | Above proxy at survey: 8.91%

The assembled table contains 126,936 segments. Removing three cobblestone sections (`munakivitee`) leaves 126,933. The recorded predictors have no missing values.

| Metric | Value |
|----|---:|
| National paved segments modeled (100 m) | 126,933 (3 cobblestone excluded) |
| Modeled network length | 12,582.2 km |
| Covariate coverage (pavement, age, traffic, region, class) | 100.0% |
| Survey waves: 2023 / 2024 / 2025 (training split) | 429 / 439 / 62,730 (total 63,598) |
| Survey wave: 2026 (excluded from fitting) | 63,335 |
| Above the proxy threshold at survey | 8.91% (8.59% in 2023–2025, 9.23% in 2026) |

Code

``` sourceCode
fig = plot_network_map(df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-network-map-output-1.png" class="img-fluid figure-img" alt="Map of Estonia with the paved road network coloured by IRI relative to the rural cutoff." />
<figcaption>Figure 1: Measured roughness relative to the rural threshold proxy. A value above one marks a crossing at the last survey.</figcaption>
</figure>

The map combines four survey years. About half the readings date from 2026. Most of the rest come from 2025, but 868 still date from 2023 or 2024. The asphalt keeps aging after the van moves on.

## Why old roads look fine in the register

Start with the 63,598 segments surveyed before 2026. How does roughness vary with pavement age and heavy traffic?

Code

``` sourceCode
fig = plot_naive_paradox(train)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-naive-paradox-output-1.png" class="img-fluid figure-img" alt="Age curves for four pavement families and median IRI by heavy-traffic decile." />
<figcaption>Figure 2: The age curves show bins up to 70 years with at least 40 readings per material. The busiest heavy-traffic decile has the lowest median roughness.</figcaption>
</figure>

Stone mastic has a median IRI of 0.82 mm/m up to age three and 0.75 at 16–22 years. Asphalt concrete rises from 0.76 to 1.51 over the same bins. The busiest heavy-traffic decile has a median of 0.83, against 2.80 for the quietest.

Abraham Wald faced a related selection problem when he studied damage to aircraft that returned from combat (Mangel & Samaniego, 1984). The register also shows survivors. If crews replace fast-wearing surfaces early, those surfaces disappear from the older age groups. Busy corridors may also have stronger construction or more frequent repairs.

The pattern does not imply that trucks smooth asphalt. A flexible regression can learn these patterns without learning what happens when repairs stop.

## A dimension-aware wear model in `pymc.dims`

How much of a rough reading belongs to the individual segment, and how much does it share with other segments? With one reading per segment, an independent segment effect and measurement noise compete for the same variation.

A **construction cohort** groups segments by road number, construction year, material family, survey year, management region and road class. The model calls this dimension `stretch`. Cohorts can include separate sections of the same road. They need not be contiguous or share a carriageway.

Training covers **2,876 cohorts** with a median of 11 readings. Of the 5,312 cohorts across all waves, 907 contain one segment. Replicated cohorts help estimate the variation within and between groups. Singletons borrow those estimates.

**Cohort size carries information.** Among the 502 singletons in training, 45.8% exceed the cutoff. Among the 11,341 segments in cohorts larger than 100, only 1.4% do. Each model gets the log of the cohort size relative to ten readings. Survey coverage and how crews divide up a road can affect that count.

The model assumes positive wear without repairs. Let f_g, r_g, c_g and a_g denote the material family, region, class and age of cohort g. Age equals survey year minus construction year, with a minimum of half a year.

Heavy traffic counts trucks and buses per day. The encoder standardises the log of one plus this count using the training mean and standard deviation. It clips the result to \[-2.5,2.5\] before averaging within each cohort. That mean, h_g, enters the ten-year wear scale:

\text{wear}\_{10,g} = \exp\\\big(r_0 + r\_{\text{fam}}\[f_g\] + u\_{\text{reg}}\[r_g\] + u\_{\text{cls}}\[c_g\] + \beta\_{\text{heavy}}\\ h_g\big)

s_g = \beta\_{\text{size}}\log(n_g/10), \qquad \mu_g = \log\\\Big(\text{iri0}\[f_g\] + \text{wear}\_{10,g} \cdot \left(\frac{a_g}{10}\right)^{\gamma}\Big) + s_g

\theta_g \sim \mathcal{N}(\mu_g,\\ s\_\eta), \qquad \log(\text{IRI}\_i) \sim \mathcal{N}\\\big(\theta\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i,\\ \sigma\[f_i\]\big)

The model measures age in decades, with \gamma controlling the curvature of wear. The baseline \text{iri0} refers to a cohort of ten segments, where the size adjustment s_g vanishes. The cohort shares a log roughness \theta_g. The frost flag shifts individual readings. The Normal distributions above use standard deviations.

**Adjacent readings carry less information than independent ones.** The last equation describes one reading at a time. Within a cohort and carriageway, residuals follow a first-order autoregression. Neighbours have correlation \rho, segments two steps apart have correlation \rho^2, and a gap starts a new run. The training sample contains 60,146 adjacent pairs.

The code uses five named dimensions: `family`, `region`, `road_class`, `stretch` and `segment`. Each cohort has a centered log roughness. The four regional offsets use a noncentered parameterization so the sampler can explore small regional spreads.

``` sourceCode
def cohort_index(df):
    """Count complete survey cohorts without consulting any roughness readings."""
    codes, labels = pd.factorize(make_stretch_id(df), sort=True)
    return codes, labels, np.log(np.bincount(codes) / 10.0)
```

``` sourceCode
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
```

``` sourceCode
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
```

``` sourceCode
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
```

The live example selects 500 complete training cohorts rather than individual segments. It uses the same model as the full fit. The figures and decision tables use the separate full fit.

``` sourceCode
ids = make_stretch_id(train)
sample = np.random.default_rng(42).choice(np.unique(ids), size=500, replace=False)
demo = train[ids.isin(sample)].reset_index(drop=True)
with build_deterioration_model(demo, enc):
    demo_idata = pm.sample(
        nuts_sampler="nutpie", draws=2000, tune=1500, chains=4,
        target_accept=0.95, progressbar=False, random_seed=42,
    )
demo_stats = check_fit(demo_idata)
print(f"Live fit: {len(demo):,} segments in {len(sample)} cohorts")
print(f"Divergences: {demo_stats['divergences']} | Max R-hat: {demo_stats['max_rhat']:.4f}")
print(f"Min ESS: bulk {demo_stats['min_ess_bulk']:.0f}, tail {demo_stats['min_ess_tail']:.0f}")
print(f"Min E-BFMI: {demo_stats['min_bfmi']:.3f}")
```

    NUTS[nutpie]: [iri0, r0, r_fam, sigma_reg, z_reg, u_cls, b_heavy, b_frost, gamma, b_size, s_eta, theta_stretch, sigma, rho]

    Live fit: 10,647 segments in 500 cohorts
    Divergences: 0 | Max R-hat: 1.0058
    Min ESS: bulk 593, tail 951
    Min E-BFMI: 0.850

The full fit uses four `nutpie` chains with 1,500 tuning steps and 4,000 retained draws per chain. The [appendix](#full-fit-sampling-diagnostics) reports diagnostics across all parameters, including the cohort effects.

### What 63,598 training segments taught the posterior

The table shows selected estimates from the full fit. The material baselines describe the model at age zero. They are extrapolations, especially for materials that no longer appear on new roads.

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
    ("b_size", "Log cohort size coefficient"),
    ("rho", "Adjacent residual correlation"),
    ("gamma", "Age curve exponent (gamma)"),
    ("s_eta", "Between-cohort log-IRI SD"),
    ("sigma[asphalt_concrete]", "Within-cohort log-IRI SD (asphalt concrete)"),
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
<td>1.018</td>
<td>0.054</td>
<td>2,108</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Fresh baseline IRI: asphalt concrete</td>
<td>1.059</td>
<td>0.049</td>
<td>970</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Fresh baseline IRI: stabilised mix</td>
<td>2.279</td>
<td>0.086</td>
<td>1,466</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>Fresh baseline IRI: oil-shale concrete*</td>
<td>1.393</td>
<td>0.404</td>
<td>2,436</td>
<td>1.001</td>
</tr>
<tr class="odd">
<td>Fresh baseline IRI: dressed gravel</td>
<td>1.924</td>
<td>0.126</td>
<td>1,736</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>Road class log-wear: main corridors</td>
<td>-0.665</td>
<td>0.134</td>
<td>949</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Road class log-wear: secondary roads</td>
<td>+0.142</td>
<td>0.069</td>
<td>1,218</td>
<td>1.003</td>
</tr>
<tr class="even">
<td>Road class log-wear: local national roads</td>
<td>+0.523</td>
<td>0.075</td>
<td>1,000</td>
<td>1.002</td>
</tr>
<tr class="odd">
<td>Region log-wear: Ida-Eesti (East)</td>
<td>-0.003</td>
<td>0.024</td>
<td>8,649</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Region log-wear: Lääne-Eesti (West)</td>
<td>-0.033</td>
<td>0.021</td>
<td>10,690</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Region log-wear: Lõuna-Eesti (South)</td>
<td>+0.074</td>
<td>0.022</td>
<td>9,364</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Region log-wear: Põhja-Eesti (North)</td>
<td>-0.039</td>
<td>0.025</td>
<td>8,946</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Heavy-vehicle log-wear (per SD log heavy AADT)</td>
<td>-0.225</td>
<td>0.019</td>
<td>6,637</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Frost-heave offset on log IRI (+1 if flagged)</td>
<td>+0.057</td>
<td>0.008</td>
<td>18,128</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Log cohort size coefficient</td>
<td>-0.168</td>
<td>0.004</td>
<td>7,428</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Adjacent residual correlation</td>
<td>0.428</td>
<td>0.004</td>
<td>11,928</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Age curve exponent (gamma)</td>
<td>0.635</td>
<td>0.042</td>
<td>1,051</td>
<td>1.003</td>
</tr>
<tr class="even">
<td>Between-cohort log-IRI SD</td>
<td>0.233</td>
<td>0.004</td>
<td>10,022</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Within-cohort log-IRI SD (asphalt concrete)</td>
<td>0.284</td>
<td>0.002</td>
<td>18,140</td>
<td>1.000</td>
</tr>
</tbody>
</table>
<figcaption>Table 1: Selected estimates from 16,000 draws across the four chains. The training sample contains 63,598 segments.</figcaption>
</figure>

*\*The youngest oil-shale ash concrete in the snapshot was 34 years old at survey.*

Code

``` sourceCode
fig = plot_prior_vs_posterior(draws)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-prior-vs-posterior-output-1.png" class="img-fluid figure-img" alt="Prior and posterior distributions of the heavy-traffic coefficient and age exponent, with intervals for road class and frost." />
<figcaption>Figure 3: The fitted heavy-traffic coefficient changes sign relative to the prior mean. The fitted age curve is concave.</figcaption>
</figure>

**The traffic result survives adjustment.** The heavy-vehicle coefficient has a prior mean of +0.2 and a posterior mean of −0.225. Even within a road class and material family, heavier traffic predicts a smaller wear scale. The snapshot cannot tell whether construction, maintenance or another factor explains that association.

The age exponent has a posterior mean of 0.635. At that value, the curve rises more slowly as pavement ages. The model rules out spontaneous improvement by construction. The data alone cannot establish that shape.

Road class separates the fitted wear scales more than region does. The local and main coefficients differ by 1.19 on the log scale. The largest regional contrast is 0.11. The frost flag adds 0.057 to fitted log IRI.

The size coefficient is −0.168. Doubling the cohort size predicts about 11% lower median roughness, other inputs held fixed. Extending a survey would not make the road smoother.

## Two roads, one reading, different risks

Return to the two roads in the opening. How much rougher is each cohort than the model would predict from its characteristics?

Write y_i = \log(\text{IRI}\_i) and \mu\_{\text{det},i} = \mu\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i. The cohort offset is \eta_g = \theta_g - \mu_g. Conditional on a draw of the global parameters \phi, the Normal likelihood gives an exact update:

w_i = 1 - d_i \frac{\rho}{1+\rho}, \qquad v_g = \left(\frac{1}{s\_\eta^2} + \frac{\sum\_{i \in g} w_i}{\sigma\_{f_g}^2}\right)^{-1}

m_g = \frac{v_g}{\sigma\_{f_g}^2}\sum\_{i \in g} w_i(y_i - \mu\_{\text{det},i}), \qquad \eta_g \mid \mathbf{y}\_g,\phi \sim \mathcal{N}(m_g, \sqrt{v_g}).

Here v_g denotes the conditional variance and d_i counts the neighbours that touch segment i in its run. At the fitted correlation of 0.428, an isolated reading gets weight 1, an endpoint 0.70 and an interior reading 0.40.

Each survey wave has its own cohorts. For the projection, the 2026 readings inform their cohort offsets without changing the global fit. The predictions average over 400 global draws, 100 from each chain.

A roughness offset is not a measured wear rate. **The projection assumes that the cohort offset, size adjustment and frost effect all scale future wear.**

It holds the last reading fixed and adds wear without further repairs. For segment i in cohort g, surveyed in year t_i, the scenario gives:

\text{IRI}\_i(t) = \text{IRI}\_i + \exp\\\big(s_g + \eta_g + \beta\_{\text{frost}}\\\text{frost}\_i\big)\\\text{wear}\_{10,g} \left\[\left(\frac{a_g + (t - t_i)}{10}\right)^{\gamma} - \left(\frac{a_g}{10}\right)^{\gamma}\right\].

Both segments have asphalt concrete and the same C3 cutoff of 3.8 mm/m. Their readings differ by just 0.01 mm/m, but the second road has an extra year to reach the cutoff.

Code

``` sourceCode
fig = plot_twin_roads(fc_df, draws, enc, oid_a=15029570, oid_b=13657627)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-twin-roads-output-1.png" class="img-fluid figure-img" alt="The probability of exceeding 3.8 mm/m by 2031 is 6.2% for road A and 84.5% for road B." />
<figcaption>Figure 4: Each projection starts at the last survey. Shading shows the middle 80% of projected roughness without further repairs.</figcaption>
</figure>

| Segment | Road | Vehicles/day | Cohort size | 2031 IRI, middle 80% | Chance above 3.8 |
|----|----|---:|---:|---:|---:|
| A | `20170 Märjamaa-Konuvere tee` | 709 | 3 | 3.58–3.78 | **6.2%** |
| B | `16136 Taebla-Kullamaa tee` | 640 | 9 | 3.78–4.00 | **84.5%** |

Segment B would merit a second look under these assumptions. It has younger pavement and an older reading. The fitted curve assigns more wear to those early years. Neither segment has a second reading to check that prediction.

The grouping matters too. The three sections in A’s cohort start at kilometres 0, 6.0 and 6.1. Daily traffic ranges from 709 to 3,798 vehicles. Fitting and predicting with the same cohort average keeps the comparison consistent. It does not make these sections interchangeable.

## What the 2026 survey can test

Now set aside the 2026 roughness readings. Can the models predict which segments exceeded their thresholds that year, using only the other fields in the snapshot?

The training set contains 63,598 readings from 2023–2025. The holdout contains 63,335 segments on 638 roads. Both sets include 77 of the same road numbers. This is a new survey wave, not a set of entirely new roads. The predictors come from the assembled snapshot, not an archive of what planners knew before each survey.

The 2026 errors prompted two changes. All three models gained a cohort size predictor, and the Bayesian model now accounts for neighbouring errors. None uses the 2026 roughness readings for fitting. An independent test would need a new survey wave.

For this comparison, the Bayesian prediction averages over the unknown cohort offset and the noise in one reading. It uses no neighbouring readings from 2026. **This comparison cannot validate the five-year projections or the budget ranking.**

Two baselines use segment traffic instead of cohort averages. Both include age, log age, log cohort size, material, region, class and frost. The log-linear baseline uses a small ridge penalty (`1e-6`) and a residual standard deviation for each family. The tables label this near-OLS fit “OLS”.

LightGBM fits separate models for the median and the 10th and 90th percentiles. Its binary classifier also gets the segment’s proxy threshold. The other methods evaluate their predictive distributions at that threshold.

### Coherence versus accuracy on one held-out segment

Consider `22252 Lohkva-Kabina-Vanamõisa tee`. The segment has a stabilised surface, an age of 41 years and a cutoff of 3.8. The 2026 survey recorded 3.82 mm/m.

Code

``` sourceCode
fig = plot_dot_vs_shape(audit_df, draws, enc, oid=15066018)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-dot-vs-shape-output-1.png" class="img-fluid figure-img" alt="Median and interval predictions for a held-out segment, with the Bayesian density shaded above the cutoff." />
<figcaption>Figure 5: Three predictions for the same segment. The shaded area under the Bayesian density gives the probability of exceeding the cutoff.</figcaption>
</figure>

LightGBM puts the 90th percentile at 4.25 mm/m. Its separate classifier gives a 17.6% probability of exceeding 3.8. Those two predictions agree on this segment.

Across the survey, they disagree on **5,018 segments (7.9%)**. A 90th percentile above the cutoff implies at least a 10% chance of crossing it. The classifier can give less than 10%, or make the opposite error when the percentile falls below the cutoff.

Code

``` sourceCode
cutoff = audit_df["iri_crit"]
for model in ("lgb", "ols", "bayes"):
    upper = audit_df[f"{model}_q90"]
    risk = audit_df[f"{model}_p_crit"]
    conflicts = ((upper > cutoff) & (risk < .1)) | ((upper < cutoff) & (risk > .1))
    print(f"{model}: {conflicts.sum():,} / {len(conflicts):,}")
```

    lgb: 5,018 / 63,335
    ols: 0 / 63,335
    bayes: 0 / 63,335

The Bayesian median of 3.29, the 80% interval of 2.07–5.25 and the crossing probability of 34.8% come from one distribution. As with OLS, the estimates agree by construction. That does not make them accurate.

### Full 2026 holdout scorecard

A calibration slope describes how much the predicted log-odds need to spread or shrink. It cannot tell whether the model predicts too many crossings on average. For that, compare each model’s mean probability with the observed share of **9.23%**.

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
        "Mean risk": f"{m['predicted_prevalence']*100:.2f}%",
        "Intercept": f"{m['calib_intercept']:+.2f}",
        "Slope": f"{m['calib_slope']:.2f}",
    })
md_table(pd.DataFrame(audit_rows))
```

<figure class="quarto-float quarto-float-tbl figure">
<table class="do-not-create-environment cell caption-top table table-sm table-striped small" style="width:98%;">
<colgroup>
<col style="width: 14%" />
<col style="width: 14%" />
<col style="width: 14%" />
<col style="width: 14%" />
<col style="width: 14%" />
<col style="width: 14%" />
<col style="width: 14%" />
</colgroup>
<thead>
<tr class="header">
<th>Forecaster</th>
<th>MAE (IRI)</th>
<th>80% coverage</th>
<th>Brier (crit)</th>
<th>Mean risk</th>
<th>Intercept</th>
<th>Slope</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>OLS</td>
<td>0.644</td>
<td>81.3%</td>
<td>0.0754</td>
<td>10.26%</td>
<td>-0.58</td>
<td>0.69</td>
</tr>
<tr class="even">
<td>LightGBM</td>
<td>0.614</td>
<td>68.2%</td>
<td>0.0746</td>
<td>8.58%</td>
<td>-0.42</td>
<td>0.68</td>
</tr>
<tr class="odd">
<td>Bayesian (pymc.dims)</td>
<td>0.647</td>
<td>82.3%</td>
<td>0.0744</td>
<td>8.71%</td>
<td>-0.32</td>
<td>0.76</td>
</tr>
</tbody>
</table>
<figcaption>Table 2: Accuracy and calibration for 63,335 segments in the 2026 survey. Lower mean absolute error (MAE) and Brier scores are better.</figcaption>
</figure>

Code

``` sourceCode
fig = plot_2026_audit(audit_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-2026-audit-output-1.png" class="img-fluid figure-img" alt="Reliability curves and the share of estimated excess user cost captured at different inspection budgets." />
<figcaption>Figure 6: The Bayesian model underestimates risk in several groups but overestimates it in the highest decile. The second panel ranks segments by crossing probability times traffic.</figcaption>
</figure>

**The average hides errors in both directions.** In the highest risk decile, the Bayesian model predicts 35.7% above the threshold. Only 31.3% exceed it. The calibration slope is 0.76 and the intercept is −0.32.

Cohort size helps predict risk, but the model still overestimates it in small groups. For cohorts of two to five segments, the prediction is 25.8% against an observed 17.7%. Above 100 segments, the prediction falls to 1.6% against an observed 3.5%.

**No clear winner on Brier score.** The Bayesian score minus OLS is −0.00099 (standard error 0.00088). Against LightGBM the difference is −0.00022 (standard error 0.00070). These paired estimates group errors by road number across 638 roads. They treat roads as independent and the fitted models as fixed.

**LightGBM has the lowest MAE.** A separate check adds five years to pavement age and keeps other inputs fixed. LightGBM predicts smoother pavement for 29.3% of segments. Neither OLS nor the Bayesian model does so here. Only the Bayesian specification rules out that result by design.

**Which segments would the van find?** Rank the segments by crossing probability and survey the top 10%. The Bayesian list would find 33.8% of the segments above the cutoff. OLS would find 34.1% and LightGBM 33.0%.

Multiplying probability by daily traffic changes the objective. The Bayesian list then covers 33.9% of the estimated annual excess user cost. OLS covers 33.2% and LightGBM 32.4%. The estimate uses the measured 2026 roughness and the price schedule below. It totals €4.91 million for that survey wave.

### How much can neighbouring readings predict?

The Bayesian 80% intervals cover 82.3% of individual readings. What if the van surveyed only the first half of each cohort? This separate check orders the segments by carriageway and kilometre. The first half supplies the readings to predict the mean log IRI of the second.

Across 1,389 cohorts with at least ten readings, the 80% intervals cover **76.2%** of the second-half means. Misses occur on both sides: 11.1% fall below the interval and 12.7% above it. Coverage drops to **70.7%** in the 399 cohorts with more than 50 readings.

Predict the second half of a cohort from the first half

``` sourceCode
from scipy.special import ndtr
from src.model import _cohort_means


def split_coverage(frame, enc, draws):
    codes, cohorts = cohort_design(frame, enc)
    _, mu = _cohort_means(cohorts, draws)
    ordered = frame.assign(cohort=codes).sort_values(["cohort", "soidutee_nr", "alguskm"])
    rho = draws["rho"]
    covered = []
    for group, rows in ordered.groupby("cohort"):
        n = len(rows)
        if n < 10:
            continue
        half = n // 2
        sigma2 = draws["sigma"][:, cohorts["fam"].iloc[group]] ** 2
        linked = (
            rows["soidutee_nr"].eq(rows["soidutee_nr"].shift())
            & rows["alguskm"].eq(rows["loppkm"].shift())
        ).to_numpy()
        y = np.log(rows["iri"].to_numpy())
        expected = mu[:, group] + rows["frost"].to_numpy()[:, None] * draws["b_frost"]

        # First half: each innovation carries (1 - lag) times the cohort offset.
        residual = y[:half, None] - expected[:half]
        lag = linked[:half, None] * rho
        errors = residual - lag * np.roll(residual, 1, axis=0)
        precision = 1 / (sigma2 * (1 - lag**2))
        var = 1 / (draws["s_eta"]**-2 + ((1 - lag)**2 * precision).sum(axis=0))
        offset = var * ((1 - lag) * errors * precision).sum(axis=0)

        # Work backwards to sum each innovation's effect on the second half.
        weight = variance = 0
        for i in range(n - 1, half - 1, -1):
            r = rho * linked[i]
            variance = variance + sigma2 * (1 - r**2) * (1 + weight)**2
            weight = r * (1 + weight)
        loading = n - half - weight
        center = expected[half:].sum(axis=0) + weight * residual[-1] + loading * offset
        scale = np.sqrt(variance + loading**2 * var)
        # Sum and mean give the same percentile when both use the same divisor.
        percentile = ndtr((y[half:].sum() - center) / scale).mean()
        covered.append((n, .1 <= percentile <= .9))
    return pd.DataFrame(covered, columns=["n", "covered"])


halves = split_coverage(test_2026, enc, draws)
for group in [halves, halves[halves.n > 50]]:
    print(f"{len(group):,}: {group.covered.mean():.1%}")
```

    1,389: 76.2%
    399: 70.7%

## Spending €50 million: separating traffic economics from forecasting

A rough kilometre on a busy road costs more users time and money. Table 5 of the agency guide puts truck-trailer costs at €1.104/km for IRI 1.0 and €1.248/km for IRI 5.0. These are schedule values, not observed expenses.

The scenario applies Table 4 prices of €19–€52 per square metre before VAT. Widths range from 7 to 9 metres. It uses 9 metres even where the highest road class could need 10.75 metres per carriageway. The guide evaluates first-year benefits. The five-year extension here is a modeling choice.

The model treats the 2026 survey wave as a common starting point. The van took those readings between July and October. Scoring uses offsets of 0.5, 1.5, 2.5, 3.5 and 4.5 years from that baseline, not calendar midyears.

At each step, the calculation compares projected IRI with a repaired surface held at its fresh IRI. It interpolates Table 5 by vehicle type and holds costs constant outside the tabulated range. Only positive savings count. The base case uses the full 2025 traffic count on each carriageway and no discounting.

Each rule buys segments in order until the next one would exceed **€50 million**. This is a ranking exercise, not a search for the best combination.

1.  **Worst first:** sort by the latest IRI, highest first.
2.  **Threshold first:** put critical segments first, then sort within each group by IRI.
3.  **Static benefit per euro:** hold IRI constant and rank five years of avoided user cost per repair euro.
4.  **Bayesian benefit per euro:** use expected avoided cost under the no-repair projection instead.

Code

``` sourceCode
fig = plot_budget_frontier(frontier_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-budget-frontier-output-1.png" class="img-fluid figure-img" alt="Four repair rankings compared across budgets from zero to one hundred million euros." />
<figcaption>Figure 7: Under the projection, the two benefit-per-euro rules track one another closely. Both outperform ranking by roughness alone.</figcaption>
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
labels = ["Worst first", "Threshold first", "Static benefit per euro", "Projected benefit per euro"]
for nm, label in zip(order_names, labels):
    b_rows.append({
        "Ranking rule": label,
        "Resurfaced km": f"{f50_post.loc[nm, 'km']:.1f}",
        "Mean AADT": f"{f50_post.loc[nm, 'mean_aadt']:,.0f}",
        "Projected wear": f"€{f50_post.loc[nm, 'benefit_meur']:.2f}M",
        "Unchanged IRI": f"€{f50_stat.loc[nm, 'benefit_meur']:.2f}M",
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
<th>Projected wear</th>
<th>Unchanged IRI</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Worst first</td>
<td>317.9</td>
<td>341</td>
<td>€8.80M</td>
<td>€8.56M</td>
</tr>
<tr class="even">
<td>Threshold first</td>
<td>317.8</td>
<td>342</td>
<td>€8.81M</td>
<td>€8.57M</td>
</tr>
<tr class="odd">
<td>Static benefit per euro</td>
<td>238.9</td>
<td>1,095</td>
<td>€13.21M</td>
<td>€12.68M</td>
</tr>
<tr class="even">
<td>Projected benefit per euro</td>
<td>236.3</td>
<td>1,138</td>
<td>€13.25M</td>
<td>€12.66M</td>
</tr>
</tbody>
</table>
<figcaption>Table 3: Five-year avoided user cost under two scenarios. Mean daily traffic weights each segment by length.</figcaption>
</figure>

Under projected wear, the static rule lifts estimated benefits from **€8.80 million to €13.21 million** compared with worst first. Using the projections for ranking as well as scoring adds about **€32,000**. With unchanged roughness, the static rule leads by about **€22,500**.

The scoring assumption changes the winner. Neither comparison shows that forecasting improves actual returns. The amounts are gross user benefits over five years, not net benefits after spending €50 million.

**Does traffic cover one carriageway or both?** In 822 carriageway pairs, road numbers, kilometre intervals and counts match. If a count covers both directions, applying it twice overstates benefits.

Splitting traffic equally within those pairs lowers projected benefits. The static rule now yields **€12.93 million** and the projection rule **€12.96 million**. This check recalculates both rankings but keeps wear, thresholds and repair prices fixed. The traffic assumption moves the estimates more than the choice between these rankings.

## Which roads warrant another survey?

At the last survey, **1,091.3 km** already exceeded the proxy. The projection flags every one of those kilometres because it assumes positive wear and no repairs.

Another **208.0 km** met the cutoff at survey but have at least a 50% chance of exceeding it by 2031. The figure calls these “silent” kilometres. The 50% rule counts the whole length of each flagged segment. It does not estimate the expected length above the cutoff.

Code

``` sourceCode
fig = plot_silent_and_van(fc_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-silent-and-van-output-1.png" class="img-fluid figure-img" alt="Flagged kilometres by road class beside a map of candidate survey locations." />
<figcaption>Figure 8: Most flagged kilometres lie on local roads. The survey heuristic gives extra weight to traffic and older readings.</figcaption>
</figure>

| Road class | Network (km) | Flagged for 2031 (km) | Flagged with `b_heavy = 0` (km) | Silent (km) |
|----|---:|---:|---:|---:|
| Main | 1,791.7 | 4.9 | 5.0 | 0.6 |
| Secondary | 2,325.5 | 112.0 | 113.3 | 17.1 |
| Local | 8,464.9 | 1,182.4 | 1,171.3 | 190.3 |
| **Total** | **12,582.2** | **1,299.3** | **1,289.6** | **208.0** |

Local roads account for 190.3 of the 208.0 km. Setting the traffic coefficient to zero changes the total flagged distance from 1,299.3 to 1,289.6 km. This sensitivity check updates the cohort offsets without refitting the model. It does not simulate removing trucks.

Computing the silent distance separately with the 100 draws from each chain gives **206.4–209.4 km**. That spread measures Monte Carlo variation, not uncertainty about the future. Totals use unrounded lengths.

**Surface roughness is not structural resilience.** A smooth highway tells little about the load capacity of bridges or foundations.

Where might a new laser reading help? The map uses this screening rule:

\text{van\\priority}\_i = p_i(1 - p_i) \cdot \text{AADT}\_i \cdot L_i \cdot \big(1 + 0.5\\\text{staleness}\_i\big).

Here p_i is the scenario probability for 2031, L_i is length in kilometres, and \text{staleness}\_i = 2026 - t_i. The factor p_i(1-p_i) peaks at 50%. The rule favours uncertain cases on busy roads with old readings. It does not estimate whether a new measurement would change a repair decision.

## Considerations

- **Selection:** A single snapshot cannot separate aging, construction choices and selective resurfacing. The bias could go in either direction. The projected distances are scenario estimates, not lower bounds.
- **Timing:** Construction and survey years coincide for 239 segments. Their median IRI is 1.97, against 0.79 at ages one and two. The year alone cannot establish whether the van arrived before or after resurfacing. The half-year age assumption matters most on this steep part of the curve.
- **Uncertainty:** The projection holds each starting measurement fixed. It includes global and cohort uncertainty but no future weather shocks or new measurement error. The split-half check suggests that the model’s intervals can be too narrow.
- **Validation:** The 2026 audit tests a cross-section. Checking actual deterioration needs repeated surveys of the same segments and records of intervening repairs.
- **Economics:** Neither scoring scenario represents an observed return. The calculation omits project bundling, detours and structural repairs. Traffic weighting can also give low-volume roads little priority even when residents have no alternative route.

## Conclusions

For a repair list, the simplest useful change was to consider traffic and cost before ranking roads. For a survey list, the distinction between the two roads in the opening is worth testing.

A second reading on Taebla-Kullamaa would help check the projection. So would a reading on Märjamaa-Konuvere, where the model expects little risk. Sampling only the roads the model flags would leave its misses hard to see.

How much of the van’s next trip should cover roads the model thinks are safe?

## Appendix: diagnostics and reproducibility

### Full-fit sampling diagnostics

The pipeline stops before writing results if any diagnostic fails. It checks every parameter, including all 2,876 cohort effects, before subsampling draws for prediction.

Code

``` sourceCode
md_table(pd.DataFrame([
    ["Divergences", summary_meta["divergences"], "0"],
    ["Maximum R-hat", f"{summary_meta['max_rhat']:.4f}", "< 1.01"],
    ["Minimum bulk ESS", f"{summary_meta['min_ess_bulk']:.0f}", "≥ 400"],
    ["Minimum tail ESS", f"{summary_meta['min_ess_tail']:.0f}", "≥ 400"],
    ["Minimum E-BFMI", f"{summary_meta['min_bfmi']:.3f}", "≥ 0.30"],
], columns=["Diagnostic", "Result", "Criterion"]))
```

<figure class="quarto-float quarto-float-tbl figure">
<table class="do-not-create-environment cell caption-top table table-sm table-striped small">
<thead>
<tr class="header">
<th>Diagnostic</th>
<th>Result</th>
<th>Criterion</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Divergences</td>
<td>0</td>
<td>0</td>
</tr>
<tr class="even">
<td>Maximum R-hat</td>
<td>1.0042</td>
<td>&lt; 1.01</td>
</tr>
<tr class="odd">
<td>Minimum bulk ESS</td>
<td>671</td>
<td>≥ 400</td>
</tr>
<tr class="even">
<td>Minimum tail ESS</td>
<td>1049</td>
<td>≥ 400</td>
</tr>
<tr class="odd">
<td>Minimum E-BFMI</td>
<td>0.886</td>
<td>≥ 0.30</td>
</tr>
</tbody>
</table>
<figcaption>Table 4: Sampling diagnostics for the full fit, separate from the live example.</figcaption>
</figure>

### Reproducibility pipeline

Use the [article source, environment and December snapshot](https://github.com/cetagostini/cetagostini.github.io/tree/main/articles/when_old_roads_look_fine). The pinned environment targets macOS on Apple silicon. Other platforms may need different package builds. Start at the repository root with the article kernel and site environment installed. Load the site environment variables before rendering.

**To reproduce the published figures**, run the notebook with the saved full fit. It checks the input files and results against their recorded hashes and runs the smaller demonstration from scratch. Skip `data.py`: that script replaces the snapshot with a fresh download.

``` sourceCode
I18N_RENDER_ALL=1 conda run -n cetagostini_site quarto render articles/when_old_roads_look_fine/when_old_roads_look_fine.qmd --execute --no-clean
```

**For a fresh full fit**, run the next command in a separate copy of the repository. It replaces the saved results without updating the figures quoted in the text.

``` sourceCode
conda run -n when_old_roads_look_fine python articles/when_old_roads_look_fine/src/run_pipeline.py
```

A second fit with the same seed flagged 208.3 rather than 208.0 silent kilometres. The projected ranking gained about €36,000 over the static rule instead of €32,000. A small change in scores can move a repair across the budget cutoff.

### Glossary

- **IRI (International Roughness Index):** Simulated suspension movement per unit distance along a measured road profile, in mm/m.
- **Critical limit:** The rural proxy cutoff for the segment’s traffic and road class.
- **Cohort:** Segments on one road that share construction year, material family, survey wave, region and class.
- **Calibration:** Logistic recalibration relates observed outcomes to predicted log-odds. Ideal values are zero for the intercept and one for the slope.
- **Brier score:** Mean squared error of event probabilities. Lower scores are better.
- **Space-for-time inference:** Estimating aging curves from differences between younger and older assets in a snapshot.

## References

1.  Transpordiamet, [*Eesti teeregister* (Estonian Road Register)](https://andmed.eesti.ee/datasets/eesti-teeregister) and [public WFS service](https://teeregister.mnt.ee/290424/wfs?service=WFS&version=1.1.0&request=GetCapabilities).
2.  Transpordiamet, *Kattega teede rekonstrueerimise objektide valimine* (Paved road reconstruction selection methodology, `KT_025_J7_r1`, 20.12.2021): <https://transpordiamet.ee/media/163/download>
3.  Transpordiamet, *Teeregister* portal and road condition reports: <https://www.transpordiamet.ee/en/node/143>
4.  Mangel and Samaniego (1984). *Abraham Wald’s work on aircraft survivability*. Journal of the American Statistical Association, 79(386), 259–267.
5.  Sayers, Gillespie and Paterson (1986). *Guidelines for Conducting and Calibrating Road Roughness Measurements*. World Bank Technical Paper No. 46.
6.  PyMC Developers, *`pymc.dims` — Dimension-aware probabilistic modeling in PyMC*: <https://www.pymc.io/projects/docs/en/stable/api/dims.html>

Environment watermark

``` sourceCode
%load_ext watermark
%watermark -n -u -v -iv -w -p pymc,pytensor,nutpie,arviz,lightgbm,scikit-learn
```

    Last updated: Sat, 19 Dec 2026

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
    matplotlib: 3.11.2
    numpy     : 2.5.5
    pandas    : 3.1.2
    pymc      : 6.5.0

    Watermark: 2.6.0
