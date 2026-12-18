"""Publication-grade figures for 'When Old Roads Look Fine' in the site palette.

Palette strictly tracks styles.css :root design tokens, with one muted rust accent
for rural critical-threshold proxies.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, lognorm, norm, truncnorm

from .model import anchored_components, log_increment, mixture_quantiles, unseen_components
from .run_pipeline import reliability_bins

PALETTE = {
    "bg": "#FDF6ED",
    "surface": "#FFFFFF",
    "surface_2": "#F2EDE3",
    "line": "#E6DFD2",
    "ink": "#2B2A26",
    "ink_muted": "#6B665C",
    "green": "#778873",
    "green_soft": "#A1BC98",
    "green_strong": "#4F6B4A",
    "brown": "#DCCFC0",
    "brown_strong": "#6B5A48",
    "rust": "#B85D3B",
    "rust_soft": "#D99578",
}

FAMILY_LABELS = {
    "stone_mastic": "Stone mastic (SMA)",
    "asphalt_concrete": "Asphalt concrete",
    "stabilised_mix": "Stabilised mix",
    "oil_shale_concrete": "Oil-shale concrete",
    "dressed_gravel": "Dressed gravel",
}

CLASS_LABELS = {
    "main": "Main corridors",
    "secondary": "Secondary roads",
    "local": "Local national roads",
}


def apply_style() -> None:
    """Configure matplotlib to match the warm cream editorial site palette."""
    mpl.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["bg"],
        "savefig.facecolor": PALETTE["bg"],
        "axes.edgecolor": PALETTE["brown"],
        "axes.linewidth": 0.9,
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlecolor": PALETTE["ink"],
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.color": PALETTE["ink_muted"],
        "ytick.color": PALETTE["ink_muted"],
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "grid.color": PALETTE["line"],
        "grid.linewidth": 0.8,
        "text.color": PALETTE["ink"],
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
    })


def plot_network_map(df: pd.DataFrame) -> plt.Figure:
    """Figure 1: Estonia's paved network colored by IRI relative to the rural threshold proxy."""
    apply_style()
    fig, ax = plt.subplots(figsize=(9.2, 6.2), dpi=160)

    ratio = (df["iri"] / df["iri_crit"]).to_numpy()
    # Order so rough/critical segments draw on top
    order = np.argsort(ratio)
    x = df["x_3301"].to_numpy()[order] / 1000.0
    y = df["y_3301"].to_numpy()[order] / 1000.0
    r = ratio[order]

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "estonia_road",
        [PALETTE["green_soft"], PALETTE["green"], PALETTE["brown"], PALETTE["rust_soft"], PALETTE["rust"]],
    )
    sc = ax.scatter(x, y, c=r, cmap=cmap, s=0.35, alpha=0.88, linewidths=0, vmin=0.25, vmax=1.20, rasterized=True)

    # Subtle city landmarks (EPSG:3301 km)
    cities = [
        ("Tallinn", 542.5, 6589.0, (-34, 8)),
        ("Narva", 737.0, 6589.5, (-26, 10)),
        ("Tartu", 659.0, 6474.0, (8, -6)),
        ("Pärnu", 529.0, 6472.0, (-34, -10)),
    ]
    for name, cx, cy, (dx, dy) in cities:
        ax.scatter([cx], [cy], s=26, color=PALETTE["ink"], zorder=5)
        ax.annotate(
            name, (cx, cy), xytext=(dx, dy), textcoords="offset points",
            fontsize=9.2, fontweight="bold", color=PALETTE["ink"], zorder=6,
        )

    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Estonia's national paved network (126,933 segments, 12,582 km)", loc="left", pad=12)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02, shrink=0.72)
    cbar.set_label("Measured IRI / rural critical threshold (proxy)", color=PALETTE["ink_muted"], fontsize=9.5)
    cbar.set_ticks([0.3, 0.6, 1.0, 1.2])
    cbar.set_ticklabels(["0.3×\n(smooth)", "0.6×", "1.0×\n(threshold)", "1.2×+"])
    cbar.outline.set_edgecolor(PALETTE["line"])
    fig.tight_layout()
    return fig


def plot_naive_paradox(train: pd.DataFrame) -> plt.Figure:
    """Figure 2: Cross-sectional roughness patterns by pavement age, material, and heavy traffic."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=160)

    # Left: median IRI by age bin for key families
    ax = axes[0]
    age_bins = [0, 3, 6, 10, 15, 22, 32, 45, 70]
    age_mids = pd.IntervalIndex.from_breaks(age_bins).mid
    tmp = train.copy()
    tmp["abin"] = pd.cut(tmp["age_at_survey"], age_bins, labels=age_mids)

    styles = [
        ("stone_mastic", PALETTE["green_strong"], "-"),
        ("asphalt_concrete", PALETTE["green"], "-"),
        ("stabilised_mix", PALETTE["brown_strong"], "--"),
        ("dressed_gravel", PALETTE["rust"], ":"),
    ]
    for fam, col, ls in styles:
        sub = tmp[tmp["family"] == fam]
        g = sub.groupby("abin", observed=False)["iri"].agg(["median", "size"])
        g = g[g["size"] >= 40]
        ax.plot(g.index.astype(float), g["median"], marker="o", ms=4.5, lw=2.1, color=col, ls=ls, label=FAMILY_LABELS[fam])

    ax.set_xlabel("Pavement age at survey (years)")
    ax.set_ylabel("Median measured IRI (mm/m)")
    ax.set_title("The age pattern varies by material", loc="left")
    ax.grid(axis="y", alpha=0.7)
    ax.legend(loc="upper left", fontsize=8.8)

    # Right: median IRI across deciles of heavy vehicles/day
    ax = axes[1]
    tmp["h_dec"] = pd.qcut(tmp["heavy_aadt"].rank(method="first"), 10, labels=False)
    g2 = tmp.groupby("h_dec").agg(
        med_heavy=("heavy_aadt", "median"),
        med_iri=("iri", "median"),
        q25=("iri", lambda s: np.quantile(s, 0.25)),
        q75=("iri", lambda s: np.quantile(s, 0.75)),
    )
    ax.fill_between(g2["med_heavy"], g2["q25"], g2["q75"], color=PALETTE["green_soft"], alpha=0.35, label="IQR (25th–75th pct)")
    ax.plot(g2["med_heavy"], g2["med_iri"], marker="o", ms=5, lw=2.3, color=PALETTE["green_strong"], label="Median IRI")
    ax.set_xscale("log")
    ax.set_xlabel("Heavy vehicles per day (trucks & buses, log scale)")
    ax.set_ylabel("Measured IRI (mm/m)")
    ax.set_title("Busiest corridors look smoothest", loc="left")
    ax.grid(axis="y", alpha=0.7)
    ax.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout(w_pad=2.4)
    return fig


def plot_prior_vs_posterior(draws: dict[str, np.ndarray]) -> plt.Figure:
    """Figure 3: Prior vs posterior on the three physics/policy parameters + road class effects."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), dpi=160)

    # Panel A: b_heavy (overruled physics prior)
    ax = axes[0]
    xs = np.linspace(-0.55, 0.95, 300)
    ax.plot(xs, norm.pdf(xs, 0.2, 0.3), ls="--", lw=1.7, color=PALETTE["brown_strong"], label="Prior: N(+0.2, 0.3)")
    kde = gaussian_kde(draws["b_heavy"])
    xp = np.linspace(draws["b_heavy"].min() - 0.05, draws["b_heavy"].max() + 0.05, 200)
    ax.fill_between(xp, 0, kde(xp), color=PALETTE["rust"], alpha=0.32)
    ax.plot(xp, kde(xp), lw=2.0, color=PALETTE["rust"], label=f"Posterior: {draws['b_heavy'].mean():.2f}")
    ax.axvline(0.0, color=PALETTE["line"], lw=1.1, ls=":")
    ax.set_title("Heavy-vehicle coefficient", loc="left")
    ax.set_xlabel("Log wear per SD log heavy AADT")
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel B: gamma (age curvature overruled by survivorship)
    ax = axes[1]
    xs = np.linspace(0.15, 2.0, 300)
    a, b = (0.15 - 1.0) / 0.4, (2.5 - 1.0) / 0.4
    ax.plot(xs, truncnorm.pdf(xs, a, b, loc=1.0, scale=0.4), ls="--", lw=1.7, color=PALETTE["brown_strong"], label="Prior: linear (~1.0)")
    kde_g = gaussian_kde(draws["gamma"])
    xg = np.linspace(draws["gamma"].min() - 0.05, draws["gamma"].max() + 0.05, 200)
    ax.fill_between(xg, 0, kde_g(xg), color=PALETTE["green_strong"], alpha=0.35)
    ax.plot(xg, kde_g(xg), lw=2.0, color=PALETTE["green_strong"], label=f"Posterior: {draws['gamma'].mean():.2f}")
    ax.set_title("Age exponent (gamma)", loc="left")
    ax.set_xlabel("Wear curve exponent")
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: road class + frost effects (confirmed structure)
    ax = axes[2]
    labels = ["Main corridors", "Secondary roads", "Local roads", "Frost heave (+1)"]
    samples = [
        draws["u_cls"][:, 0],
        draws["u_cls"][:, 1],
        draws["u_cls"][:, 2],
        draws["b_frost"],
    ]
    colors = [PALETTE["green_strong"], PALETTE["green"], PALETTE["rust"], PALETTE["brown_strong"]]
    y_pos = np.arange(len(labels))
    for i, (arr, col) in enumerate(zip(samples, colors)):
        lo, hi = np.quantile(arr, [0.05, 0.95])
        ax.hlines(i, lo, hi, color=col, lw=3.0)
        ax.scatter([arr.mean()], [i], color=col, s=42, zorder=4)
    ax.axvline(0.0, color=PALETTE["brown"], lw=1.0, ls="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Effect on log wear / log IRI (90% CI)")
    ax.set_title("Road class & frost heave", loc="left")
    ax.grid(axis="x", alpha=0.6)

    fig.tight_layout(w_pad=1.8)
    return fig


def _lognormal_mixture_curve(
    mu: np.ndarray, sd: np.ndarray, limit: float, loc: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the original-scale density through the visible tail of each component."""
    upper = loc + np.exp(np.max(mu + 3.0 * sd))
    grid = np.linspace(loc, upper, 400)
    if loc < limit < upper:
        grid = np.insert(grid, np.searchsorted(grid, limit), limit)
    density = lognorm.pdf(grid[None, :], s=sd, scale=np.exp(mu), loc=loc).mean(axis=0)
    return grid, density


def plot_twin_roads(
    fc_df: pd.DataFrame,
    draws: dict[str, np.ndarray],
    enc,
    oid_a: int = 15029570,
    oid_b: int = 13657627,
) -> plt.Figure:
    """Figure 4: Two measured anchors with different projected exceedance probabilities."""
    apply_style()
    fig, (ax_fans, ax_density) = plt.subplots(
        1, 2, figsize=(10.2, 4.3), dpi=160, sharey=True,
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )

    oids = fc_df["oid"].to_numpy()
    idx_a = np.flatnonzero(oids == oid_a)[0]
    idx_b = np.flatnonzero(oids == oid_b)[0]
    wear_mu, wear_sd, group = anchored_components(fc_df, enc, draws)

    limit_a, limit_b = fc_df["iri_crit"].iloc[[idx_a, idx_b]]
    shared_limit = limit_a == limit_b
    if shared_limit:
        ax_fans.axhline(limit_a, color=PALETTE["rust"], ls="--", lw=1.6,
                        label=f"Rural threshold proxy ({limit_a:.1f})")
        ax_density.axhline(limit_a, color=PALETTE["rust"], ls="--", lw=1.6)

    for tag, idx, color, fill in [
        ("A", idx_a, PALETTE["green_strong"], PALETTE["green_soft"]),
        ("B", idx_b, PALETTE["rust"], PALETTE["rust_soft"]),
    ]:
        row = fc_df.iloc[idx]
        survey_year = int(row["iriaasta"])
        iri = float(row["iri"])
        limit = float(row["iri_crit"])
        years = np.linspace(survey_year, 2031.0, 61)
        dt = years[1:] - survey_year
        age = np.full_like(dt, row["age_at_survey"])
        sd = wear_sd[:, group[idx], None]
        log_inc = log_increment(wear_mu[:, group[idx], None], draws["gamma"], age, dt)

        quantiles = np.empty((3, years.size))
        quantiles[:, 0] = iri
        quantiles[:, 1:] = iri + mixture_quantiles(log_inc, sd)
        q10, median, q90 = quantiles

        ax_fans.fill_between(years, q10, q90, color=fill, alpha=0.42)
        ax_fans.plot(
            years, median, color=color, lw=2.3,
            label=f"{tag}: {int(row['tee_number'])} {row['tee_nimi']} ({survey_year}, age {int(row['age_at_survey'])})",
        )
        ax_fans.scatter(survey_year, iri, color=color, s=45, zorder=5)

        grid, density = _lognormal_mixture_curve(log_inc[:, -1:], sd, limit, loc=iri)
        ax_density.plot(
            density, grid, color=color, lw=2.0,
            label=f"{tag}: {row['p_crit_target']:.1%} above {limit:.1f}",
        )
        ax_density.fill_betweenx(grid, 0, density, color=fill, alpha=0.42)
        ax_density.fill_betweenx(grid, 0, density, where=grid >= limit, color=color, alpha=0.28)
        if not shared_limit:
            ax_fans.axhline(limit, color=color, ls="--", lw=1.6, label=f"{tag}: threshold proxy ({limit:.1f})")
            ax_density.axhline(limit, color=color, ls="--", lw=1.6)

    ax_fans.set_xlabel("Year")
    ax_fans.set_ylabel("Anchored roughness IRI (mm/m)")
    ax_fans.set_title("Anchored forward fans (80% interval)", loc="left")
    ax_fans.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax_fans.grid(axis="y", alpha=0.6)
    ax_fans.legend(loc="upper left", fontsize=8.3)

    ax_density.set_xlim(left=0)
    ax_density.set_xticks([])
    ax_density.set_xlabel("2031 predictive density")
    ax_density.set_title("2031 exceedance probability", loc="left")
    ax_density.spines["left"].set_visible(False)
    ax_density.tick_params(axis="y", left=False, labelleft=False)
    ax_density.legend(loc="upper right", fontsize=9.2, labelcolor="linecolor")

    fig.tight_layout(w_pad=1.2)
    return fig


def plot_dot_vs_shape(audit_df: pd.DataFrame, draws: dict[str, np.ndarray], enc, oid: int = 15066018) -> plt.Figure:
    """Figure 5: One held-out road's predictive distribution and baseline summaries."""
    apply_style()
    idx = np.flatnonzero(audit_df["oid"].to_numpy() == oid)[0]
    row = audit_df.iloc[idx]
    limit = float(row["iri_crit"])
    actual = float(row["iri"])
    mu, sd, group = unseen_components(audit_df, enc, draws)
    xs, density = _lognormal_mixture_curve(mu[:, group[idx], None], sd[:, group[idx], None], limit)

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 4.6), dpi=160, sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35]})

    # Baseline medians and 80% intervals, with probabilities from the reported models.
    ax = axes[0]
    y_ols, y_lgb = 1.0, 0.0
    ax.hlines(y_ols, row["ols_q10"], row["ols_q90"], color=PALETTE["brown_strong"], lw=3.2)
    ax.scatter(row["ols_med"], y_ols, color=PALETTE["brown_strong"], s=60, zorder=5)
    ax.text(
        1.02, y_ols, f"Above limit: {row['ols_p_crit']:.1%}", transform=ax.get_yaxis_transform(),
        va="center", fontsize=9.2, color=PALETTE["brown_strong"],
    )

    ax.hlines(y_lgb, row["lgb_q10"], row["lgb_q90"], color=PALETTE["green"], lw=3.2)
    ax.scatter(row["lgb_med"], y_lgb, color=PALETTE["green"], s=60, zorder=5)
    ax.text(
        1.02, y_lgb, f"Classifier: {row['lgb_p_crit']:.1%} above limit\n90th percentile: {row['lgb_q90']:.2f} mm/m",
        transform=ax.get_yaxis_transform(), va="center", fontsize=9.0, color=PALETTE["rust"], fontweight="bold",
    )

    ax.axvline(limit, color=PALETTE["rust"], ls="--", lw=1.5)
    ax.axvline(actual, color=PALETTE["ink"], ls=":", lw=1.3)
    ax.set_yticks([y_lgb, y_ols], ["LightGBM\n(stitched models)", "OLS\n(log-linear)"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_title(
        f"Held-out 2026 road: {int(row['tee_number'])} {row['tee_nimi']}\n"
        f"Measured IRI: {actual:.2f} mm/m; rural threshold proxy: {limit:.1f} mm/m",
        loc="left",
    )

    ax = axes[1]
    ax.plot(xs, density, color=PALETTE["green_strong"], lw=2.2)
    ax.fill_between(xs, 0, density, color=PALETTE["green_soft"], alpha=0.40)
    ax.fill_between(xs, 0, density, where=xs >= limit, color=PALETTE["rust"], alpha=0.45,
                    label=f"Tail probability: {row['bayes_p_crit']:.1%}")
    ax.axvline(limit, color=PALETTE["rust"], ls="--", lw=1.5, label=f"Threshold proxy ({limit:.1f})")
    ax.axvline(actual, color=PALETTE["ink"], ls=":", lw=1.3, label=f"Measured 2026 IRI ({actual:.2f})")
    ax.set_xlabel("Predicted 2026 roughness IRI (mm/m)")
    ax.set_ylabel("Predictive density")
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout(h_pad=0.8)
    return fig


def plot_2026_audit(audit_df: pd.DataFrame) -> plt.Figure:
    """Figure 6: Held-out reliability and capture of estimated excess road-user cost."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), dpi=160)

    y_crit = audit_df["is_critical"].to_numpy(dtype=int)
    estimated_cost = audit_df["real_ruc_1yr"].to_numpy(dtype=float)
    aadt = audit_df["kal"].to_numpy(dtype=float)

    specs = [
        ("OLS", "ols_p_crit", PALETTE["brown_strong"], "--"),
        ("LightGBM", "lgb_p_crit", PALETTE["rust_soft"], ":"),
        ("Bayesian (pymc.dims)", "bayes_p_crit", PALETTE["green_strong"], "-"),
    ]

    ax = axes[0]
    ax.axline((0, 0), slope=1, color=PALETTE["line"], lw=1.5, ls="--", label="Perfect calibration")
    for name, col_p, color, ls in specs:
        predicted, observed = reliability_bins(y_crit, audit_df[col_p].to_numpy(dtype=float))
        ax.plot(predicted, observed, marker="o", ms=4.5, lw=2.1, color=color, ls=ls, label=name)
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    bounds = (min(xlo, ylo), max(xhi, yhi))
    ax.set(xlim=bounds, ylim=bounds)
    ax.set_xlabel("Predicted probability of exceeding the proxy limit")
    ax.set_ylabel("Observed share above the proxy limit")
    ax.set_title(f"Reliability on {len(audit_df):,} held-out segments", loc="left")
    ax.grid(alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.8)

    # Score the inspection ranking against costs estimated from held-out IRI.
    ax = axes[1]
    inspected_pct = np.arange(101)
    inspected_n = inspected_pct * len(audit_df) // 100
    total_cost = estimated_cost.sum()
    ax.plot(inspected_pct, inspected_pct, color=PALETTE["line"], lw=1.4, ls="--", label="Random rota")
    for name, col_p, color, ls in specs:
        score = audit_df[col_p].to_numpy(dtype=float) * aadt
        order = np.argsort(-score)
        cum_cost = np.r_[0.0, np.cumsum(estimated_cost[order])]
        ax.plot(inspected_pct, cum_cost[inspected_n] / total_cost * 100, lw=2.2, color=color, ls=ls, label=name)
    ax.axvline(10.0, color=PALETTE["brown"], lw=1.0, ls=":")
    ax.text(11.5, 6, "10% of segments", fontsize=8.5, color=PALETTE["ink_muted"])
    ax.set_xlabel("Share of 2026 segments inspected (%)")
    ax.set_ylabel("Share of estimated excess road-user cost (%)")
    ax.set_title("Estimated cost capture (P × traffic rank)", loc="left")
    ax.grid(alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.8)

    fig.tight_layout(w_pad=2.2)
    return fig


def plot_budget_frontier(frontier_df: pd.DataFrame) -> plt.Figure:
    """Figure 7: €50M portfolio frontier comparing all 4 rankings (isolating traffic vs deterioration)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=160)

    style_map = {
        "Worst first (file IRI)": (PALETTE["brown_strong"], "--", 1.8),
        "Threshold first (past critical, roughest)": (PALETTE["brown"], ":", 2.1),
        "Static benefit / EUR (file IRI x traffic)": (PALETTE["rust_soft"], "-.", 2.2),
        "Bayesian benefit / EUR (2026-2031 posterior)": (PALETTE["green_strong"], "-", 2.6),
    }
    f50 = frontier_df.loc[frontier_df["budget_meur"] == 50.0].set_index("ranking")["benefit_meur"]
    ax.axvline(50.0, color=PALETTE["line"], lw=1.4, ls="--")
    for name, (col, ls, lw) in style_map.items():
        sub = frontier_df[frontier_df["ranking"] == name]
        ax.plot(sub["budget_meur"], sub["benefit_meur"], color=col, ls=ls, lw=lw, label=name.split(" (")[0])
        ax.scatter(50, f50.at[name], color=col, s=40, zorder=5)

    y_bay = f50.at["Bayesian benefit / EUR (2026-2031 posterior)"]
    y_sta = f50.at["Static benefit / EUR (file IRI x traffic)"]
    y_wor = f50.at["Worst first (file IRI)"]
    y_thr = f50.at["Threshold first (past critical, roughest)"]
    ax.annotate(f"Bayesian: €{y_bay:.2f}M\nStatic: €{y_sta:.2f}M", (50, y_bay),
                xytext=(0.58, 0.90), textcoords="axes fraction", va="top",
                fontsize=8.8, color=PALETTE["green_strong"], fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=PALETTE["green_strong"], lw=0.9))
    ax.annotate(f"Worst first: €{y_wor:.2f}M\nThreshold proxy first: €{y_thr:.2f}M", (50, y_wor),
                xytext=(0.61, 0.08), textcoords="axes fraction",
                fontsize=8.8, color=PALETTE["brown_strong"],
                arrowprops=dict(arrowstyle="-", color=PALETTE["brown_strong"], lw=0.9))

    ax.set_xlabel("Repair budget (EUR million, KT_025_J7_r1 prices)")
    ax.set_ylabel("Estimated 5-year avoided road-user cost\n(EUR million)")
    ax.set_title("Separating traffic economics from deterioration forecasting", loc="left")
    ax.grid(alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.8)
    fig.tight_layout()
    return fig


def plot_silent_and_van(fc_df: pd.DataFrame) -> plt.Figure:
    """Figure 8: Silent-risk kilometres by road class and a survey-priority heuristic."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.35]})

    ax = axes[0]
    silent = (fc_df["is_critical"] == 0) & (fc_df["p_crit_target"] >= 0.50)
    cls_order = ["local", "secondary", "main"]
    lengths = fc_df.loc[silent, ["road_class", "pikkus"]].groupby("road_class", observed=True)["pikkus"].sum()
    vals = lengths.reindex(cls_order, fill_value=0).to_numpy() / 1000.0
    total_km = vals.sum()
    shares = vals / total_km if total_km > 0 else vals
    colors = [PALETTE["rust"], PALETTE["brown_strong"], PALETTE["green_strong"]]
    bars = ax.barh([CLASS_LABELS[c] for c in cls_order], vals, color=colors, height=0.52)
    ax.bar_label(
        bars, labels=[f"{v:.1f} km ({s:.1%})" for v, s in zip(vals, shares)], padding=4,
        fontsize=9.2, fontweight="bold", color=PALETTE["ink"],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, vals.max() * 1.5 if total_km > 0 else 1.0)
    ax.set_xlabel("File IRI ≤ proxy limit, 2031 probability ≥50%")
    ax.set_title(f"Where the {total_km:.1f} silent km lie", loc="left")
    ax.grid(axis="x", alpha=0.6)

    ax = axes[1]
    x = fc_df["x_3301"].to_numpy() / 1000.0
    y = fc_df["y_3301"].to_numpy() / 1000.0
    score = fc_df["voi_score"].to_numpy(dtype=float)
    order = np.flatnonzero(score > 0)
    order = order[np.argsort(score[order])]

    ax.scatter(x, y, s=0.18, color=PALETTE["brown"], alpha=0.42, linewidths=0, rasterized=True)
    if order.size:
        cmap = mpl.colors.LinearSegmentedColormap.from_list("van", [PALETTE["green_soft"], PALETTE["green_strong"], PALETTE["rust"]])
        points = ax.scatter(
            x[order], y[order], c=np.log1p(score[order]), cmap=cmap,
            s=2.8, alpha=0.92, linewidths=0, rasterized=True,
        )
        bar = fig.colorbar(points, ax=ax, orientation="horizontal", pad=0.04, shrink=0.75, aspect=32)
        bar.set_ticks(points.get_clim(), labels=["Lower priority", "Higher priority"])
        bar.outline.set_edgecolor(PALETTE["line"])
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Survey-van priority (heuristic)", loc="left")

    fig.tight_layout(w_pad=1.6)
    return fig
