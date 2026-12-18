"""Publication-grade figures for 'When Old Roads Look Fine' in the site palette.

Palette strictly tracks styles.css :root design tokens, with one muted rust accent
for official critical-threshold highlights.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm, truncnorm

from .model import AGE_REF, FAMILIES, REGIONS, ROAD_CLASSES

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
        "axes.titleweight": "semibold",
        "axes.labelsize": 10.5,
        "xtick.color": PALETTE["ink_muted"],
        "ytick.color": PALETTE["ink_muted"],
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "grid.color": PALETTE["line"],
        "grid.linewidth": 0.8,
        "text.color": PALETTE["ink"],
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Manrope", "DejaVu Sans", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
    })


def plot_network_map(df: pd.DataFrame) -> plt.Figure:
    """Figure 1: Estonia's national paved network colored by IRI / critical limit."""
    apply_style()
    fig, ax = plt.subplots(figsize=(9.2, 6.2), dpi=160)

    ratio = (df["iri"] / df["iri_crit"]).clip(0.15, 1.35).to_numpy()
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
            fontsize=9.2, fontweight="semibold", color=PALETTE["ink"], zorder=6,
        )

    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Estonia's national paved network (126,933 segments, 12,582 km)", loc="left", pad=12)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02, shrink=0.72)
    cbar.set_label("Measured IRI / official critical limit", color=PALETTE["ink_muted"], fontsize=9.5)
    cbar.set_ticks([0.3, 0.6, 1.0, 1.2])
    cbar.set_ticklabels(["0.3×\n(smooth)", "0.6×", "1.0×\n(critical)", "1.2×+"])
    cbar.outline.set_edgecolor(PALETTE["line"])
    fig.tight_layout()
    return fig


def plot_naive_paradox(train: pd.DataFrame) -> plt.Figure:
    """Figure 2: The two false lessons in the static snapshot (age flatness & heavy-traffic smoothness)."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=160)

    # Left: median IRI by age bin for key families
    ax = axes[0]
    age_bins = [0, 3, 6, 10, 15, 22, 32, 45, 70]
    age_mids = [1.5, 4.5, 8.0, 12.5, 18.5, 27.0, 38.5, 55.0]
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
    ax.set_title("Survivors flatten the age curve", loc="left")
    ax.grid(axis="y", alpha=0.7)
    ax.set_ylim(0.5, 3.8)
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
    ax.set_ylim(0.4, 4.1)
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


def plot_twin_roads(
    fc_df: pd.DataFrame,
    draws: dict[str, np.ndarray],
    enc,
    oid_a: int = 15029570,
    oid_b: int = 13657627,
) -> plt.Figure:
    """Figure 4: Two roads, one number, different odds (anchored 2025/2026 -> 2031 trajectories)."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=160, gridspec_kw={"width_ratios": [1.55, 1.0]})

    row_a = fc_df[fc_df["oid"] == oid_a].iloc[0]
    row_b = fc_df[fc_df["oid"] == oid_b].iloc[0]
    crit = float(row_a["iri_crit"])
    years = np.linspace(2025.0, 2031.0, 61)
    rng = np.random.default_rng(7)

    def _sim_trajs(row: pd.Series):
        sub_st = fc_df[fc_df["stretch_id"] == row["stretch_id"]]
        f = enc.encode_family(sub_st)
        r = enc.encode_region(sub_st)
        rc = enc.encode_road_class(sub_st)
        a_st = sub_st["age_at_survey"].to_numpy(dtype=float)
        hz_st = enc.encode_heavy(sub_st)
        fr_st = sub_st["frost"].to_numpy(dtype=float)
        y_st = np.log(sub_st["iri"].to_numpy(dtype=float))

        w10_st = np.exp(
            draws["r0"][:, None] + draws["r_fam"][:, f] + draws["u_reg"][:, r]
            + draws["u_cls"][:, rc] + draws["b_heavy"][:, None] * hz_st[None, :]
        )
        mu_st = np.log(draws["iri0"][:, f] + w10_st * ((a_st[None, :] / AGE_REF) ** draws["gamma"][:, None])) + draws["b_frost"][:, None] * fr_st[None, :]
        prec = 1.0 / (draws["sigma"][:, f] ** 2)
        post_var = 1.0 / (1.0 / (draws["s_eta"] ** 2) + np.sum(prec, axis=1))
        post_mean = post_var * np.sum(prec * (y_st[None, :] - mu_st), axis=1)
        # Sample 15 draws per posterior draw for smooth, low-jitter crossing odds
        eta_draw = (post_mean[:, None] + rng.normal(size=(len(post_mean), 15)) * np.sqrt(post_var)[:, None]).ravel()

        # Target segment wear_eff (broadcast across 15 replicates per posterior draw)
        fi = enc.families.index(row["family"])
        ri = enc.regions.index(row["regioon_nimi"])
        ci = enc.road_classes.index(row["road_class"])
        hi = enc.encode_heavy(pd.DataFrame([row]))[0]
        base_lw = (
            draws["r0"] + draws["r_fam"][:, fi] + draws["u_reg"][:, ri]
            + draws["u_cls"][:, ci] + draws["b_heavy"] * hi
            + draws["b_frost"] * float(row["frost"])
        )
        wear_eff = np.exp(np.repeat(base_lw, 15) + eta_draw)
        sy = float(row["iriaasta"])
        age0 = float(row["age_at_survey"])
        iri0_obs = float(row["iri"])
        gamma = np.repeat(draws["gamma"], 15)

        yrs_valid = years[years >= sy]
        dt = yrs_valid[None, :] - sy
        ag0 = (age0 / AGE_REF) ** gamma[:, None]
        ag_t = ((age0 + dt) / AGE_REF) ** gamma[:, None]
        trajs = iri0_obs + wear_eff[:, None] * (ag_t - ag0)
        return yrs_valid, trajs

    ya, ta = _sim_trajs(row_a)
    yb, tb = _sim_trajs(row_b)

    ax = axes[0]
    ax.axhline(crit, color=PALETTE["rust"], ls="--", lw=1.6, label=f"Group {row_a['maint_group']} critical limit ({crit:.1f})")

    # Segment A (calm)
    ax.fill_between(ya, np.quantile(ta, 0.10, axis=0), np.quantile(ta, 0.90, axis=0), color=PALETTE["green_soft"], alpha=0.45)
    ax.plot(ya, np.median(ta, axis=0), color=PALETTE["green_strong"], lw=2.3,
            label=f"A: {int(row_a['tee_number'])} {row_a['tee_nimi']} (2026, age {int(row_a['age_at_survey'])})")
    ax.scatter([row_a["iriaasta"]], [row_a["iri"]], color=PALETTE["green_strong"], s=45, zorder=5)

    # Segment B (faster wear + older file)
    ax.fill_between(yb, np.quantile(tb, 0.10, axis=0), np.quantile(tb, 0.90, axis=0), color=PALETTE["rust_soft"], alpha=0.42)
    ax.plot(yb, np.median(tb, axis=0), color=PALETTE["rust"], lw=2.3,
            label=f"B: {int(row_b['tee_number'])} {row_b['tee_nimi']} (2025, age {int(row_b['age_at_survey'])})")
    ax.scatter([row_b["iriaasta"]], [row_b["iri"]], color=PALETTE["rust"], s=45, zorder=5)

    ax.set_xlabel("Year")
    ax.set_ylabel("Anchored roughness IRI (mm/m)")
    ax.set_title("Anchored forward fans (80% interval)", loc="left")
    ax.set_xlim(2024.8, 2031.2)
    ax.set_ylim(3.05, 4.10)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.3)

    # Right: 2031 densities
    ax = axes[1]
    end_a = ta[:, -1]
    end_b = tb[:, -1]
    pa = float(np.mean(end_a > crit))
    pb = float(np.mean(end_b > crit))
    grid = np.linspace(3.40, 4.10, 250)
    da = gaussian_kde(end_a)(grid)
    db = gaussian_kde(end_b)(grid)

    ax.plot(da, grid, color=PALETTE["green_strong"], lw=2.0)
    ax.fill_betweenx(grid, 0, da, color=PALETTE["green_soft"], alpha=0.45)
    ax.plot(db, grid, color=PALETTE["rust"], lw=2.0)
    ax.fill_betweenx(grid, 0, db, color=PALETTE["rust_soft"], alpha=0.42)
    ax.fill_betweenx(grid[grid >= crit], 0, db[grid >= crit], color=PALETTE["rust"], alpha=0.45)
    ax.axhline(crit, color=PALETTE["rust"], ls="--", lw=1.6)

    ax.text(da.max() * 0.56, 3.45, f"A: {pa:.0%} past {crit:.1f}", color=PALETTE["green_strong"], fontsize=9.2, fontweight="semibold")
    ax.text(db.max() * 0.50, 4.00, f"B: {pb:.0%} past {crit:.1f}", color=PALETTE["rust"], fontsize=9.2, fontweight="semibold")
    ax.set_ylim(3.05, 4.10)
    ax.set_xticks([])
    ax.set_xlabel("2031 posterior density")
    ax.set_title("2031 crossing odds", loc="left")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])

    fig.tight_layout(w_pad=1.2)
    return fig


def plot_dot_vs_shape(audit_df: pd.DataFrame, draws: dict[str, np.ndarray], enc, oid: int = 15066018) -> plt.Figure:
    """Figure 5: One held-out 2026 road — coherence of one joint distribution vs stitched models."""
    apply_style()
    row = audit_df[audit_df["oid"] == oid].iloc[0]
    crit = float(row["iri_crit"])
    actual = float(row["iri"])

    # Simulate exact unseen posterior predictive draws for this road
    rng = np.random.default_rng(123)
    fi = enc.families.index(row["family"])
    ri = enc.regions.index(row["regioon_nimi"])
    ci = enc.road_classes.index(row["road_class"])
    hi = enc.encode_heavy(pd.DataFrame([row]))[0]
    wear_10 = np.exp(
        draws["r0"] + draws["r_fam"][:, fi] + draws["u_reg"][:, ri]
        + draws["u_cls"][:, ci] + draws["b_heavy"] * hi
    )
    mu_log = np.log(draws["iri0"][:, fi] + wear_10 * ((float(row["age_at_survey"]) / AGE_REF) ** draws["gamma"]))
    tot_sd = np.sqrt(draws["s_eta"] ** 2 + draws["sigma"][:, fi] ** 2)
    # 20 samples per posterior draw for smooth density
    pred_draws = np.exp(mu_log[:, None] + rng.normal(size=(len(mu_log), 25)) * tot_sd[:, None]).ravel()
    p_bayes = float(np.mean(pred_draws > crit))

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 4.6), dpi=160, sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35]})

    # Top panel: OLS and LightGBM dots + bolted-on 80% bars
    ax = axes[0]
    y_ols, y_lgb = 1.0, 0.0
    ax.hlines(y_ols, row["ols_q10"], row["ols_q90"], color=PALETTE["brown_strong"], lw=3.2)
    ax.scatter([row["ols_med"]], [y_ols], color=PALETTE["brown_strong"], s=60, zorder=5)
    ax.text(row["ols_q90"] + 0.12, y_ols, f"P(>{crit:.1f}) = {row['ols_p_crit']:.1%}", va="center", fontsize=9.2, color=PALETTE["brown_strong"])

    ax.hlines(y_lgb, row["lgb_q10"], row["lgb_q90"], color=PALETTE["green"], lw=3.2)
    ax.scatter([row["lgb_med"]], [y_lgb], color=PALETTE["green"], s=60, zorder=5)
    ax.text(row["lgb_q90"] + 0.12, y_lgb, f"Classifier P(>{crit:.1f}) = {row['lgb_p_crit']:.1%}  (yet 90th pct = {row['lgb_q90']:.2f} > {crit:.1f}!)",
            va="center", fontsize=9.0, color=PALETTE["rust"], fontweight="semibold")

    ax.axvline(crit, color=PALETTE["rust"], ls="--", lw=1.5)
    ax.axvline(actual, color=PALETTE["ink"], ls=":", lw=1.3)
    ax.set_yticks([y_lgb, y_ols])
    ax.set_yticklabels(["LightGBM\n(stitched models)", "OLS\n(log-linear)"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_title(
        f"Held-out 2026 road: {int(row['tee_number'])} {row['tee_nimi']} (actual 2026 IRI = {actual:.2f}, limit = {crit:.1f})",
        loc="left",
    )

    # Bottom panel: single coherent Bayesian posterior predictive shape
    ax = axes[1]
    xs = np.linspace(1.0, 6.8, 300)
    kde = gaussian_kde(pred_draws[pred_draws < 8.5])(xs)
    ax.plot(xs, kde, color=PALETTE["green_strong"], lw=2.2)
    ax.fill_between(xs, 0, kde, color=PALETTE["green_soft"], alpha=0.40)
    ax.fill_between(xs[xs >= crit], 0, kde[xs >= crit], color=PALETTE["rust"], alpha=0.45,
                    label=f"Tail past {crit:.1f} = {p_bayes:.1%} (from the same distribution)")
    ax.axvline(crit, color=PALETTE["rust"], ls="--", lw=1.5, label=f"Critical limit ({crit:.1f})")
    ax.axvline(actual, color=PALETTE["ink"], ls=":", lw=1.3, label=f"Measured 2026 IRI ({actual:.2f})")
    ax.set_xlabel("Predicted 2026 roughness IRI (mm/m)")
    ax.set_ylabel("Predictive density")
    ax.set_yticks([])
    ax.set_xlim(1.2, 6.6)
    ax.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout(h_pad=0.8)
    return fig


def plot_2026_audit(audit_df: pd.DataFrame) -> plt.Figure:
    """Figure 6: Held-out 2026 reliability calibration & realised critical-segment / cost capture."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), dpi=160)

    y_crit = audit_df["is_critical"].to_numpy(dtype=int)
    real_ruc = audit_df["real_ruc_1yr"].to_numpy(dtype=float)
    aadt = audit_df["kal"].to_numpy(dtype=float)

    specs = [
        ("OLS", "ols_p_crit", PALETTE["brown_strong"], "--"),
        ("LightGBM", "lgb_p_crit", PALETTE["rust_soft"], ":"),
        ("Bayesian (pymc.dims)", "bayes_p_crit", PALETTE["green_strong"], "-"),
    ]

    # Left: reliability diagram (10 quantile bins)
    ax = axes[0]
    ax.plot([0, 0.65], [0, 0.65], color=PALETTE["line"], lw=1.5, ls="--", label="Perfect calibration")
    for name, col_p, color, ls in specs:
        p = audit_df[col_p].to_numpy(dtype=float)
        bins = np.quantile(p, np.linspace(0, 1, 11))
        bins[0] -= 1e-6
        bins[-1] += 1e-6
        bx, by = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p >= lo) & (p < hi)
            if m.sum() >= 50:
                bx.append(p[m].mean())
                by.append(y_crit[m].mean())
        ax.plot(bx, by, marker="o", ms=4.5, lw=2.1, color=color, ls=ls, label=name)
    ax.set_xlabel("Predicted P(past critical)")
    ax.set_ylabel("Observed 2026 critical share")
    ax.set_title("Reliability on 63,335 unseen 2026 segments", loc="left")
    ax.set_xlim(0, 0.58)
    ax.set_ylim(0, 0.58)
    ax.grid(alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.8)

    # Right: realised 2026 excess user-cost capture under traffic-weighted risk ranking
    ax = axes[1]
    fracs = np.linspace(0.0, 1.0, 101)
    ax.plot(fracs * 100, fracs * 100, color=PALETTE["line"], lw=1.4, ls="--", label="Random rota")
    n = len(audit_df)
    for name, col_p, color, ls in specs:
        score = audit_df[col_p].to_numpy(dtype=float) * aadt
        order = np.argsort(-score)
        cum_val = np.r_[0.0, np.cumsum(real_ruc[order]) / real_ruc.sum()]
        idx = np.clip((fracs * n).astype(int), 0, n)
        ax.plot(fracs * 100, cum_val[idx] * 100, lw=2.2, color=color, ls=ls, label=name)
    ax.axvline(10.0, color=PALETTE["brown"], lw=1.0, ls=":")
    ax.text(11.5, 16, "10% inspection\nbudget", fontsize=8.5, color=PALETTE["ink_muted"])
    ax.set_xlabel("Share of 2026 network inspected (%)")
    ax.set_ylabel("Share of measured 2026 excess user cost (%)")
    ax.set_title("Realised 2026 cost capture (P × traffic rank)", loc="left")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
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
    for name, (col, ls, lw) in style_map.items():
        sub = frontier_df[frontier_df["ranking"] == name]
        ax.plot(sub["budget_meur"], sub["benefit_meur"], color=col, ls=ls, lw=lw, label=name)

    ax.axvline(50.0, color=PALETTE["line"], lw=1.4, ls="--")
    f50 = frontier_df[frontier_df["budget_meur"] == 50.0].set_index("ranking")
    y_bay = f50.loc["Bayesian benefit / EUR (2026-2031 posterior)", "benefit_meur"]
    y_sta = f50.loc["Static benefit / EUR (file IRI x traffic)", "benefit_meur"]
    y_wor = f50.loc["Worst first (file IRI)", "benefit_meur"]
    ax.scatter([50, 50, 50], [y_bay, y_sta, y_wor], color=[PALETTE["green_strong"], PALETTE["rust_soft"], PALETTE["brown_strong"]], s=40, zorder=5)
    ax.annotate(f"Bayesian: €{y_bay:.2f}M\n(static: €{y_sta:.2f}M)", (50, y_bay), xytext=(52, y_bay + 4.4),
                fontsize=8.8, color=PALETTE["green_strong"], fontweight="semibold",
                arrowprops=dict(arrowstyle="-", color=PALETTE["green_strong"], lw=0.9))
    ax.annotate(f"Worst / threshold first: €{y_wor:.2f}M", (50, y_wor), xytext=(56, y_wor - 2.3),
                fontsize=8.8, color=PALETTE["brown_strong"],
                arrowprops=dict(arrowstyle="-", color=PALETTE["brown_strong"], lw=0.9))

    ax.set_xlabel("Repair budget (EUR million, KT_025_J7_r1 prices)")
    ax.set_ylabel("Expected 5-year avoided road-user cost (EUR million)")
    ax.set_title("Separating traffic economics from deterioration forecasting", loc="left")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, frontier_df["benefit_meur"].max() * 1.12)
    ax.grid(alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.8)
    fig.tight_layout()
    return fig


def plot_silent_and_van(fc_df: pd.DataFrame) -> plt.Figure:
    """Figure 8: Silent-risk km breakdown by road class + decision-value survey-van map."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: silent-risk km by road class (100% exact sum)
    ax = axes[0]
    tmp = fc_df.copy()
    tmp["len_km"] = tmp["pikkus"] / 1000.0
    silent = tmp[(tmp["is_critical"] == 0) & (tmp["p_crit_target"] >= 0.50)]
    cls_order = ["local", "secondary", "main"]
    vals = [silent.loc[silent["road_class"] == c, "len_km"].sum() for c in cls_order]
    tot = sum(vals)
    colors = [PALETTE["rust"], PALETTE["brown_strong"], PALETTE["green_strong"]]
    bars = ax.barh([CLASS_LABELS[c] for c in cls_order], vals, color=colors, height=0.52)
    for bar, v in zip(bars, vals):
        ax.text(v + tot * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.1f} km ({v/tot*100:.1f}%)",
                va="center", fontsize=9.2, fontweight="semibold", color=PALETTE["ink"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.38)
    ax.set_xlabel("Kilometres acceptable today, ≥50% risk by 2031")
    ax.set_title(f"Where the {tot:.1f} silent km live", loc="left")
    ax.grid(axis="x", alpha=0.6)

    # Right: survey-van priority map (decision uncertainty x traffic stakes x staleness)
    ax = axes[1]
    score = fc_df["voi_score"].to_numpy(dtype=float)
    pos = score > 0
    # Draw quiet background network first
    ax.scatter(fc_df["x_3301"] / 1000.0, fc_df["y_3301"] / 1000.0, s=0.18, color=PALETTE["brown"], alpha=0.42, linewidths=0, rasterized=True)
    # Highlight top-priority survey-van segments
    if pos.any():
        sub = fc_df[pos].copy()
        s_log = np.log1p(sub["voi_score"].to_numpy(dtype=float))
        ord_s = np.argsort(s_log)
        cmap = mpl.colors.LinearSegmentedColormap.from_list("van", [PALETTE["green_soft"], PALETTE["green_strong"], PALETTE["rust"]])
        sc = ax.scatter(
            sub["x_3301"].to_numpy()[ord_s] / 1000.0,
            sub["y_3301"].to_numpy()[ord_s] / 1000.0,
            c=s_log[ord_s], cmap=cmap, s=2.8, alpha=0.92, linewidths=0, rasterized=True,
        )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Where fresh laser surveys change borderline calls", loc="left")

    fig.tight_layout(w_pad=1.6)
    return fig
