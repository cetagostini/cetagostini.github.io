"""Download and assemble Estonia's public Road Register layers (Transpordiamet WFS).

Public WFS endpoint (documented at andmed.eesti.ee/datasets/eesti-teeregister):
    https://teeregister.mnt.ee/290424/wfs

The rural C-group cutoffs, repair unit prices (EUR/m^2, ex VAT), and road-user
cost tables (EUR/veh-km by IRI) come from Transpordiamet methodology
KT_025_J7_r1 (20.12.2021):
    https://transpordiamet.ee/media/163/download
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

WFS_BASE = "https://teeregister.mnt.ee/290424/wfs"

# Official KT_025_J7_r1 Table 5: road-user cost (EUR / vehicle-km) by IRI
RUC_IRI_GRID = np.array([
    0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0,
    5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0,
    10.5, 11.0, 11.5, 12.0, 12.5, 13.0,
], dtype=float)

# SAPA: passenger cars & vans
RUC_SAPA = np.array([
    0.2186, 0.2192, 0.2192, 0.2192, 0.2199, 0.2205, 0.2237, 0.2282,
    0.2320, 0.2358, 0.2403, 0.2441, 0.2480, 0.2531, 0.2576, 0.2620,
    0.2678, 0.2729, 0.2787, 0.2844, 0.2908, 0.2966, 0.3036, 0.3093,
    0.3164, 0.3228,
], dtype=float)

# VAAB: rigid trucks & buses (<= 12 m)
RUC_VAAB = np.array([
    0.7938, 0.7951, 0.7957, 0.7970, 0.7983, 0.8034, 0.8257, 0.8513,
    0.8756, 0.8986, 0.9203, 0.9401, 0.9593, 0.9778, 0.9970, 1.0156,
    1.0354, 1.0545, 1.0756, 1.0974, 1.1191, 1.1421, 1.1651, 1.1894,
    1.2130, 1.2373,
], dtype=float)

# AR: heavy truck-trailers (> 12 m)
RUC_AR = np.array([
    1.1012, 1.1038, 1.1063, 1.1089, 1.1121, 1.1204, 1.1504, 1.1849,
    1.2182, 1.2482, 1.2763, 1.3032, 1.3281, 1.3517, 1.3760, 1.4016,
    1.4278, 1.4559, 1.4847, 1.5141, 1.5447, 1.5754, 1.6074, 1.6400,
    1.6719, 1.7052,
], dtype=float)

# Official KT_025_J7_r1 Table 2: rural highway warning & critical IRI limits (mm/m)
GROUP_LIMITS = {
    "C1": (2.5, 3.0),
    "C2": (3.0, 3.5),
    "C3": (3.5, 3.8),
    "C4": (3.8, 4.5),
}


def ruc_per_km(iri: np.ndarray, share_sapa: np.ndarray, share_vaab: np.ndarray, share_ar: np.ndarray) -> np.ndarray:
    """Weighted road-user cost (EUR / vehicle-km) at given IRI via linear interpolation of KT_025_J7_r1 Table 5."""
    # np.interp holds the endpoint costs outside the tabulated range.
    cost = share_sapa * np.interp(iri, RUC_IRI_GRID, RUC_SAPA)
    cost += share_vaab * np.interp(iri, RUC_IRI_GRID, RUC_VAAB)
    cost += share_ar * np.interp(iri, RUC_IRI_GRID, RUC_AR)
    return cost


def fetch_wfs_layer(
    type_name: str,
    properties: list[str] | None = None,
    include_geom_midpoint: bool = False,
    timeout: int = 300,
) -> pd.DataFrame:
    """Fetch a full WFS layer as GeoJSON and return a flat DataFrame."""
    params = {
        "service": "WFS",
        "version": "1.1.0",
        "request": "GetFeature",
        "typeName": type_name,
        "outputFormat": "geojson",
    }
    if properties is not None:
        props = list(properties)
        if include_geom_midpoint and "msGeometry" not in props:
            props.append("msGeometry")
        params["propertyName"] = ",".join(props)

    url = f"{WFS_BASE}?{urllib.parse.urlencode(params)}"
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "cetagostini-roads-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    data = json.loads(raw.decode("utf-8"))
    feats = data.get("features", [])
    rows = []
    for f in feats:
        row = dict(f.get("properties") or {})
        if include_geom_midpoint:
            geom = f.get("geometry")
            x, y = np.nan, np.nan
            if geom and geom.get("coordinates"):
                coords = geom["coordinates"]
                if geom["type"] == "LineString" and len(coords) > 0:
                    mid = coords[len(coords) // 2]
                    x, y = float(mid[0]), float(mid[1])
                elif geom["type"] == "MultiLineString" and len(coords) > 0 and len(coords[0]) > 0:
                    line = coords[0]
                    mid = line[len(line) // 2]
                    x, y = float(mid[0]), float(mid[1])
                elif geom["type"] == "Point":
                    x, y = float(coords[0]), float(coords[1])
            row["x_3301"] = x
            row["y_3301"] = y
        rows.append(row)
    df = pd.DataFrame(rows)
    print(f"Fetched {type_name}: {len(df):,} rows in {time.time() - t0:.1f}s ({len(raw)/1e6:.1f} MB)")
    return df


def _interval_join_one(
    base: pd.DataFrame,
    layer: pd.DataFrame,
    value_cols: list[str],
    key_cols: tuple[str, ...] = ("tee_number", "soidutee_nr"),
    fallback_tee_only: bool = False,
) -> pd.DataFrame:
    """Attach attributes from an interval layer [alguskm, loppkm] onto 100 m segments by midpoint."""
    out = pd.DataFrame(index=base.index)
    for c in value_cols:
        out[c] = np.nan if pd.api.types.is_numeric_dtype(layer[c]) else None

    layer_clean = layer.dropna(subset=["tee_number", "alguskm", "loppkm"]).copy()
    layer_clean["tee_number"] = layer_clean["tee_number"].astype(int)
    if "soidutee_nr" in key_cols and "soidutee_nr" in layer_clean.columns:
        layer_clean["soidutee_nr"] = pd.to_numeric(layer_clean["soidutee_nr"], errors="coerce").fillna(1).astype(int)

    # Group layer intervals by key
    grouped_layer = {k: g.sort_values("alguskm") for k, g in layer_clean.groupby(list(key_cols), sort=False)}
    grouped_fallback = (
        {k: g.sort_values("alguskm") for k, g in layer_clean.groupby("tee_number", sort=False)}
        if fallback_tee_only
        else {}
    )

    mids = base["mid_km"].to_numpy()
    for key, idx in base.groupby(list(key_cols), sort=False).groups.items():
        sub = grouped_layer.get(key)
        if sub is None and fallback_tee_only:
            tee_num = key[0] if isinstance(key, tuple) else key
            sub = grouped_fallback.get(tee_num)
        if sub is None or len(sub) == 0:
            continue
        starts = sub["alguskm"].to_numpy(dtype=float)
        ends = sub["loppkm"].to_numpy(dtype=float)
        seg_pos = base.index.get_indexer(idx)
        q = mids[seg_pos]
        # Candidate interval: last interval with start <= q
        pos = np.searchsorted(starts, q, side="right") - 1
        valid = (pos >= 0) & (q <= ends[np.clip(pos, 0, len(ends) - 1)] + 1e-4)
        if valid.any():
            matched_idx = idx[valid]
            matched_rows = pos[valid]
            for c in value_cols:
                out.loc[matched_idx, c] = sub[c].to_numpy()[matched_rows]
    return out


def _frost_flag(base: pd.DataFrame, frost: pd.DataFrame) -> pd.Series:
    """Binary indicator: 1 if a 100 m segment overlaps any frost-heave record on the same road."""
    flag = pd.Series(0, index=base.index, dtype=np.int8)
    f = frost.dropna(subset=["tee_number", "alguskm", "loppkm"]).copy()
    f["tee_number"] = f["tee_number"].astype(int)
    grouped = {k: g for k, g in f.groupby("tee_number", sort=False)}

    s_arr = base["alguskm"].to_numpy(dtype=float)
    e_arr = base["loppkm"].to_numpy(dtype=float)
    for tee_num, idx in base.groupby("tee_number", sort=False).groups.items():
        sub = grouped.get(tee_num)
        if sub is None:
            continue
        fs = sub["alguskm"].to_numpy(dtype=float)[:, None]
        fe = sub["loppkm"].to_numpy(dtype=float)[:, None]
        pos = base.index.get_indexer(idx)
        # Overlap: segment start < frost end AND segment end > frost start
        hit = ((s_arr[pos][None, :] < fe) & (e_arr[pos][None, :] > fs)).any(axis=0)
        if hit.any():
            flag.loc[idx[hit]] = 1
    return flag


def map_pavement_family(val: str | None) -> str:
    """Group Estonian pavement types into five physically distinct families."""
    if not isinstance(val, str) or not val.strip():
        return "other"
    s = val.strip().lower()
    if "killustikmastiks" in s or "sma" in s:
        return "stone_mastic"
    if "tuhkbetoon" in s:
        return "oil_shale_concrete"
    if "asfalt" in s:
        return "asphalt_concrete"
    if "mustkate" in s or "stabiliseer" in s or "freesipurust" in s or "makadam" in s or "kompleks" in s:
        return "stabilised_mix"
    if "kruus" in s or "pinnatud" in s or "pindamine" in s or "kergkate" in s:
        return "dressed_gravel"
    return "other"


def map_road_class(lg_jaotus: str | None, tee_number: int) -> str:
    """Standardize national road class: main / secondary / local / ramp."""
    if isinstance(lg_jaotus, str):
        s = lg_jaotus.strip().lower()
        if "põhimaantee" in s:
            return "main"
        if "tugimaantee" in s:
            return "secondary"
        if "kõrvalmaantee" in s:
            return "local"
        if "ramp" in s or "ühendus" in s:
            return "ramp"
    # Fallback by official Estonian road numbering convention
    if 1 <= tee_number <= 11 or tee_number == 92:
        return "main"
    if 12 <= tee_number <= 95:
        return "secondary"
    if 1000 <= tee_number < 100000:
        return "local"
    return "other"


def assign_maintenance_group(road_class: str, aadt: float) -> str:
    """Rural threshold proxy: the snapshot cannot identify built-up (D) sections."""
    if np.isnan(aadt):
        return "unknown"
    if road_class == "main":
        if aadt > 3000:
            return "C1"
        if aadt > 500:
            return "C2"
        # Table 1 has no assignment here. Extend C3 to low-traffic main roads.
        return "C3"
    # secondary, local, ramp
    if aadt > 6000:
        return "C1"
    if aadt > 3000:
        return "C2"
    if aadt > 500:
        return "C3"
    return "C4"


def assign_repair_spec(aadt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """§10.5 and Table 4 scenario, using 9 m rather than distinguishing class I."""
    price = np.where(
        aadt > 6000, 52.0,
        np.where(aadt > 1500, 40.0,
                 np.where(aadt > 500, 32.0, 19.0)),
    )
    width = np.where(
        aadt > 3000, 9.0,
        np.where(aadt > 500, 8.0, 7.0),
    )
    fresh_iri = np.where(
        aadt > 6000, 1.0,
        np.where(aadt > 1500, 1.1,
                 np.where(aadt > 500, 1.3, 2.4)),
    )
    return price, width, fresh_iri


def download_and_build(out_dir: Path) -> pd.DataFrame:
    """Download all public WFS layers and assemble the segment-level dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(exist_ok=True)

    # 1. Roughness (IRI) — base table of national paved 100 m segments
    tasas = fetch_wfs_layer(
        "ms:n_tasas",
        properties=[
            "oid", "tee_number", "tee_nimi", "soidutee_nr",
            "alguskm", "loppkm", "pikkus", "iri", "iriaasta", "taskpv",
        ],
        include_geom_midpoint=True,
    )

    # 2. Pavement type and construction year
    kate = fetch_wfs_layer(
        "ms:n_kate",
        properties=[
            "tee_number", "soidutee_nr", "alguskm", "loppkm",
            "kate_kate_val", "kate_yldine", "kataasta", "katvanus",
        ],
    )

    # 3. Traffic counts (AADT + vehicle mix)
    liiklus = fetch_wfs_layer(
        "ms:n_liiklussagedus",
        properties=[
            "tee_number", "soidutee_nr", "alguskm", "loppkm",
            "kal", "sapa", "vaab", "ar", "sapaarv", "vaabarv", "ararv", "loenda",
        ],
    )

    # 4. Frost heave damage
    kulm = fetch_wfs_layer(
        "ms:n_kulmakerked",
        properties=["tee_number", "alguskm", "loppkm", "kulk_kktase_xv", "kkaasta"],
    )

    # 5. Regional management unit (Ida/Lääne/Lõuna/Põhja-Eesti)
    haldus = fetch_wfs_layer(
        "ms:n_mnta_haldus",
        properties=["tee_number", "soidutee_nr", "alguskm", "loppkm", "regioon_nimi", "mk_nimi"],
    )

    # 6. Road classification
    liigitus = fetch_wfs_layer(
        "ms:n_liigitus",
        properties=["tee_number", "soidutee_nr", "alguskm", "loppkm", "lg_jaotus_val"],
    )

    # Save raw layers locally in scratch/raw or skip committing huge raw files; we save parquet!
    df = tasas.copy()
    for c in ["tee_number", "soidutee_nr", "alguskm", "loppkm", "pikkus", "iri", "iriaasta"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["tee_number", "alguskm", "loppkm", "iri", "iriaasta"]).copy()
    df["tee_number"] = df["tee_number"].astype(int)
    df["soidutee_nr"] = df["soidutee_nr"].fillna(1).astype(int)
    df["iriaasta"] = df["iriaasta"].astype(int)
    df["mid_km"] = 0.5 * (df["alguskm"] + df["loppkm"])
    df = df.reset_index(drop=True)

    # Filter attribute layers to national roads present in tasas before joining
    nat_roads = set(df["tee_number"].unique())
    kate = kate[pd.to_numeric(kate["tee_number"], errors="coerce").isin(nat_roads)].copy()
    liiklus = liiklus[pd.to_numeric(liiklus["tee_number"], errors="coerce").isin(nat_roads)].copy()
    kulm = kulm[pd.to_numeric(kulm["tee_number"], errors="coerce").isin(nat_roads)].copy()
    haldus = haldus[pd.to_numeric(haldus["tee_number"], errors="coerce").isin(nat_roads)].copy()
    liigitus = liigitus[pd.to_numeric(liigitus["tee_number"], errors="coerce").isin(nat_roads)].copy()

    # Join interval layers
    j_kate = _interval_join_one(
        df, kate, ["kate_kate_val", "kate_yldine", "kataasta", "katvanus"], fallback_tee_only=True
    )
    j_liik = _interval_join_one(
        df, liiklus, ["kal", "sapa", "vaab", "ar", "sapaarv", "vaabarv", "ararv", "loenda"], fallback_tee_only=True
    )
    j_hald = _interval_join_one(df, haldus, ["regioon_nimi", "mk_nimi"], fallback_tee_only=True)
    j_liig = _interval_join_one(df, liigitus, ["lg_jaotus_val"], fallback_tee_only=True)

    df = pd.concat([df, j_kate, j_liik, j_hald, j_liig], axis=1)
    df["frost"] = _frost_flag(df, kulm)

    # Numeric cleanup
    for c in ["kataasta", "katvanus", "kal", "sapa", "vaab", "ar", "sapaarv", "vaabarv", "ararv", "loenda"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Derived modeling fields
    df["family"] = df["kate_kate_val"].map(map_pavement_family)
    df["road_class"] = [map_road_class(v, t) for v, t in zip(df["lg_jaotus_val"], df["tee_number"])]
    df["age_at_survey"] = (df["iriaasta"] - df["kataasta"]).clip(lower=0.5)
    # Heavy vehicles per day: VAAB + AR
    heavy_cnt = df["vaabarv"].fillna(0) + df["ararv"].fillna(0)
    heavy_from_pct = df["kal"] * (df["vaab"].fillna(0) + df["ar"].fillna(0)) / 100.0
    df["heavy_aadt"] = np.where(heavy_cnt > 0, heavy_cnt, heavy_from_pct)
    df["heavy_aadt"] = np.where(df["kal"].isna(), np.nan, np.clip(df["heavy_aadt"], 0.0, None))

    # Vehicle class shares (normalized to 1)
    s_tot = df["sapa"].fillna(0) + df["vaab"].fillna(0) + df["ar"].fillna(0)
    df["share_sapa"] = np.where(s_tot > 0, df["sapa"].fillna(0) / s_tot, 0.88)
    df["share_vaab"] = np.where(s_tot > 0, df["vaab"].fillna(0) / s_tot, 0.07)
    df["share_ar"] = np.where(s_tot > 0, df["ar"].fillna(0) / s_tot, 0.05)

    # Apply the same rural proxy to every row, including possible built-up sections.
    df["maint_group"] = [assign_maintenance_group(rc, a) for rc, a in zip(df["road_class"], df["kal"])]
    df["iri_warn"] = df["maint_group"].map(lambda g: GROUP_LIMITS.get(g, (np.nan, np.nan))[0])
    df["iri_crit"] = df["maint_group"].map(lambda g: GROUP_LIMITS.get(g, (np.nan, np.nan))[1])
    df["is_critical"] = (df["iri"] > df["iri_crit"]).astype(np.int8)

    # Repair unit price, standard width, post-repair IRI (KT_025_J7_r1 Table 4)
    price, width, fresh = assign_repair_spec(df["kal"].fillna(0).to_numpy())
    df["repair_eur_m2"] = price
    df["repair_width_m"] = width
    df["repair_fresh_iri"] = fresh
    df["repair_cost_eur"] = df["pikkus"].fillna(100.0) * df["repair_width_m"] * df["repair_eur_m2"]

    out_path = out_dir / "estonia_roads.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nSaved assembled dataset: {out_path} ({len(df):,} rows, {out_path.stat().st_size/1e6:.2f} MB)")
    return df


if __name__ == "__main__":
    article_dir = Path(__file__).resolve().parent.parent
    df = download_and_build(article_dir / "data")
    print("\nSurvey wave counts (iriaasta):")
    print(df["iriaasta"].value_counts().sort_index())
    print("\nPavement family counts:")
    print(df["family"].value_counts())
    print("\nRegion counts:")
    print(df["regioon_nimi"].value_counts(dropna=False))
    print("\nRoad class counts:")
    print(df["road_class"].value_counts(dropna=False))
    print("\nCritical share (among valid limits):", df.loc[df["iri_crit"].notna(), "is_critical"].mean())
