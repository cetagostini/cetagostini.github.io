# Cuando las carreteras viejas parecen estar bien: modelado del deterioro vial con PyMC Dims

> ¿Con qué precisión predice un modelo bayesiano en PyMC 6.5 la irregularidad del pavimento? Comparación con 63.335 mediciones de 2026 en Estonia que no se usaron para ajustar los modelos.

By Carlos Trujillo

Source: https://cetagostini.github.io/es/articles/when_old_roads_look_fine/when_old_roads_look_fine.html

## Introducción

Dos tramos de carretera en Estonia presentan casi la misma irregularidad superficial: 3,16 y 3,17 mm/m. Una lista de reparaciones ordenada por irregularidad los colocaría juntos. Pero la primera medición es de 2026, cuando el pavimento tenía ocho años. La segunda es de 2025, cuando solo tenía cinco.

¿Qué carretera debería visitar ahora la furgoneta de medición? El Registro Vial público de Estonia ofrece una medición láser por tramo, pero solo la más reciente. Un pavimento nuevo sustituye al antiguo en el registro. Los pavimentos antiguos que aún figuran en él hablan tanto del mantenimiento como del desgaste.

Un modelo bayesiano en **PyMC 6.5** reúne mediciones de carreteras de construcción similar. En un escenario sin más reparaciones, puede señalar tramos que hoy parecen aceptables. Una sola instantánea no basta para saber a qué ritmo se deteriorará cada una de las dos carreteras.

La instantánea de diciembre de 2026 permite contrastar las predicciones con las mediciones. El modelo se acerca al recuento total observado, pero sobrestima el riesgo en los tramos que sitúa en los primeros puestos. Esa diferencia importa a la hora de decidir adónde enviar la furgoneta o cómo gastar **50 millones de euros**.

## Resumen rápido

- **La comparación:** El modelo bayesiano estima que el 8,71 % de las 63.335 mediciones que no se usaron en el ajuste supera el umbral. La proporción observada es del 9,23 %. Los errores de predicción motivaron cambios en los modelos, así que la comparación es exploratoria.
- **La proyección:** Sin reparaciones, el modelo señala 208,0 km que no superaban el umbral en la última medición. El registro no permite comprobar cuántos lo superarán para 2031.
- **El presupuesto:** Ordenar las reparaciones por beneficio estimado por euro explica la mayor parte de la mejora respecto a ordenarlas por irregularidad. Con un presupuesto de 50 millones de euros, proyectar el desgaste añade unos 32.000 € al beneficio estimado.

## Qué publica Estonia sobre sus carreteras

El [servicio WFS público de Transpordiamet](https://andmed.eesti.ee/datasets/eesti-teeregister) proporciona seis capas. Los registros se enlazan por número de carretera, calzada e intervalo kilométrico. Cuando no coinciden los datos de calzada, el cruce solo usa el número de carretera y el intervalo.

1.  **`ms:n_tasas`** — Índice de Regularidad Internacional (IRI, mm/m), fecha de medición y geometría en EPSG:3301. El levantamiento láser mide la irregularidad de secciones de unos 100 m.
2.  **`ms:n_kate`** — material del pavimento y año de construcción (`kataasta`).
3.  **`ms:n_liiklussagedus`** — tráfico medio diario anual (AADT) de 2025. Los grupos de vehículos son turismos y furgonetas (`SAPA`), camiones rígidos y autobuses (`VAAB`), y camiones con remolque (`AR`).
4.  **`ms:n_kulmakerked`** — daños cartografiados por levantamiento del terreno debido a heladas. Cualquier solapamiento en la misma carretera activa el indicador, con independencia de la fecha del registro.
5.  **`ms:n_mnta_haldus`** — región de gestión (`Ida-Eesti`, `Lääne-Eesti`, `Lõuna-Eesti`, `Põhja-Eesti`).
6.  **`ms:n_liigitus`** — todos los registros conservados indican `riigitee` (carretera nacional). El análisis clasifica como principales las carreteras 1–11 y la 92. Los demás números del 12 al 95 se agrupan como carreteras secundarias. Las restantes tienen cuatro o cinco dígitos en la instantánea y se consideran locales.

**¿Qué se considera crítico?** Transpordiamet fija límites de IRI distintos para los tramos rurales y urbanizados en [KT_025_J7_r1, apartados 10.1–10.3](https://transpordiamet.ee/media/163/download). Por encima de 6.000 vehículos al día, el límite rural C1 es de 3,0 mm/m. El límite D1 para tramos urbanizados es de 4,0 mm/m.

La instantánea no recoge esa distinción. El análisis usa **los umbrales rurales como aproximación** en toda la red. Los límites C1–C4 son 3,0, 3,5, 3,8 y 4,5 mm/m. La tabla 1 deja sin clasificar las carreteras principales con un máximo de 500 vehículos al día. El análisis asigna la categoría C3 a esos 19 tramos.

Aquí, «crítico» significa que el IRI supera estrictamente el umbral de referencia. No significa que la agencia haya seleccionado el tramo para repararlo.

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

La tabla resultante contiene 126.936 tramos. Al excluir tres secciones adoquinadas (`munakivitee`), quedan 126.933. Las variables predictoras registradas no tienen valores faltantes.

| Métrica | Valor |
|----|---:|
| Tramos pavimentados modelados de la red nacional (100 m) | 126,933 (se excluyen 3 tramos adoquinados) |
| Longitud de red modelada | 12,582.2 km |
| Cobertura de covariables (pavimento, edad, tráfico, región, clase) | 100.0% |
| Campañas de medición: 2023 / 2024 / 2025 (muestra de entrenamiento) | 429 / 439 / 62,730 (total 63,598) |
| Campaña de medición: 2026 (excluida del ajuste) | 63,335 |
| Por encima del umbral de referencia en la última medición | 8.91% (8.59% en 2023–2025; 9.23% en 2026) |

Código

``` sourceCode
fig = plot_network_map(df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-network-map-output-1.png" class="img-fluid figure-img" alt="Mapa de Estonia con la red vial pavimentada coloreada según el IRI en relación con el umbral rural." />
<figcaption>Figura 1: Irregularidad medida en relación con el umbral rural de referencia. Un valor superior a uno indica que se superó el umbral en la última medición.</figcaption>
</figure>

El mapa combina cuatro años de mediciones. Aproximadamente la mitad son de 2026. La mayoría de las demás son de 2025, pero 868 aún datan de 2023 o 2024. El asfalto sigue envejeciendo cuando la furgoneta se marcha.

## Por qué las carreteras viejas parecen estar bien en el registro

El punto de partida son los 63.598 tramos medidos antes de 2026. ¿Cómo varía la irregularidad con la edad del pavimento y el tráfico pesado?

Código

``` sourceCode
fig = plot_naive_paradox(train)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-naive-paradox-output-1.png" class="img-fluid figure-img" alt="Curvas por edad para cuatro familias de pavimentos e IRI mediano por decil de tráfico pesado." />
<figcaption>Figura 2: Las curvas agrupan las edades hasta los 70 años y muestran solo intervalos con al menos 40 mediciones por material. El decil con más tráfico pesado tiene la menor mediana de irregularidad.</figcaption>
</figure>

El asfalto mástico pétreo presenta un IRI mediano de 0,82 mm/m hasta los tres años y de 0,75 en el intervalo de 16–22 años. En el hormigón asfáltico, la mediana pasa de 0,76 a 1,51 en esos mismos intervalos. El decil con más tráfico pesado tiene una mediana de 0,83, frente a 2,80 en el de menor tráfico pesado.

Abraham Wald se enfrentó a un problema de selección similar al estudiar los daños en los aviones que regresaban del combate (Mangel & Samaniego, 1984). El registro también muestra los pavimentos que han sobrevivido. Si se renuevan pronto los que se desgastan deprisa, estos desaparecen de los grupos de mayor edad. Los corredores más transitados también pueden tener pavimentos más resistentes o reparaciones más frecuentes.

Este patrón no implica que los camiones alisen el asfalto. Una regresión flexible puede captar estos patrones sin aprender qué ocurre cuando dejan de hacerse reparaciones.

## Un modelo de desgaste con dimensiones nombradas en `pymc.dims`

¿Qué parte de un valor alto de irregularidad corresponde al tramo y qué parte comparte con otros tramos? Con una sola medición por tramo, un efecto propio del tramo y el ruido de medición compiten por explicar la misma variación.

Una **cohorte de construcción** agrupa tramos con el mismo número de carretera. Los tramos comparten año de construcción, familia de materiales, año de medición, región de gestión y clase de carretera. El modelo llama `stretch` a esta dimensión. Una cohorte puede incluir secciones separadas de la misma carretera. No tienen por qué ser contiguas ni pertenecer a la misma calzada.

El entrenamiento abarca **2.876 cohortes** con una mediana de 11 mediciones. De las 5.312 cohortes de todas las campañas, 907 tienen un solo tramo. Las cohortes con varias mediciones ayudan a estimar la variación dentro de los grupos y entre ellos. Las cohortes de un solo tramo aprovechan esas estimaciones.

**El tamaño de la cohorte aporta información.** De los 502 tramos de entrenamiento que son los únicos de su cohorte, el 45,8 % supera el umbral. Entre los 11.341 tramos de cohortes de más de 100, solo lo supera el 1,4 %. Cada modelo usa el logaritmo del cociente entre el tamaño de la cohorte y diez mediciones. El recuento puede variar según la cobertura de la campaña y cómo se divida la carretera en tramos.

El modelo supone que el desgaste es positivo si no hay reparaciones. Sean f_g, r_g, c_g y a_g la familia de materiales, la región, la clase y la edad de la cohorte g. La edad es el año de medición menos el año de construcción, con un mínimo de medio año.

El tráfico pesado se mide por el número diario de camiones y autobuses. El codificador estandariza el logaritmo de uno más ese recuento con la media y la desviación estándar de los datos de entrenamiento. Limita el resultado a \[-2.5,2.5\] antes de promediarlo en cada cohorte. Esa media, h_g, entra en la escala de desgaste a diez años:

\text{wear}\_{10,g} = \exp\\\big(r_0 + r\_{\text{fam}}\[f_g\] + u\_{\text{reg}}\[r_g\] + u\_{\text{cls}}\[c_g\] + \beta\_{\text{heavy}}\\ h_g\big)

s_g = \beta\_{\text{size}}\log(n_g/10), \qquad \mu_g = \log\\\Big(\text{iri0}\[f_g\] + \text{wear}\_{10,g} \cdot \left(\frac{a_g}{10}\right)^{\gamma}\Big) + s_g

\theta_g \sim \mathcal{N}(\mu_g,\\ s\_\eta), \qquad \log(\text{IRI}\_i) \sim \mathcal{N}\\\big(\theta\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i,\\ \sigma\[f_i\]\big)

El modelo mide la edad en décadas. El parámetro \gamma controla la curvatura del desgaste. El valor base \text{iri0} corresponde a una cohorte de diez tramos, en la que el ajuste por tamaño s_g es cero. Los tramos de la cohorte comparten un logaritmo del IRI \theta_g, y el indicador de heladas desplaza el valor previsto para cada medición. Las distribuciones normales anteriores se parametrizan con desviaciones estándar.

**Las mediciones de tramos contiguos aportan menos información que las independientes.** La última ecuación describe una medición a la vez. Dentro de cada cohorte y calzada, los residuos siguen un proceso autorregresivo de primer orden. La correlación es de \rho entre tramos contiguos y de \rho^2 entre los que están a dos pasos; una discontinuidad inicia una secuencia nueva. La muestra de entrenamiento contiene 60.146 pares de tramos contiguos.

El código usa cinco dimensiones con nombre: `family`, `region`, `road_class`, `stretch` y `segment`. El logaritmo del IRI de cada cohorte tiene una parametrización centrada. Los cuatro efectos regionales usan una parametrización no centrada para que el muestreador pueda explorar casos con poca variación regional.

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

El ejemplo ejecutable selecciona 500 cohortes de entrenamiento completas, no tramos sueltos. Usa el mismo modelo que el ajuste completo. Las figuras y las tablas de decisión se basan en el ajuste completo realizado por separado.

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

El ajuste completo usa cuatro cadenas de `nutpie` con 1.500 pasos de adaptación y 4.000 muestras conservadas por cadena. El [apéndice](#full-fit-sampling-diagnostics) presenta diagnósticos de todos los parámetros, incluidos los efectos de cohorte.

### Cómo cambia la distribución posterior con 63.598 tramos de entrenamiento

La tabla muestra algunas estimaciones del ajuste completo. Los valores iniciales de los materiales describen el modelo a edad cero. Son extrapolaciones, en especial para los materiales que ya no se usan en carreteras nuevas.

Código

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
<th>Parámetro</th>
<th>Media</th>
<th>DE</th>
<th>ESS (parte central)</th>
<th>R-hat</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>IRI inicial: asfalto mástico pétreo (SMA)</td>
<td>1.018</td>
<td>0.054</td>
<td>2,108</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>IRI inicial: hormigón asfáltico</td>
<td>1.059</td>
<td>0.049</td>
<td>970</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>IRI inicial: mezcla estabilizada</td>
<td>2.279</td>
<td>0.086</td>
<td>1,466</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>IRI inicial: hormigón con cenizas de esquisto bituminoso*</td>
<td>1.393</td>
<td>0.404</td>
<td>2,436</td>
<td>1.001</td>
</tr>
<tr class="odd">
<td>IRI inicial: grava con tratamiento superficial</td>
<td>1.924</td>
<td>0.126</td>
<td>1,736</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>Logaritmo del desgaste por clase: corredores principales</td>
<td>-0.665</td>
<td>0.134</td>
<td>949</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Logaritmo del desgaste por clase: carreteras secundarias</td>
<td>+0.142</td>
<td>0.069</td>
<td>1,218</td>
<td>1.003</td>
</tr>
<tr class="even">
<td>Logaritmo del desgaste por clase: carreteras locales de la red nacional</td>
<td>+0.523</td>
<td>0.075</td>
<td>1,000</td>
<td>1.002</td>
</tr>
<tr class="odd">
<td>Logaritmo del desgaste por región: Ida-Eesti (este)</td>
<td>-0.003</td>
<td>0.024</td>
<td>8,649</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Logaritmo del desgaste por región: Lääne-Eesti (oeste)</td>
<td>-0.033</td>
<td>0.021</td>
<td>10,690</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Logaritmo del desgaste por región: Lõuna-Eesti (sur)</td>
<td>+0.074</td>
<td>0.022</td>
<td>9,364</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Logaritmo del desgaste por región: Põhja-Eesti (norte)</td>
<td>-0.039</td>
<td>0.025</td>
<td>8,946</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Efecto del tráfico pesado en el logaritmo del desgaste (por DE del logaritmo del AADT de vehículos pesados)</td>
<td>-0.225</td>
<td>0.019</td>
<td>6,637</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Ajuste del logaritmo del IRI por levantamiento debido a heladas (+1 en el indicador para tramos marcados)</td>
<td>+0.057</td>
<td>0.008</td>
<td>18,128</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Coeficiente del logaritmo del tamaño de la cohorte</td>
<td>-0.168</td>
<td>0.004</td>
<td>7,428</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Correlación entre residuos de tramos contiguos</td>
<td>0.428</td>
<td>0.004</td>
<td>11,928</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Exponente de la curva de desgaste por edad (gamma)</td>
<td>0.635</td>
<td>0.042</td>
<td>1,051</td>
<td>1.003</td>
</tr>
<tr class="even">
<td>DE del logaritmo del IRI entre cohortes</td>
<td>0.233</td>
<td>0.004</td>
<td>10,022</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>DE del logaritmo del IRI dentro de la cohorte (hormigón asfáltico)</td>
<td>0.284</td>
<td>0.002</td>
<td>18,140</td>
<td>1.000</td>
</tr>
</tbody>
</table>
<figcaption>Tabla 1: Estimaciones seleccionadas a partir de 16.000 muestras de las cuatro cadenas. La muestra de entrenamiento contiene 63.598 tramos.</figcaption>
</figure>

*\*El pavimento de hormigón con cenizas de esquisto bituminoso más joven de la instantánea tenía 34 años cuando se midió.*

Código

``` sourceCode
fig = plot_prior_vs_posterior(draws)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-prior-vs-posterior-output-1.png" class="img-fluid figure-img" alt="Distribuciones a priori y posteriores del coeficiente de tráfico pesado y del exponente de edad, con intervalos para la clase de carretera y las heladas." />
<figcaption>Figura 3: El coeficiente ajustado del tráfico pesado cambia de signo respecto a la media a priori. La curva de desgaste por edad que resulta del ajuste es cóncava.</figcaption>
</figure>

**La asociación con el tráfico persiste tras el ajuste.** El coeficiente del tráfico pesado tiene una media a priori de +0,2 y una media posterior de −0,225. Incluso dentro de una misma clase de carretera y familia de materiales, un mayor tráfico pesado predice una escala de desgaste menor. La instantánea no permite saber si la asociación se debe a la construcción, al mantenimiento o a otro factor.

El exponente de la edad tiene una media posterior de 0,635. Con ese valor, la curva sube cada vez más despacio a medida que envejece el pavimento. El modelo descarta por construcción que el pavimento mejore por sí solo. Los datos no bastan para determinar la forma de la curva.

La clase de carretera marca más diferencias en la escala de desgaste ajustada que la región. Los coeficientes de las carreteras locales y principales difieren en 1,19 en la escala logarítmica. La mayor diferencia entre regiones es de 0,11. El indicador de heladas suma 0,057 al valor ajustado del logaritmo del IRI.

El coeficiente del tamaño de la cohorte es de −0,168. Con las demás variables fijas, al duplicar el tamaño de la cohorte el modelo predice una mediana de irregularidad alrededor de un 11 % menor. Ampliar una campaña de medición no haría más liso el pavimento.

## Dos carreteras, mediciones casi idénticas y riesgos distintos

En las dos carreteras del inicio, ¿cuánto mayor es la irregularidad de cada cohorte de lo que predice el modelo a partir de sus características?

Sean y_i = \log(\text{IRI}\_i) y \mu\_{\text{det},i} = \mu\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i. La desviación de la cohorte es \eta_g = \theta_g - \mu_g. Condicionada a una muestra de los parámetros globales \phi, la verosimilitud normal da una actualización exacta:

w_i = 1 - d_i \frac{\rho}{1+\rho}, \qquad v_g = \left(\frac{1}{s\_\eta^2} + \frac{\sum\_{i \in g} w_i}{\sigma\_{f_g}^2}\right)^{-1}

m_g = \frac{v_g}{\sigma\_{f_g}^2}\sum\_{i \in g} w_i(y_i - \mu\_{\text{det},i}), \qquad \eta_g \mid \mathbf{y}\_g,\phi \sim \mathcal{N}(m_g, \sqrt{v_g}).

Aquí v_g denota la varianza condicional y d_i es el número de tramos contiguos al tramo i dentro de su secuencia. Con la correlación ajustada de 0,428, una medición aislada recibe un peso de 1; una en un extremo, de 0,70; y una interior, de 0,40.

Cada campaña de medición tiene sus propias cohortes. Para la proyección, las mediciones de 2026 se usan para estimar las desviaciones de sus cohortes sin modificar el ajuste global. Las predicciones se promedian sobre 400 muestras de los parámetros globales, 100 por cadena.

Una desviación respecto a la irregularidad esperada no es una tasa de desgaste medida. **La proyección supone que la desviación de la cohorte, el ajuste por tamaño y el efecto de las heladas modulan la magnitud del desgaste futuro.**

La proyección mantiene fija la última medición y suma el desgaste sin más reparaciones. Para el tramo i de la cohorte g, medido en el año t_i, el escenario da:

\text{IRI}\_i(t) = \text{IRI}\_i + \exp\\\big(s_g + \eta_g + \beta\_{\text{frost}}\\\text{frost}\_i\big)\\\text{wear}\_{10,g} \left\[\left(\frac{a_g + (t - t_i)}{10}\right)^{\gamma} - \left(\frac{a_g}{10}\right)^{\gamma}\right\].

Ambos tramos son de hormigón asfáltico y comparten el umbral C3 de 3,8 mm/m. Sus mediciones difieren en solo 0,01 mm/m, pero la segunda carretera tiene un año más para alcanzar el umbral.

Código

``` sourceCode
fig = plot_twin_roads(fc_df, draws, enc, oid_a=15029570, oid_b=13657627)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-twin-roads-output-1.png" class="img-fluid figure-img" alt="La probabilidad de superar los 3,8 mm/m para 2031 es del 6,2 % para la carretera A y del 84,5 % para la B." />
<figcaption>Figura 4: Cada proyección parte de la última medición. El sombreado muestra el intervalo central del 80 % de las proyecciones de irregularidad si no se realizan más reparaciones.</figcaption>
</figure>

| Tramo | Carretera | Vehículos/día | Tamaño de la cohorte | IRI en 2031, 80 % central | Probabilidad de superar 3.8 |
|----|----|---:|---:|---:|---:|
| A | `20170 Märjamaa-Konuvere tee` | 709 | 3 | 3.58–3.78 | **6.2%** |
| B | `16136 Taebla-Kullamaa tee` | 640 | 9 | 3.78–4.00 | **84.5%** |

Con estos supuestos, valdría la pena volver a medir el tramo B. Su pavimento es más joven y su medición, más antigua. La curva ajustada atribuye más desgaste a esos primeros años. Ninguno de los dos tramos tiene una segunda medición para comprobar la predicción.

La agrupación también importa. Las tres secciones de la cohorte del tramo A empiezan en los puntos kilométricos 0, 6,0 y 6,1. El tráfico diario oscila entre 709 y 3.798 vehículos. Usar la misma media de cohorte al ajustar y predecir mantiene la coherencia de la comparación. Eso no hace intercambiables a las secciones.

## Qué se puede comprobar con las mediciones de 2026

La prueba reserva las mediciones de irregularidad de 2026. Con solo los demás campos de la instantánea, ¿pueden los modelos predecir qué tramos superaron su umbral ese año?

El conjunto de entrenamiento contiene 63.598 mediciones de 2023–2025. La muestra de prueba reúne 63.335 tramos de 638 carreteras. Los dos conjuntos comparten 77 números de carretera. Es una nueva campaña de medición, no un conjunto de carreteras totalmente nuevas. Las variables predictoras proceden de la instantánea compilada, no de un archivo que documente qué sabían los responsables de planificación antes de cada campaña.

Los errores de predicción de 2026 motivaron dos cambios. Los tres modelos incorporaron el tamaño de la cohorte como predictor, y el modelo bayesiano tiene ahora en cuenta la relación entre los errores de tramos contiguos. Ninguno usa las mediciones de irregularidad de 2026 para el ajuste. Haría falta una nueva campaña de medición para una prueba independiente.

Para esta comparación, la predicción bayesiana integra tanto la desviación desconocida de la cohorte como el ruido de una sola medición. No usa ninguna medición de 2026 de los tramos contiguos. **Esta comparación no puede validar las proyecciones a cinco años ni el orden de prioridad de las reparaciones.**

Los dos modelos de referencia usan el tráfico de cada tramo en lugar del promedio de su cohorte. Ambos incluyen la edad, el logaritmo de la edad, el logaritmo del tamaño de la cohorte, el material, la región, la clase y las heladas. El modelo log-lineal usa una pequeña penalización ridge (`1e-6`) y una desviación estándar residual por familia. En las tablas, este ajuste casi idéntico al de mínimos cuadrados ordinarios figura como «OLS».

LightGBM ajusta modelos separados para la mediana y los percentiles 10 y 90. Su clasificador binario recibe también el umbral de referencia del tramo. Los demás métodos evalúan sus distribuciones predictivas en ese umbral.

### Coherencia frente a precisión en un tramo reservado para la prueba

El tramo `22252 Lohkva-Kabina-Vanamõisa tee` tiene un pavimento estabilizado, 41 años de antigüedad y un umbral de 3,8. La medición de 2026 fue de 3,82 mm/m.

Código

``` sourceCode
fig = plot_dot_vs_shape(audit_df, draws, enc, oid=15066018)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-dot-vs-shape-output-1.png" class="img-fluid figure-img" alt="Predicción mediana e intervalos para un tramo reservado para la prueba, con la densidad bayesiana sombreada por encima del umbral." />
<figcaption>Figura 5: Tres predicciones para un mismo tramo. El área sombreada bajo la densidad bayesiana indica la probabilidad de superar el umbral.</figcaption>
</figure>

LightGBM sitúa el percentil 90 en 4,25 mm/m. Su clasificador, ajustado por separado, da una probabilidad del 17,6 % de superar 3,8. Las dos predicciones concuerdan para este tramo.

En toda la campaña, ambas predicciones discrepan en **5.018 tramos (7,9 %)**. Un percentil 90 por encima del umbral implica al menos un 10 % de probabilidad de superarlo. El clasificador puede dar una probabilidad inferior al 10 % o cometer el error contrario cuando el percentil queda por debajo del umbral.

Código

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

La mediana bayesiana de 3,29, el intervalo del 80 % (2,07–5,25) y la probabilidad del 34,8 % de superar el umbral provienen de una misma distribución. Como en OLS, las estimaciones concuerdan por construcción. Eso no garantiza su precisión.

### Resultados completos de la prueba con las mediciones de 2026

La pendiente de calibración indica en qué medida debe aumentar o disminuir la dispersión de los logits predichos. No revela si, en promedio, el modelo predice demasiadas superaciones del umbral. Para comprobarlo, se compara la probabilidad media de cada modelo con la proporción observada del **9,23 %**.

Código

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
<th>Modelo predictivo</th>
<th>MAE (IRI)</th>
<th>Cobertura del 80 %</th>
<th>Brier (crít.)</th>
<th>Riesgo medio</th>
<th>Intercepto</th>
<th>Pendiente</th>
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
<td>Bayesiano (pymc.dims)</td>
<td>0.647</td>
<td>82.3%</td>
<td>0.0744</td>
<td>8.71%</td>
<td>-0.32</td>
<td>0.76</td>
</tr>
</tbody>
</table>
<figcaption>Tabla 2: Precisión y calibración en los 63.335 tramos medidos en 2026. Cuanto menores sean el error absoluto medio (MAE) y la puntuación de Brier, mejor.</figcaption>
</figure>

Código

``` sourceCode
fig = plot_2026_audit(audit_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-2026-audit-output-1.png" class="img-fluid figure-img" alt="Curvas de calibración y proporción del sobrecoste estimado para los usuarios que representan los tramos seleccionados con distintos presupuestos de inspección." />
<figcaption>Figura 6: El modelo bayesiano subestima el riesgo en varios grupos, pero lo sobrestima en el decil de mayor riesgo. El segundo panel ordena los tramos por el producto de la probabilidad de superar el umbral y el tráfico.</figcaption>
</figure>

**La media oculta errores en ambos sentidos.** En el decil de mayor riesgo, el modelo bayesiano predice que el 35,7 % de los tramos superará el umbral. Solo el 31,3 % lo supera. La pendiente de calibración es de 0,76 y el intercepto de −0,32.

El tamaño de la cohorte ayuda a predecir el riesgo, pero el modelo sigue sobreestimándolo en grupos pequeños. En las cohortes de dos a cinco tramos, predice un 25,8 % frente al 17,7 % observado. En las de más de 100 tramos, la predicción baja al 1,6 % frente al 3,5 % observado.

**No hay un ganador claro según la puntuación de Brier.** La diferencia entre la puntuación bayesiana y la de OLS es de −0,00099 (error estándar de 0,00088). Frente a LightGBM, la diferencia es de −0,00022 (error estándar de 0,00070). Estas estimaciones pareadas agrupan los errores por número de carretera y abarcan 638 carreteras. El cálculo trata las carreteras como independientes y los modelos ajustados como fijos.

**LightGBM obtiene el menor MAE.** En una comprobación aparte se añaden cinco años a la edad del pavimento y se mantienen fijas las demás variables. LightGBM predice un pavimento más liso en el 29,3 % de los tramos. En esta comprobación no lo hacen ni OLS ni el modelo bayesiano. Solo la formulación bayesiana descarta ese resultado por construcción.

**¿Qué tramos detectaría la furgoneta?** Si se ordenan los tramos por probabilidad de superar el umbral y solo se mide el 10 % con mayor riesgo, la lista bayesiana detectaría el 33,8 % de los tramos que superan el umbral. Con OLS se detectaría el 34,1 %, y con LightGBM, el 33,0 %.

Multiplicar la probabilidad por el tráfico diario cambia el objetivo. La lista bayesiana pasa a cubrir el 33,9 % del sobrecoste anual estimado para los usuarios. OLS cubre el 33,2 % y LightGBM, el 32,4 %. La estimación se basa en la irregularidad medida en 2026 y en la tabla de precios que figura más abajo. El sobrecoste total estimado para esa campaña es de 4,91 millones de euros.

### ¿Cuánto se puede predecir con las mediciones de tramos contiguos?

Los intervalos bayesianos del 80 % abarcan el 82,3 % de las mediciones individuales. ¿Qué pasaría si la furgoneta solo midiera la primera mitad de cada cohorte? En esta comprobación aparte se ordenan los tramos por calzada y punto kilométrico. Las mediciones de la primera mitad sirven para predecir la media del logaritmo del IRI en la segunda.

En las 1.389 cohortes con al menos diez mediciones, los intervalos del 80 % cubren el **76,2 %** de las medias de la segunda mitad. Hay errores en ambos sentidos: el 11,1 % de las medias queda por debajo del intervalo y el 12,7 % por encima. La cobertura baja al **70,7 %** en las 399 cohortes con más de 50 mediciones.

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

## Gastar 50 millones de euros: separar los costes de circulación del pronóstico

Un kilómetro de pavimento irregular cuesta tiempo y dinero a más usuarios cuando la carretera tiene mucho tráfico. La tabla 5 de la guía de la agencia recoge el coste de circulación de los camiones con remolque. Con un IRI de 1,0, el coste es de 1,104 €/km. Con un IRI de 5,0, es de 1,248 €/km. Son valores de referencia de la guía, no gastos observados.

El escenario aplica los precios de la tabla 4, de 19–52 € por metro cuadrado antes de IVA. Los anchos oscilan entre 7 y 9 metros. Se usan 9 metros incluso en los casos en que la clase de carretera más alta podría requerir 10,75 metros por calzada. La guía evalúa los beneficios del primer año. La extensión a cinco años es una decisión de modelado.

El modelo toma la campaña de 2026 como punto de partida común. La furgoneta recogió esas mediciones entre julio y octubre. La evaluación se hace a los 0,5; 1,5; 2,5; 3,5 y 4,5 años desde ese punto de partida, no a mitad de cada año natural.

En cada paso, el cálculo compara el IRI proyectado con el de un pavimento reparado, que se mantiene fijo en el valor que tenía justo después de la reparación. Interpola los costes de la tabla 5 para cada tipo de vehículo y los mantiene constantes fuera del intervalo tabulado. Solo cuentan los ahorros positivos. El caso base aplica el aforo completo de 2025 a cada calzada y no descuenta los ahorros futuros.

Cada regla selecciona tramos por orden de prioridad hasta que añadir el siguiente superaría los **50 millones de euros**. Se comparan órdenes de prioridad, no se busca la mejor combinación.

1.  **Mayor IRI primero:** ordenar los tramos de mayor a menor según su último IRI.
2.  **Primero los tramos críticos:** priorizar los tramos críticos y ordenar por IRI dentro de cada grupo.
3.  **Beneficio estático por euro:** mantener constante el IRI. Ordenar los tramos por el coste evitado a los usuarios en cinco años por cada euro de reparación.
4.  **Beneficio bayesiano por euro:** usar en su lugar el coste evitado esperado según la proyección sin reparaciones.

Código

``` sourceCode
fig = plot_budget_frontier(frontier_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-budget-frontier-output-1.png" class="img-fluid figure-img" alt="Comparación de cuatro reglas de priorización de reparaciones con presupuestos de cero a cien millones de euros." />
<figcaption>Figura 7: En el escenario proyectado, las dos reglas de beneficio por euro dan resultados muy parecidos. Ambas superan a la regla basada solo en la irregularidad.</figcaption>
</figure>

Código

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
<th>Regla de priorización</th>
<th>Renovación del pavimento (km)</th>
<th>AADT medio</th>
<th>Desgaste proyectado</th>
<th>IRI constante</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Mayor IRI primero</td>
<td>317.9</td>
<td>341</td>
<td>€8.80M</td>
<td>€8.56M</td>
</tr>
<tr class="even">
<td>Primero los tramos críticos</td>
<td>317.8</td>
<td>342</td>
<td>€8.81M</td>
<td>€8.57M</td>
</tr>
<tr class="odd">
<td>Beneficio estático por euro</td>
<td>238.9</td>
<td>1,095</td>
<td>€13.21M</td>
<td>€12.68M</td>
</tr>
<tr class="even">
<td>Beneficio proyectado por euro</td>
<td>236.3</td>
<td>1,138</td>
<td>€13.25M</td>
<td>€12.66M</td>
</tr>
</tbody>
</table>
<figcaption>Tabla 3: Coste evitado a los usuarios durante cinco años en dos escenarios. Cada tramo se pondera por su longitud y su tráfico medio diario.</figcaption>
</figure>

Con el desgaste proyectado, la regla estática eleva los beneficios estimados de **8,80 a 13,21 millones de euros** respecto a priorizar los tramos con mayor IRI. Usar las proyecciones tanto para priorizar como para evaluar añade unos **32.000 €**. Si la irregularidad no cambia, la regla estática aventaja a la proyectada en unos **22.500 €**.

La regla ganadora depende del supuesto con que se evalúen las reparaciones. Ninguna comparación muestra que hacer pronósticos mejore el rendimiento real. Los importes representan beneficios brutos para los usuarios durante cinco años, no beneficios netos tras gastar 50 millones de euros.

**¿El aforo corresponde a una calzada o a las dos?** En 822 pares de calzadas coinciden el número de carretera, el intervalo kilométrico y el recuento de vehículos. Si el recuento abarca ambos sentidos, aplicarlo dos veces sobrestima los beneficios.

Repartir el tráfico por igual entre las dos calzadas de cada par reduce los beneficios proyectados. La regla estática da **12,93 millones de euros** y la regla basada en la proyección, **12,96 millones de euros**. Esta comprobación recalcula ambos órdenes de prioridad sin cambiar el desgaste, los umbrales ni los precios de reparación. El supuesto sobre el tráfico influye más en las estimaciones que la elección entre ambas reglas.

## ¿Qué carreteras conviene volver a medir?

En la última medición, **1.091,3 km** ya superaban el umbral de referencia. La proyección señala todos esos kilómetros porque supone que el desgaste es positivo y que no hay reparaciones.

En otros **208,0 km**, la última medición no superaba el umbral, pero la probabilidad de superarlo para 2031 es de al menos el 50 %. La figura los llama kilómetros «silenciosos». La regla del 50 % cuenta la longitud completa de cada tramo señalado. No estima la longitud esperada por encima del umbral.

Código

``` sourceCode
fig = plot_silent_and_van(fc_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-silent-and-van-output-1.png" class="img-fluid figure-img" alt="Kilómetros señalados por clase de carretera y mapa de los lugares propuestos para volver a medir." />
<figcaption>Figura 8: La mayoría de los kilómetros señalados corresponden a carreteras locales. La regla de inspección favorece los tramos con más tráfico y mediciones más antiguas.</figcaption>
</figure>

| Clase de carretera | Red (km) | Señalados para 2031 (km) | Señalados con `b_heavy = 0` (km) | «Silenciosos» (km) |
|----|---:|---:|---:|---:|
| Principal | 1,791.7 | 4.9 | 5.0 | 0.6 |
| Secundaria | 2,325.5 | 112.0 | 113.3 | 17.1 |
| Local | 8,464.9 | 1,182.4 | 1,171.3 | 190.3 |
| **Total** | **12,582.2** | **1,299.3** | **1,289.6** | **208.0** |

Las carreteras locales suman 190,3 de los 208,0 km. Al fijar en cero el coeficiente del tráfico, la distancia total señalada pasa de 1.299,3 a 1.289,6 km. Este análisis de sensibilidad actualiza las desviaciones de las cohortes sin volver a ajustar el modelo. No simula un escenario sin camiones.

Al calcular por separado la distancia silenciosa con las 100 muestras de cada cadena, se obtiene un intervalo de **206,4–209,4 km**. Esa dispersión mide la variación de Monte Carlo, no la incertidumbre sobre el futuro. Los totales se calculan con las longitudes sin redondear.

**La irregularidad superficial no mide la resiliencia estructural.** Una carretera lisa dice poco sobre la capacidad de carga de los puentes o de los cimientos.

¿Dónde ayudaría una nueva medición láser? El mapa usa esta regla de preselección:

\text{van\\priority}\_i = p_i(1 - p_i) \cdot \text{AADT}\_i \cdot L_i \cdot \big(1 + 0.5\\\text{staleness}\_i\big).

Aquí p_i es la probabilidad en el escenario de 2031, L_i es la longitud en kilómetros y \text{staleness}\_i = 2026 - t_i. El factor p_i(1-p_i) alcanza su máximo cuando la probabilidad es del 50 %. La regla favorece los casos inciertos en carreteras transitadas con mediciones antiguas. No estima si una nueva medición cambiaría la decisión de reparar.

## Consideraciones

- **Sesgo de selección:** Una sola instantánea no permite distinguir el envejecimiento, las decisiones de construcción y la renovación selectiva del pavimento. El sesgo puede ir en cualquiera de los dos sentidos. Las distancias proyectadas son estimaciones de escenario, no límites inferiores.
- **Momento de la medición:** Los años de construcción y medición coinciden en 239 tramos. Su IRI mediano es de 1,97, frente a 0,79 a las edades de uno y dos años. El año por sí solo no permite saber si la furgoneta pasó antes o después de renovar el pavimento. El supuesto de asignar medio año de edad importa más en esta parte de la curva, donde la pendiente es pronunciada.
- **Incertidumbre:** La proyección mantiene fija la medición inicial de cada tramo. Incluye la incertidumbre global y la de las cohortes, pero no episodios meteorológicos imprevistos ni nuevos errores de medición. La comprobación por mitades sugiere que los intervalos del modelo pueden ser demasiado estrechos.
- **Validación:** La auditoría de 2026 evalúa datos transversales. Para comprobar el deterioro real hacen falta mediciones repetidas de los mismos tramos y registros de las reparaciones efectuadas entre ellas.
- **Economía:** Ninguno de los dos escenarios de evaluación representa un rendimiento observado. El cálculo omite la agrupación de obras, los desvíos y las reparaciones estructurales. Ponderar por tráfico también puede relegar a las carreteras menos transitadas, aunque quienes viven en la zona no dispongan de una ruta alternativa.

## Conclusiones

Para decidir qué reparar, el cambio más sencillo y útil fue tener en cuenta el tráfico y el coste antes de ordenar las carreteras. Para decidir dónde volver a medir, conviene comprobar si se confirma la diferencia entre las dos carreteras del inicio.

Una segunda medición en Taebla-Kullamaa ayudaría a comprobar la proyección. También ayudaría medir de nuevo Märjamaa-Konuvere, donde el modelo estima poco riesgo. Si solo se miden las carreteras señaladas, será difícil detectar los casos que el modelo pasa por alto.

¿Qué parte del próximo recorrido de la furgoneta conviene dedicar a las carreteras que el modelo considera de bajo riesgo?

## Apéndice: diagnósticos y reproducibilidad

### Diagnósticos de muestreo del ajuste completo

Si falla algún diagnóstico, el proceso se detiene antes de guardar resultados. Comprueba todos los parámetros, incluidos los 2.876 efectos de cohorte, antes de seleccionar un subconjunto de las muestras para predecir.

Código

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
<th>Diagnóstico</th>
<th>Resultado</th>
<th>Criterio</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Divergencias</td>
<td>0</td>
<td>0</td>
</tr>
<tr class="even">
<td>R-hat máximo</td>
<td>1.0042</td>
<td>&lt; 1.01</td>
</tr>
<tr class="odd">
<td>ESS mínimo en la parte central</td>
<td>671</td>
<td>≥ 400</td>
</tr>
<tr class="even">
<td>ESS mínimo en las colas</td>
<td>1049</td>
<td>≥ 400</td>
</tr>
<tr class="odd">
<td>E-BFMI mínimo</td>
<td>0.886</td>
<td>≥ 0.30</td>
</tr>
</tbody>
</table>
<figcaption>Tabla 4: Diagnósticos de muestreo del ajuste completo, no del ajuste del ejemplo ejecutable.</figcaption>
</figure>

### Flujo de trabajo para reproducir el análisis

Use el [código fuente, el entorno y la instantánea de diciembre del artículo](https://github.com/cetagostini/cetagostini.github.io/tree/main/articles/when_old_roads_look_fine). El entorno con versiones fijadas está preparado para macOS en equipos con chip de Apple. Otras plataformas pueden necesitar compilaciones distintas de los paquetes. Empiece en la raíz del repositorio, con el kernel del artículo y el entorno del sitio instalados. Cargue las variables de entorno del sitio antes de renderizar.

**Para reproducir las figuras publicadas**, ejecute el cuaderno con el ajuste completo guardado. El cuaderno compara los hashes de los archivos de entrada y de los resultados con los valores registrados y ejecuta desde cero la demostración reducida. No ejecute `data.py`: ese script reemplaza la instantánea por una nueva descarga.

``` sourceCode
I18N_RENDER_ALL=1 conda run -n cetagostini_site quarto render articles/when_old_roads_look_fine/when_old_roads_look_fine.qmd --execute --no-clean
```

**Para repetir el ajuste completo**, ejecute el siguiente comando en una copia separada del repositorio. El comando reemplaza los resultados guardados, pero no actualiza las cifras que se citan en el texto.

``` sourceCode
conda run -n when_old_roads_look_fine python articles/when_old_roads_look_fine/src/run_pipeline.py
```

Un segundo ajuste con la misma semilla señaló 208,3 kilómetros silenciosos en vez de 208,0. La regla basada en la proyección aportó unos 36.000 € más que la regla estática, en lugar de 32.000 €. Una pequeña variación en las puntuaciones puede hacer que una reparación entre o quede fuera del presupuesto.

### Glosario

- **IRI (Índice de Regularidad Internacional):** Movimiento simulado de la suspensión por unidad de distancia sobre un perfil medido de la calzada, en mm/m.
- **Límite crítico:** Umbral rural de referencia según el tráfico y la clase del tramo.
- **Cohorte:** Tramos de una misma carretera que comparten año de construcción, familia de materiales, campaña de medición, región y clase.
- **Calibración:** La recalibración logística relaciona los resultados observados con los logits de las probabilidades predichas. Los valores ideales son cero para el intercepto y uno para la pendiente.
- **Puntuación de Brier:** Error cuadrático medio de las probabilidades del evento. Cuanto menor sea la puntuación, mejor.
- **Sustitución del tiempo por el espacio:** Estimación de curvas de envejecimiento con una sola instantánea. Se basa en las diferencias entre infraestructuras de distinta edad.

## Referencias

1.  Transpordiamet, [*Eesti teeregister* (Registro de Carreteras de Estonia)](https://andmed.eesti.ee/datasets/eesti-teeregister) y [servicio WFS público](https://teeregister.mnt.ee/290424/wfs?service=WFS&version=1.1.0&request=GetCapabilities).
2.  Transpordiamet, *Kattega teede rekonstrueerimise objektide valimine* (Metodología para seleccionar proyectos de reconstrucción de carreteras pavimentadas, `KT_025_J7_r1`, 20.12.2021): <https://transpordiamet.ee/media/163/download>
3.  Transpordiamet, portal *Teeregister* e informes de estado de las carreteras: <https://www.transpordiamet.ee/en/node/143>
4.  Mangel y Samaniego (1984). *Abraham Wald’s work on aircraft survivability*. Journal of the American Statistical Association, 79(386), 259–267.
5.  Sayers, Gillespie y Paterson (1986). *Guidelines for Conducting and Calibrating Road Roughness Measurements*. Documento técnico n.º 46 del Banco Mundial.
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
