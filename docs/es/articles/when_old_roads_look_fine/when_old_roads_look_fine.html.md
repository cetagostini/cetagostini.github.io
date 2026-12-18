# Cuando las carreteras viejas parecen estar bien: modelado del deterioro vial con PyMC Dims

> Modelo bayesiano jerárquico por tramos de deterioro vial construido con PyMC 6.5 (pymc.dims) y nutpie sobre el Registro Vial abierto de Estonia, auditado en 63,335 segmentos viales no vistos de 2026.

By Carlos Trujillo

Source: https://cetagostini.github.io/es/articles/when_old_roads_look_fine/when_old_roads_look_fine.html

## Introducción

Un registro de mantenimiento vial está lleno de trampas silenciosas. Abre el Registro Vial público de Estonia cualquier mañana y podrás descargar la rugosidad superficial medida por láser de cada tramo de 100 metros de carretera nacional pavimentada. Ordena la tabla por edad del pavimento o por volumen de camiones pesados, y los números brutos te servirán en bandeja dos conclusiones tentadoras: los pavimentos más viejos apenas se vuelven más rugosos, y las autopistas que soportan el transporte de mercancías más pesado son las carreteras más lisas del país.

Ambos patrones son reales en el archivo, y ambos son falsos como física. Los corredores pesados parecen lisos porque el Estado los construye con capas más resistentes y los reasfalta pronto. Las superficies de treinta años que siguen en pie en el registro parecen tranquilas porque los tramos de desgaste rápido fueron repavimentados hace años y volvieron a entrar en la tabla con edad cero. La instantánea registra cómo gestiona Estonia su red, junto con el deterioro físico que logró sobrevivir el tiempo suficiente como para ser medido.

Eso crea un quebradero de cabeza práctico para quien gestiona un presupuesto fijo de reparación. Dos secciones de carretera pueden mostrar casi la misma lectura de rugosidad en el archivo actual y encontrarse en trayectorias muy distintas: una medida este verano tras ocho años tranquilos en un tramo secundario, la otra medida un año antes en un tramo local más joven que se volvió rugoso rápidamente. Una ordenación estática por rugosidad las trata como idénticas.

En este artículo construyo un modelo bayesiano jerárquico de deterioro sobre el Registro Vial público y vivo de Estonia usando **PyMC 6.5** y su API consciente de las dimensiones **`pymc.dims`**, muestreado con **`nutpie`**. El flujo descarga seis capas WFS en vivo y la metodología oficial de reconstrucción de Transpordiamet, obliga a que las tasas de desgaste sean estrictamente positivas, pone a prueba con honestidad la generalización transversal en **63,335 segmentos no vistos de la campaña de medición de 2026**, proyecta toda la red de 126,933 segmentos hasta **2031** y comprueba qué compra un presupuesto de reparación de €50 millones una vez separadas con claridad la economía del tráfico y el pronóstico de deterioro.

*(Todo lo que sigue es un prototipo exploratorio construido a partir de una única instantánea pública del registro descargada en diciembre de 2026. Su alcance y límites se recogen en [Consideraciones](#considerations).)*

## Resumen rápido

Este artículo recorre cinco pasos desde los geodatos públicos hasta el análisis de decisiones:

- **Tabla nacional de activos:** Cruzar seis capas WFS abiertas del Registro Vial de Estonia produce **126,933** segmentos pavimentados modelados de 100 m (**12,582 km**), con una cobertura del 100% de rugosidad (IRI), familia de pavimento, año de construcción, volumen de tráfico (AADT), historial de levantamiento por helada, región y clase de carretera.
- **Por qué fallan los ajustes ingenuos:** Las instantáneas transversales confunden el envejecimiento del pavimento con la política de mantenimiento y la supervivencia, lo que lleva a modelos flexibles basados en árboles a predecir que un tercio de la red se vuelve más lisa al envejecer cinco años.
- **Estructura consciente de las dimensiones en `pymc.dims`:** Modelar el desgaste a lo largo de cinco dimensiones con nombre (`family`, `region`, `road_class`, `stretch`, `segment`) con una jerarquía centrada por tramo constructivo resuelve la no identificabilidad por segmento individual y muestrea 63,598 segmentos de entrenamiento en menos de 50 segundos (`0` divergencias, `max R-hat = 1.005`).
- **Separación honesta de las afirmaciones:** Una auditoría fuera de muestra sobre la campaña no vista de **2026** evalúa la detección de rugosidad basada en covariables y la calibración (`slope = 1.04` frente a `0.68` de OLS y `0.65` de LightGBM). Esa auditoría comprueba la generalización transversal; no pone a prueba directamente las proyecciones multianuales a 2031 ni la regla de cartera de €50M.
- **Qué añade el modelo:** Con un presupuesto de €50M, pasar de ordenar solo por rugosidad a ordenar por beneficio por euro ponderado por tráfico genera la mayor parte de la ganancia económica (de €8.8M a €13.16M en coste evitado a 5 años para los usuarios). Las aportaciones diferenciales del modelo bayesiano son detectar **184.6 km de carreteras de riesgo silencioso** aceptables en el registro actual (el 92% de ellas carreteras nacionales locales), desplazar el capital marginal hacia tramos de desgaste más rápido y ofrecer probabilidades calibradas para dirigir la furgoneta de inspección el próximo verano.

## Qué publica Estonia sobre sus carreteras

Pocas agencias nacionales de transporte publican el estado de sus activos a una resolución de 100 metros mediante un servicio cartográfico abierto \[1\]. A través del WFS público de Transpordiamet (`teeregister.mnt.ee/290424/wfs`), cualquiera puede consultar seis capas y cruzarlas mediante el sistema nacional de direcciones viales (número de carretera, calzada e intervalo kilométrico):

1.  **`ms:n_tasas`** — Índice Internacional de Rugosidad (IRI, en mm/m) medido por láser para cada sección pavimentada nacional de 100 m, además de la fecha de medición y la geometría EPSG:3301 \[5\].
2.  **`ms:n_kate`** — material de la superficie y año de construcción (`kataasta`).
3.  **`ms:n_liiklussagedus`** — tráfico medio diario anual (AADT) desglosado en turismos y furgonetas (`SAPA`), camiones rígidos y autobuses (`VAAB`) y camiones pesados con remolque (`AR`).
4.  **`ms:n_kulmakerked`** — intervalos cartografiados con daños por levantamiento por helada.
5.  **`ms:n_mnta_haldus`** — región de gestión (`Ida-Eesti`, `Lääne-Eesti`, `Lõuna-Eesti`, `Põhja-Eesti`).
6.  **`ms:n_liigitus`** — clase oficial de carretera nacional (`main`, `secondary`, `local`).

Los límites oficiales de advertencia, los límites críticos, los precios unitarios de reasfaltado (€/m², sin IVA) y los baremos de costes de usuario (€/vehículo-km según IRI) proceden directamente de la metodología de reconstrucción `KT_025_J7_r1` de Transpordiamet \[2\]. Para carreteras interurbanas, los grupos de mantenimiento `C1` a `C4` fijan límites críticos de rugosidad desde `3.0 mm/m` en corredores principales concurridos hasta `4.5 mm/m` en carreteras locales tranquilas. Cruzar el límite crítico implica que conviene planificar la actuación.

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

Cada recuento cuadra con exactitud antes de empezar a modelar. La descarga WFS bruta contiene **126,936** segmentos; al excluir tres segmentos históricos de adoquín (`munakivitee`) quedan **126,933** segmentos pavimentados (**12,582.1 km**), sin ningún valor faltante en las covariables.

| Métrica | Valor |
|----|---:|
| Segmentos nacionales pavimentados modelados (100 m) | 126,933 (3 de adoquín excluidos) |
| Longitud de red modelada | 12,582.1 km |
| Cobertura de covariables (pavimento, edad, tráfico, región, clase) | 100.0% |
| Campañas de medición: 2023 / 2024 / 2025 (partición de entrenamiento) | 429 / 439 / 62,730 (total 63,598) |
| Campaña de medición: 2026 (auditoría reservada no vista) | 63,335 |
| Por encima del límite crítico oficial de IRI en la medición | 8.91% (8.60% en ≤2025; 9.23% en 2026) |

Código

``` sourceCode
fig = plot_network_map(df)
plt.show()
```

    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.
    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-network-map-output-2.png" class="img-fluid figure-img" />
<figcaption>Figura 1: Red nacional pavimentada de Estonia (126,933 segmentos, 12,582 km), trazada directamente a partir de los puntos medios de los segmentos WFS y coloreada según el IRI medido dividido por el límite crítico oficial de cada segmento.</figcaption>
</figure>

Un detalle permanece invisible en un mapa estático: la cadencia de medición. Las furgonetas láser de Transpordiamet cubren aproximadamente la mitad de la red nacional cada verano. La mitad de las lecturas en la instantánea de diciembre de 2026 proceden del verano de 2026, y la otra mitad de 2025 (con 868 segmentos fechados todavía en 2023 o 2024). Un registro vial es siempre un mosaico de veranos de medición distintos, y el asfalto sigue envejeciendo cuando la furgoneta se marcha.

## Por qué las carreteras viejas parecen estar bien en el registro

Supongamos que inspeccionamos los 63,598 segmentos de entrenamiento (campañas `<= 2025`) de la forma habitual: graficando la rugosidad frente a la edad del pavimento por material y la rugosidad frente al tráfico de vehículos pesados.

Código

``` sourceCode
fig = plot_naive_paradox(train)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-naive-paradox-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 2: Dos patrones engañosos en el registro estático. Izquierda: la mediana del IRI medido por edad del pavimento se aplana a lo largo de décadas en superficies gestionadas. Derecha: los deciles con mayor tráfico son las carreteras más lisas de Estonia.</figcaption>
</figure>

Durante la Segunda Guerra Mundial, Abraham Wald examinó los mapas de impactos de bala en los aviones que regresaban y señaló que los analistas estaban estudiando a los supervivientes \[4\]. La tabla vial de Estonia tiene la misma geometría de selección. Una sección que se deteriora deprisa se fresa y se reasfalta, volviendo a entrar en el archivo con edad cero y rugosidad nueva cercana a `0.8 mm/m`. Un pavimento que sobrevive treinta años sin reasfaltarse pertenece desproporcionadamente a terrenos benignos, cargas más ligeras o estándares locales más permisivos. Mientras tanto, los corredores de carga más transitados se construyen con bases estructurales más profundas y asfalto mástico pétreo (`killustikmastiksasfalt`), y se reparan antes de que la rugosidad se dispare.

Cualquier regresión sin restricciones o modelo de árboles potenciados entrenado directamente sobre esta instantánea absorbe esa política de gestión como si fuera desgaste físico. Pregúntale qué ocurre si un tramo se queda sin mantenimiento durante cinco años más, y un modelo de árboles predice tranquilamente que muchas carreteras se alisan por sí solas. Unos aprendices más flexibles no curan un problema estructural de identificación; el propio modelo debe codificar lo que el archivo estático oculta.

## Un modelo de desgaste consciente de las dimensiones en `pymc.dims`

Tres hechos del dominio acotan el espacio de trayectorias plausibles antes de que MCMC extraiga una sola muestra:

1.  **Los pavimentos no se curan sin reparación.** Las tasas de desgaste deben ser estrictamente positivas.
2.  **Los materiales parten de niveles base distintos.** El asfalto mástico pétreo y el hormigón asfáltico denso se extienden cerca de `0.8 mm/m`, mientras que las mezclas estabilizadas con betún y la grava con tratamiento superficial ya arrancan más rugosas.
3.  **Las carreteras se construyen por tramos, no como cubos aislados de 100 metros.** Los segmentos adyacentes de 100 m pavimentados el mismo año en la misma carretera comparten explanada, lote de mezcla y drenaje.

Ese tercer punto resuelve una trampa estadística sutil. Los primeros prototipos colocaban un efecto aleatorio latente \eta_i en cada segmento individual de 100 m (N = 1 observación por parámetro latente). Con una sola medición por segmento, el \eta_i por segmento compite directamente con el ruido observacional \sigma\_{f(i)}, generando crestas bimodales y un mezclado lento en MCMC. Agrupar los segmentos por **tramo constructivo** (número de carretera \times año de construcción \times familia de pavimento \times campaña de medición: **2,844 tramos** en entrenamiento y **5,242** en toda la red, con una mediana de **11 segmentos por tramo**) separa limpiamente la variación de rugosidad intratramo (\sigma\_{f}) del temperamento entre tramos (s\_\eta).

Para cada tramo constructivo g con familia f_g, región r_g, clase de carretera c_g, edad a_g y recuento logarítmico estandarizado de vehículos pesados h_g:

\text{wear}\_{10,g} = \exp\\\big(r_0 + r\_{\text{fam}}\[f_g\] + u\_{\text{reg}}\[r_g\] + u\_{\text{cls}}\[c_g\] + \beta\_{\text{heavy}}\\ h_g\big)

\mu_g = \log\\\Big(\text{iri0}\[f_g\] + \text{wear}\_{10,g} \cdot \left(\frac{a_g}{10}\right)^{\gamma}\Big)

\theta_g \sim \mathcal{N}(\mu_g,\\ s\_\eta), \qquad \log(\text{IRI}\_i) \sim \mathcal{N}\\\big(\theta\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i,\\ \sigma\[f_i\]\big)

Dos decisiones de parametrización hacen que NUTS vuele aquí:

- **El escalado de la edad a 10 años (`age / 10`)** centra \log(a_g / 10) cerca de cero, rompiendo la fuerte colinealidad entre el log-desgaste base r_0 y el exponente potencial \gamma.
- **Las medias de tramo centradas (`theta_stretch ~ Normal(mu_stretch, s_eta)`)** aprovechan que cada tramo agrupa ~11–22 segmentos en promedio. Las 63,598 lecturas de segmento fijan directamente `theta_stretch`, dejando ortogonales y rápidos de muestrear a los parámetros globales (`iri0`, `r0`, `u_cls`, `b_heavy`, `gamma`).

Escribir este modelo en **`pymc.dims` de PyMC 6.5** (`import pymc.dims as pmd`) hace explícitos los cinco ejes estructurales (`family`, `region`, `road_class`, `stretch` y `segment`), de modo que las restricciones de suma cero (`core_dims`) y la indexación entre niveles se autodocumentan sin manipulaciones manuales de dimensiones.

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

En la partición completa de entrenamiento de **63,598 segmentos** (`2,000` muestras \times `4` cadenas, `1,500` pasos de ajuste), `nutpie` finaliza en **46.8 segundos** con **0 divergencias**, **`max R-hat = 1.005`** y **`min bulk ESS = 558`** en todos los parámetros globales.

### Lo que 63,598 segmentos de entrenamiento enseñaron a la posterior

A continuación se presenta cada parámetro global del ajuste completo de entrenamiento, incluyendo el levantamiento por helada, las cinco familias de pavimento, las cuatro regiones de gestión y las tres clases de carretera.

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
<th>Parámetro</th>
<th>Media</th>
<th>DE</th>
<th>ESS (cuerpo)</th>
<th>R-hat</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>IRI base nuevo: asfalto mástico pétreo (SMA)</td>
<td>0.802</td>
<td>0.067</td>
<td>1,322</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>IRI base nuevo: hormigón asfáltico</td>
<td>0.779</td>
<td>0.062</td>
<td>629</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>IRI base nuevo: mezcla estabilizada</td>
<td>1.285</td>
<td>0.119</td>
<td>1,196</td>
<td>1.005</td>
</tr>
<tr class="even">
<td>IRI base nuevo: hormigón de esquisto*</td>
<td>1.139</td>
<td>0.322</td>
<td>2,699</td>
<td>1.001</td>
</tr>
<tr class="odd">
<td>IRI base nuevo: grava con tratamiento superficial</td>
<td>1.097</td>
<td>0.174</td>
<td>1,529</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Log-desgaste por clase: corredores principales</td>
<td>-0.849</td>
<td>0.150</td>
<td>576</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Log-desgaste por clase: carreteras secundarias</td>
<td>+0.156</td>
<td>0.071</td>
<td>761</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>Log-desgaste por clase: carreteras nacionales locales</td>
<td>+0.693</td>
<td>0.087</td>
<td>579</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Log-desgaste regional: Ida-Eesti (Este)</td>
<td>-0.033</td>
<td>0.023</td>
<td>11,979</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Log-desgaste regional: Lääne-Eesti (Oeste)</td>
<td>+0.009</td>
<td>0.017</td>
<td>12,818</td>
<td>1.001</td>
</tr>
<tr class="odd">
<td>Log-desgaste regional: Lõuna-Eesti (Sur)</td>
<td>+0.064</td>
<td>0.019</td>
<td>8,982</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Log-desgaste regional: Põhja-Eesti (Norte)</td>
<td>-0.040</td>
<td>0.021</td>
<td>11,622</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Log-desgaste por tráfico pesado (por DE de log AADT pesado)</td>
<td>-0.249</td>
<td>0.018</td>
<td>2,807</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Desplazamiento por levantamiento por helada en log-IRI (+1 si marcado)</td>
<td>+0.060</td>
<td>0.008</td>
<td>9,370</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Exponente de la curva de edad (gamma)</td>
<td>0.397</td>
<td>0.024</td>
<td>833</td>
<td>1.003</td>
</tr>
<tr class="even">
<td>Dispersión del temperamento entre tramos (s_eta)</td>
<td>0.318</td>
<td>0.005</td>
<td>9,427</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>DE de log-IRI intratramo (hormigón asfáltico)</td>
<td>0.277</td>
<td>0.001</td>
<td>17,605</td>
<td>1.001</td>
</tr>
</tbody>
</table>
<figcaption>Tabla 1: Resumen posterior de los parámetros globales ajustados sobre los 63,598 segmentos de entrenamiento (campañas &lt;= 2025, 2,000 muestras x 4 cadenas mediante nutpie).</figcaption>
</figure>

*\*El hormigón histórico de ceniza de esquisto bituminoso de época soviética en Estonia (`põlevkivituhkbetoon`) no tiene ningún segmento con menos de 20 años en el registro, lo que explica su mayor incertidumbre en el nivel base (`SD = 0.32`).*

Código

``` sourceCode
fig = plot_prior_vs_posterior(draws)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-prior-vs-posterior-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 3: Prior frente a posterior en los parámetros donde los datos y la física discrepan (tráfico pesado y curvatura de la edad), junto con la jerarquía confirmada por clase de carretera y el efecto positivo del levantamiento por helada.</figcaption>
</figure>

Cuatro hallazgos destacan de inmediato:

- **La clase de carretera domina sobre las diferencias regionales.** En cuanto `road_class` entra explícitamente, las carreteras nacionales locales (`u_cls = +0.69`) acumulan rugosidad aproximadamente **4.7 veces más rápido** que los corredores principales (`u_cls = -0.85`), a igualdad de material de pavimento, edad y tráfico. Las diferencias regionales se estrechan notablemente (`Lõuna-Eesti` la más alta con `+0.065`, `Põhja-Eesti` la más baja con `-0.040`).
- **Dos priors perdieron la discusión contra los datos, abiertamente.** Colocamos una prior suavemente positiva sobre el tráfico pesado (`Normal(+0.2, 0.3)`), reflejando la física de las cargas por eje; 63,598 segmentos empujaron `b_heavy` a **`-0.249`**. Centramos el exponente de edad `gamma` en un desgaste lineal (`1.0`); la supervivencia lo aplanó hasta **`0.397`**. Ambas cifras miden la política activa de mantenimiento de Estonia dentro de la instantánea. Mantener `wear_10` estrictamente positivo garantiza que, incluso con `b_heavy < 0`, el modelo nunca prediga que el abandono cura una carretera, y un `gamma` aplanado convierte nuestras proyecciones futuras de desgaste en cotas inferiores conservadoras.
- **El levantamiento por helada es claramente positivo.** Los segmentos que intersecan la capa de levantamiento por helada de Transpordiamet se sitúan **`+0.060`** más arriba en la escala log-IRI (alrededor de un **+6.2%** más rugosos, `ESS = 9,370`, `R-hat = 1.00`).
- **El temperamento entre tramos se separa del ruido por segmento.** La dispersión entre tramos `s_eta = 0.318` (`ESS = 9,427`) y el ruido intratramo `sigma = 0.255–0.277` (`ESS > 17,000`) convergen con limpieza y sin ninguna patología de cresta.

## Dos carreteras, un mismo número, probabilidades distintas

¿Cómo convertimos un ajuste transversal en una proyección de rugosidad hacia **2031** (cinco años después de la instantánea de 2026)? Como \log(\text{IRI}\_i) es gaussiana dada la log-rugosidad del tramo \theta_g, el residuo de temperamento de cada tramo constructivo \eta_g = \theta_g - \mu_g tiene una **posterior Normal conjugada en forma cerrada exacta** dados todos los segmentos de 100 m observados \\y_i\\\_{i \in g} en ese tramo:

v_g = \left(\frac{1}{s\_\eta^2} + \sum\_{i \in g}\frac{1}{\sigma\_{f(i)}^2}\right)^{-1}, \qquad m_g = v_g \sum\_{i \in g}\frac{y_i - \mu\_{\text{det},i}}{\sigma\_{f(i)}^2}, \qquad \eta_g \mid \mathbf{y}\_g \sim \mathcal{N}(m_g, v_g).

Condicionar en todo el tramo filtra los fallos aislados del láser en segmentos individuales al tiempo que detecta tramos que se desgastaron inusualmente rápido para su edad y clase. Para cualquier año objetivo t posterior al año de medición t_i, anclamos cada segmento en su rugosidad medida \text{IRI}\_i y sumamos un desgaste incremental estrictamente positivo:

\text{IRI}\_i(t) = \text{IRI}\_i + \exp\\\big(\eta\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i\big)\\\text{wear}\_{10,i} \left\[\left(\frac{a_i + (t - t_i)}{10}\right)^{\gamma} - \left(\frac{a_i}{10}\right)^{\gamma}\right\].

Observa qué revela esa ecuación en dos segmentos reales de hormigón asfáltico locales del grupo de mantenimiento `C3` (límite crítico oficial `3.8 mm/m`), con una rugosidad casi idéntica en el registro actual (`3.16` frente a `3.17 mm/m`) y un tráfico diario comparable (`709` frente a `640` vehículos/día):

Código

``` sourceCode
fig = plot_twin_roads(fc_df, draws, enc, oid_a=15029570, oid_b=13657627)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-twin-roads-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 4: Dos segmentos reales de hormigón asfáltico locales del Grupo C3 con una rugosidad prácticamente idéntica en el registro (3.16 frente a 3.17 mm/m). La edad, el historial del tramo y la fecha de medición generan trayectorias divergentes hacia 2031; la posterior expresa esa diferencia como un 6% frente a un 85% de probabilidad de superar 3.8 mm/m.</figcaption>
</figure>

| Segmento | Carretera | Familia y clase | IRI del registro | Año de medición | Edad | Longitud del tramo | Vehículos/día | Intervalo del 80% (2031) | P(\> 3.8 para 2031) |
|----|----|----|---:|---:|---:|---:|---:|----|---:|
| A | `20170 Märjamaa-Konuvere tee` | Hormigón asfáltico (local) | 3.16 | 2026 | 8 años | 3 segs. | 709 | 3.59–3.77 | **6%** |
| B | `16136 Taebla-Kullamaa tee` | Hormigón asfáltico (local) | 3.17 | 2025 | 5 años | 9 segs. | 640 | 3.78–3.96 | **85%** |

El mérito corresponde al mecanismo correcto. La distribución posterior no *crea* la brecha entre estas dos carreteras, ni decide por sí sola que una brigada de asfaltado deba salir mañana hacia Taebla-Kullamaa. Tres hechos físicos presentes en el registro crean la diferencia: el Segmento B alcanzó `3.17` en solo cinco años dentro de un tramo de nueve segmentos que resulta rugoso para su edad, y su lectura láser ya tiene un año más de antigüedad (seis años de desgaste hasta 2031 en lugar de cinco). El modelo traduce esos hechos en una probabilidad del **6% frente al 85%** de superar el umbral crítico. Si una brigada acude a una carretera u otra sigue dependiendo del coste de reparación y del valor del tráfico, que llegan a continuación.

En el conjunto de la red modelada, **1,275.9 km** presentan al menos un 50% de probabilidad de situarse por encima de su límite crítico en 2031. De ese total, **184.6 km** siguen pareciendo aceptables en el registro actual. Esos 184.6 kilómetros silenciosos son invisibles para cualquier regla que espere a que una carretera cruce su umbral antes de señalarla.

## Auditoría sobre 63,335 carreteras no vistas de 2026

Antes de confiar en ninguna probabilidad, comprobemos lo que podemos probar directamente. El modelo anterior se ajustó estrictamente con segmentos medidos en **2025 o antes** (`63,598` segmentos). Ninguna medición de rugosidad de la **campaña de 2026** (`63,335` segmentos) tocó el entrenamiento.

Conviene ser precisos sobre qué pone a prueba este conjunto reservado de 2026 y qué **no** pone a prueba:

- **Qué pone a prueba:** Dadas únicamente las covariables (familia de pavimento, edad, región, clase de carretera, tráfico pesado e indicador de helada, **sin** observar la rugosidad de 2026 ni actualizar el temperamento del tramo \eta_g), ¿qué tal predice cada modelo la rugosidad, construye intervalos de incertidumbre del 80%, calibra las probabilidades de umbral y ordena carreteras no vistas para su inspección?
- **Qué no pone a prueba:** **No** valida las probabilidades longitudinales a cinco años para 2031 anteriores (carecemos de mediciones repetidas multianuales de los mismos segmentos de 100 m en la instantánea WFS pública), ni tampoco valida la ordenación de cartera de beneficio por euro de €50M que sigue.

Dos líneas base estándar se someten exactamente al mismo examen de 2026 con exactamente las mismas variables: una regresión **OLS** log-lineal (con desviaciones estándar residuales por familia) y una batería de **LightGBM** dotada de todas las ventajas prácticas (un regresor L1 dedicado para la mediana, regresores separados de cuantiles 10 y 90 para los intervalos del 80% y un clasificador binario dedicado al que se le proporciona el límite crítico oficial `iri_crit`).

### Coherencia frente a precisión en una carretera reservada

Antes del cuadro completo sobre 63,335 segmentos, examinemos un único segmento reservado de 2026 (`22252 Lohkva-Kabina-Vanamõisa tee`, mezcla estabilizada local, 41 años, límite crítico `3.8`, IRI medido en 2026 de `3.82`).

Código

``` sourceCode
fig = plot_dot_vs_shape(audit_df, draws, enc, oid=15066018)
plt.show()
```

    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-dot-vs-shape-output-2.png" class="img-fluid figure-img" />
<figcaption>Figura 5: Una carretera no vista de 2026 (22252 Lohkva-Kabina-Vanamõisa tee, límite crítico 3.8, valor real 3.82). El modelo del percentil 90 de LightGBM alcanza 4.13 (por encima de 3.8), mientras que su clasificador binario independiente afirma solo un 6.3% de probabilidad de superar 3.8. La posterior bayesiana genera todos los resúmenes a partir de una única distribución conjunta.</figcaption>
</figure>

Mira con atención qué demuestra esta imagen y qué no. Los tres métodos aterrizan cerca de la misma mediana (`2.88` a `2.98 mm/m`), así que este ejemplo demuestra **coherencia interna**, no mayor precisión puntual. El modelo del percentil 90 de LightGBM coloca el extremo superior de su intervalo del 80% en **`4.13 mm/m`** (muy por encima de `3.8`, lo que matemáticamente exige una probabilidad de cola superior al 10% por encima de `3.8`), y sin embargo su clasificador independiente devuelve un **`6.3%`**. Coser modelos separados para estimaciones puntuales, cuantiles y probabilidades de umbral permite que esos modelos se contradigan entre sí. En el modelo bayesiano, la mediana (`2.91`), el rango del 80% y la probabilidad de umbral (`28.5%`) se leen todos de una misma densidad predictiva simulada, por lo que no pueden discrepar.

### Cuadro de resultados completo de la evaluación de 2026

A lo largo de los **63,335** segmentos no vistos de 2026, los tres pronosticadores se separan siguiendo líneas muy claras:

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
<th>Pronosticador</th>
<th>MAE (IRI)</th>
<th>Cobertura del 80%</th>
<th>Brier (crít.)</th>
<th>Pend. calib.</th>
<th>Curación a 5 años</th>
<th>Captura crít. top-10%</th>
<th>Coste top-10% (P × tráfico)</th>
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
<td>Bayesiano (pymc.dims)</td>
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
<figcaption>Tabla 2: Auditoría fuera de muestra de 2026 en 63,335 segmentos no vistos (solo covariables). La «curación» contrafactual a 5 años mide la proporción de segmentos para los que el modelo predice menor rugosidad cuando la edad aumenta en 5 años.</figcaption>
</figure>

Código

``` sourceCode
fig = plot_2026_audit(audit_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-2026-audit-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 6: Auditoría sobre la campaña reservada de 2026 (63,335 segmentos). Izquierda: curvas de fiabilidad frente a la diagonal ideal. El modelo bayesiano jerárquico por tramos mantiene una pendiente de calibración cercana a la unidad (1.04 frente a 0.68 de OLS y 0.65 de LightGBM) sin aplanarse en la cola superior, aunque su intercepto se sitúa ligeramente por encima porque los tramos ponderados por igual promedian una mayor rugosidad que las autopistas ponderadas por segmento. Derecha: proporción del sobrecoste medido en 2026 para los usuarios de la vía capturada al inspeccionar según P(crítico) × AADT.</figcaption>
</figure>

Leamos el cuadro de resultados con honestidad, con sus luces y sombras:

1.  **La pendiente de calibración es donde la jerarquía rinde fruto de inmediato.** OLS (`slope = 0.68`) y LightGBM (`slope = 0.65`) se aplanan en la cola superior porque tratan 63,598 segmentos correlacionados de 100 m repartidos en 2,844 tramos como observaciones independientes. Nuestro modelo jerárquico por tramos sabe que los tramos no vistos arrastran una dispersión entre tramos `s_eta = 0.32`, mantiene una pendiente de calibración logística cercana a la unidad (**`1.04`**) y conserva una cobertura empírica del **`82.0%`** en sus intervalos del 80% (frente al **`69.8%`** de LightGBM). Su curva queda ligeramente por debajo de la diagonal en nivel porque los tramos ponderados por igual son más rugosos en promedio que los tramos largos de autopista.
2.  **El MAE y el Brier por segmento muestran un compromiso real.** OLS logra un MAE por segmento ligeramente menor (`0.651` frente a `0.712`) y mejor Brier (`0.0768` frente a `0.0806`; diferencia pareada `+0.0038 ± 0.0003`), mientras que el modelo bayesiano supera ligeramente a LightGBM en Brier (`-0.0006 ± 0.0003`), detección de segmentos críticos (`30.8%` frente a `28.1%`) y ambas ordenaciones de captura de costes. ¿Por qué OLS supera ligeramente al modelo bayesiano en el MAE bruto por segmento? Porque nuestra jerarquía por tramos pondera por igual cada uno de los 2,844 tramos al estimar los efectos globales, mientras que los tramos largos y lisos de autopista contienen muchos más segmentos de 100 m que los tramos cortos y rugosos locales. OLS pondera por igual cada fila de 100 m, lo que favorece el MAE ponderado por segmento a costa de probabilidades con exceso de confianza.
3.  **El envejecimiento contrafactual separa claramente los modelos.** Al sumar cinco años a la edad de cada segmento de 2026 manteniendo fijas el resto de covariables, **LightGBM predice que el 33.3% de la red se vuelve más lisa** (`delta_5yr < 0`), reproduciendo fielmente el sesgo de supervivencia de la instantánea de entrenamiento. Tanto OLS log-lineal como nuestro modelo bayesiano predicen **0.0% de curación**, pero el modelo bayesiano permite relojes de desgaste específicos por tramo en lugar de una única pendiente log-lineal global.
4.  **La ordenación para inspección resiste el contacto con los costes medidos de 2026.** Con un presupuesto de inspección del 10% ordenado por `P(critical) × traffic` y evaluado estrictamente frente al sobrecoste medido en 2026 para los usuarios de la vía (usando la Tabla 5 oficial de Transpordiamet), la lista bayesiana captura el **30.0%** del sobrecoste de la campaña (frente al **26.0%** de LightGBM, el **31.8%** de OLS y el **10.0%** de una ronda aleatoria). Incluso ordenando solo por `P(critical)` sin ponderar, captura el **23.9%** del sobrecoste medido para usuarios y el **30.8%** de los segmentos verdaderamente críticos.

## Gastar €50 millones: separar la economía del tráfico del pronóstico

Pasar de auditar la rugosidad de hoy a gastar un presupuesto de reparación a cinco años introduce una regla de decisión distinta. Bajo `KT_025_J7_r1`, los precios de reasfaltado escalan según la clase de tráfico desde **€19/m²** (`7 m` de anchura, firme ligero) en carreteras con menos de 500 vehículos/día hasta **€52/m²** (`9 m` de anchura, SMA) por encima de 6,000 vehículos/día. El pavimento rugoso encarece el combustible, los neumáticos, el mantenimiento y el tiempo de viaje de cada vehículo; la Tabla 5 de Transpordiamet valora un camión pesado con remolque (`AR`) en **€1.248/km** con IRI 5.0 frente a **€1.104/km** con IRI 1.0 (**+13.1%** por kilómetro).

Para aislar lo que aporta el modelo bayesiano de deterioro y evitar confundir la inferencia bayesiana con una aritmética elemental de coste-beneficio, comparamos **cuatro** formas de gastar los mismos **€50 millones**:

1.  **Los peores primero (IRI del registro):** ordenar según la rugosidad medida en el registro.
2.  **Primero los que superan el umbral:** priorizar los segmentos que ya rebasan su límite crítico, empezando por los más rugosos.
3.  **Beneficio estático / EUR (IRI del registro × tráfico):** ordenar por coste evitado a 5 años para los usuarios por euro de reparación suponiendo que la rugosidad actual del registro queda congelada. Esta línea base emplea economía del tráfico *sin* ningún modelo de deterioro.
4.  **Beneficio bayesiano / EUR (posterior 2026–2031):** ordenar por coste evitado esperado a 5 años para los usuarios por euro de reparación, promediado sobre el abanico posterior anclado 2026–2031 de cada segmento.

Código

``` sourceCode
fig = plot_budget_frontier(frontier_df)
plt.show()
```

    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-budget-frontier-output-2.png" class="img-fluid figure-img" />
<figcaption>Figura 7: Coste evitado esperado a 5 años para los usuarios de la vía en presupuestos de reparación de hasta €100M bajo cuatro ordenaciones (precios y tabla de costes de usuario de KT_025_J7_r1). Incluir la línea base estática de beneficio por euro revela que valorar el tráfico explica la mayor parte de la ganancia frente a ordenar de peor a mejor.</figcaption>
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
<th>Regla de ordenación</th>
<th>km reasfaltados</th>
<th>AADT medio</th>
<th>Beneficio a 5 años (posterior)</th>
<th>Beneficio a 5 años (chequeo estático)</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Los peores primero (IRI del registro)</td>
<td>317.9</td>
<td>341</td>
<td>€8.78M</td>
<td>€8.56M</td>
</tr>
<tr class="even">
<td>Primero umbral (por encima del crítico, más rugosos)</td>
<td>317.8</td>
<td>342</td>
<td>€8.78M</td>
<td>€8.57M</td>
</tr>
<tr class="odd">
<td>Beneficio estático / EUR (IRI del registro x tráfico)</td>
<td>238.9</td>
<td>1,095</td>
<td>€13.16M</td>
<td>€12.68M</td>
</tr>
<tr class="even">
<td>Beneficio bayesiano / EUR (posterior 2026-2031)</td>
<td>237.2</td>
<td>1,130</td>
<td>€13.20M</td>
<td>€12.67M</td>
</tr>
</tbody>
</table>
<figcaption>Tabla 3: Lo que compran €50 millones bajo cuatro ordenaciones, evaluado tanto con la posterior 2026–2031 como (como comprobación no circular) con los costes de usuario del IRI plano del registro.</figcaption>
</figure>

Añadir la línea base estática de beneficio por euro mantiene honesta la conclusión:

- **La mayor parte del salto económico proviene de valorar el tráfico, no de MCMC.** Pasar de ordenar solo por rugosidad (`317.9 km` con una media de `341` vehículos/día, **€8.78M** en costes evitados) al beneficio estático por euro (`238.9 km` con una media de `1,095` vehículos/día, **€13.16M**) captura casi toda la ganancia titular. Cualquier análisis que compare una puntuación bayesiana ponderada por tráfico únicamente con la rugosidad sin ponderar del registro atribuiría erróneamente el peso del tráfico al modelado bayesiano.
- **Lo que añade encima el modelo bayesiano es concreto y focalizado.** Evaluado con la posterior 2026–2031, la ordenación bayesiana avanza hasta **€13.20M** (`237.2 km`, elevando el tráfico medio diario hasta **`1,130`** vehículos/día) al adelantar tramos más jóvenes y de desgaste más rápido que aún no han alcanzado su pico en el registro actual. Evaluada con el IRI plano estático (la comprobación no circular), queda prácticamente empatada con el óptimo estático (`€12.67M` frente a `€12.68M`), lo que significa que priorizar mirando hacia delante apenas sacrifica retorno inmediato.

## Dónde están los kilómetros silenciosos y adónde enviar la furgoneta de inspección

La contribución más nítida del modelo a escala de red consiste en sacar a la luz los **184.6 km de riesgo silencioso**: segmentos que hoy están por debajo de su límite crítico oficial en el registro pero presentan al menos un 50% de probabilidad posterior de cruzarlo antes de 2031.

Código

``` sourceCode
fig = plot_silent_and_van(fc_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-silent-and-van-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 8: Izquierda: desglose exacto de los 184.6 kilómetros de riesgo silencioso (aceptables hoy, riesgo ≥50% para 2031) por clase de carretera nacional. Derecha: puntuación de prioridad de la furgoneta de inspección que resalta segmentos fronterizos, con mayor tráfico y mediciones más antiguas, donde un nuevo barrido láser cambia más las decisiones de planificación.</figcaption>
</figure>

| Clase de carretera | Red modelada (km) | ≥50% crítico para 2031 (km) | ≥50% crítico, sensibilidad `b_heavy = 0` (km) | Riesgo silencioso: aceptable hoy, ≥50% para 2031 (km) | Cuota de km silenciosos |
|----|---:|---:|---:|---:|---:|
| Corredores principales (`põhimaanteed`) | 1,795.4 | 4.7 | 5.0 | **0.4** | **0.2%** |
| Carreteras secundarias (`tugimaanteed`) | 2,329.3 | 109.2 | 109.9 | **14.3** | **7.7%** |
| Carreteras nacionales locales (`kõrvalmaanteed`) | 8,457.4 | 1,162.0 | 1,154.1 | **169.9** | **92.1%** |
| **Total** | **12,582.1** | **1,275.9** | **1,269.0** | **184.6** | **100.0%** |

Cada columna suma el 100%. Corredores principales como la Carretera 1 (Tallinn–Narva) y la Carretera 4 (Via Baltica) aportan **0.4 km** (0.2%) del subconjunto de riesgo silencioso y **4.7 km** de la longitud total de alto riesgo para 2031. Esa cifra apenas se mueve (`5.0 km`) incluso cuando desactivamos por completo el término protector `b_heavy`, porque los corredores principales se encuentran hoy muy por debajo de sus límites de rugosidad. Casi todo el conjunto de riesgo silencioso (**99.8%**, o **184.2 km**) se concentra un peldaño más abajo, en las carreteras alimentadoras locales y secundarias (`169.9 km` locales, `14.3 km` secundarias).

Conviene marcar una frontera importante antes de traducir mapas de rugosidad en afirmaciones sobre logística o defensa europea: **la rugosidad superficial (IRI) no es resiliencia estructural del corredor.** Un IRI bajo en una carretera principal indica que el asfalto rueda suave hoy; no dice si los puentes, las obras de drenaje o las subbases del firme pueden soportar convoyes militares pesados sostenidos o absorber mercancías desviadas sin agrietarse. Lo que este modelo *sí* muestra es dónde se acumula el deterioro superficial fuera de los ejes troncales, en la red alimentadora que conecta depósitos, granjas, fábricas y rutas de desvío.

Por último, la incertidumbre calibrada orienta tanto la medición como la reparación. Dado que la mitad del registro tiene al menos una temporada de medición de antigüedad, podemos puntuar cada segmento con una heurística explícita de incertidumbre de decisión (distinta de un valor esperado formal de la información muestral, EVSI, que exigiría modelar toda la optimización futura de reparaciones), definida como:

\text{van\\priority}\_i = p_i(1 - p_i) \cdot \text{AADT}\_i \cdot L_i \cdot \big(1 + 0.5\\\text{staleness}\_i\big),

donde p_i es la probabilidad crítica del segmento en 2031, L_i es la longitud del segmento en km y \text{staleness}\_i = 2026 - t_i. El término p_i(1 - p_i) alcanza su máximo en los casos fronterizos 50/50 y se anula cuando una carretera está claramente sana o claramente deteriorada. El mapa resultante a la derecha de la figura anterior es muy distinto del mapa inicial de rugosidad: la furgoneta de inspección acude donde una medición nueva puede cambiar una decisión activa en un tramo transitado, en lugar de volver a confirmar carreteras que todo el mundo sabe ya que están estropeadas.

## Consideraciones

Cinco límites acotan cada cifra de este prototipo:

- **El espacio sustituye al tiempo.** El servicio WFS público ofrece únicamente la lectura láser más reciente de cada segmento, no el archivo histórico de campañas repetidas. Las tasas de desgaste se infieren transversalmente entre edades y se agrupan por tramos constructivos. Validar trayectorias longitudinales multianuales requiere el archivo multicampaña de Transpordiamet.
- **Los abanicos anclados muestran incertidumbre paramétrica del desgaste, no volatilidad de caminata aleatoria.** La proyección a 2031 mantiene fijo el IRI inicial medido de cada segmento y propaga la incertidumbre en los parámetros globales y en el temperamento del tramo \eta_g. Como los tramos largos (40–70 segmentos) fijan \eta_g con gran precisión, sus bandas de tasa de desgaste son estrechas; choques climáticos interanuales o ciclos de hielo-deshielo no modelados ensancharían la dispersión real en 2031.
- **El sesgo de supervivencia vuelve conservador el riesgo futuro.** Las carreteras que se deterioran rápido salen de la muestra al ser reasfaltadas, aplanando \gamma hasta `0.40` y empujando `b_heavy` a valores negativos (`-0.25`). Los totales de alto riesgo y riesgo silencioso para 2031 deben leerse como cotas inferiores de lo que enfrentaría una red sin mantenimiento.
- **La auditoría de 2026 valida la detección transversal, no los pronósticos a 2031 ni los presupuestos de €50M.** Reservar la campaña no vista de 2026 demuestra una calibración limpia (`slope = 1.04`) y física sin curación en segmentos no vistos a partir únicamente de covariables. La calibración del pronóstico multianual sigue sin comprobarse a falta de campañas longitudinales, y la frontera de €50M evaluada con la posterior califica la ordenación bayesiana bajo su propia posterior (razón por la cual también presentamos junto a ella la puntuación con IRI estático).
- **Economía simplificada y alcance limitado a la superficie.** Los costes utilizan precios unitarios y tablas de costes de usuario de `KT_025_J7_r1` sin agrupación de obras, demoras por desvíos, capacidad portante medida con deflectómetro de impacto ni informes de inspección de puentes.

## Conclusiones

1.  **Los registros estáticos de activos registran la política de mantenimiento junto al desgaste físico.** Tomar al pie de la letra la instantánea abierta de carreteras de Estonia sugiere que los camiones pesados alisan el asfalto y que los pavimentos viejos dejan de envejecer, llevando a un modelo de *gradient boosting* sin restricciones a predecir que un tercio de la red mejora espontáneamente en cinco años.
2.  **La estructura jerárquica en `pymc.dims` resuelve a la vez la identificabilidad y la calibración.** Situar el temperamento al nivel de tramo constructivo en cinco dimensiones con nombre (`family`, `region`, `road_class`, `stretch`, `segment`) elimina la no identificabilidad por segmento individual, converge en 47 segundos con `nutpie` (`max R-hat = 1.005`, `0` divergencias) y produce probabilidades bien calibradas en la campaña no vista (`slope = 1.04` frente a `0.68` de OLS y `0.65` de LightGBM).
3.  **Separar la economía del tráfico del pronóstico.** Con un presupuesto de reparación de €50M, valorar el tráfico mediante beneficio estático por euro genera la mayor parte de la ganancia frente a ordenar solo por rugosidad (de €8.78M a €13.16M); el valor diferencial del modelo de deterioro reside en detectar **184.6 km de segmentos de riesgo silencioso** (92% en carreteras nacionales locales), adelantar tramos de desgaste más rápido y orientar las inspecciones láser en casos fronterizos.
4.  **La transparencia es infraestructura reutilizable.** Estonia publica suficientes datos abiertos de pavimentos como para construir y auditar todo este flujo a la vista de todos, y la misma estructura en tres partes (un nivel base por material, un reloj de desgaste estrictamente positivo y un temperamento a nivel de cohorte) se traslada con limpieza a cualquier parque de activos físicos inspeccionado periódicamente.

## Apéndice: diagnósticos y reproducibilidad

### Diagnósticos de muestreo del ajuste completo

| Métrica | Valor |
|----|----|
| Segmentos de entrenamiento (campañas `<= 2025`) | 63,598 en 2,844 tramos |
| Muestreador | `nutpie` (4 cadenas × 2,000 muestras, 1,500 ajuste) |
| Tiempo de ejecución real (Apple Silicon) | 46.8 s |
| Transiciones divergentes | 0 |
| Peor R-hat (todos los parámetros globales) | 1.005 |
| ESS mínimo en el cuerpo (todos los parámetros globales) | 558 (`r0`) |

### Flujo de reproducibilidad

Todas las capas brutas proceden del servicio WFS público de Transpordiamet (`teeregister.mnt.ee/290424/wfs`) y de `KT_025_J7_r1` (2021), descargados en diciembre de 2026:

``` sourceCode
python articles/when_old_roads_look_fine/src/data.py          # WFS GeoJSON layers -> estonia_roads.parquet
python articles/when_old_roads_look_fine/src/run_pipeline.py  # pymc.dims fit, 2026 audit, 2031 forecast, €50M frontier
quarto render articles/when_old_roads_look_fine/when_old_roads_look_fine.qmd --execute
```

### Glosario

- **IRI (Índice Internacional de Rugosidad):** Rebote vertical de suspensión medido por láser por unidad de distancia, en mm/m; el asfalto nuevo de autopista se sitúa cerca de `0.8`, mientras que los límites críticos oscilan entre `3.0` y `4.5`.
- **Límite crítico:** Umbral oficial de rugosidad por grupo de mantenimiento (`C1`–`C4`) que indica que debe planificarse la reconstrucción o el reasfaltado.
- **Tramo (cohorte constructiva):** Segmentos contiguos que comparten número de carretera, año de construcción, familia de pavimento y campaña de medición.
- **Pendiente de calibración:** Pendiente de recalibración logística que vincula los log-odds predichos con los resultados observados (`1.0` es lo ideal; `< 1.0` señala exceso de confianza).
- **Puntuación Brier:** Error cuadrático medio de las probabilidades predichas de un evento; cuanto menor, mejor.
- **Inferencia espacio-por-tiempo:** Estimar curvas de envejecimiento comparando activos más jóvenes y más viejos en una sola instantánea cuando no existen historiales longitudinales.

## Referencias

1.  Transpordiamet, *Eesti teeregister* (Registro Vial de Estonia), conjunto de datos abierto y servicio WFS público (`teeregister.mnt.ee/290424/wfs`). Portal de Datos Abiertos de Estonia: <https://andmed.eesti.ee/datasets/eesti-teeregister>
2.  Transpordiamet, *Kattega teede rekonstrueerimise objektide valimine* (Metodología de selección de reconstrucción de carreteras pavimentadas, `KT_025_J7_r1`, 20.12.2021): <https://transpordiamet.ee/media/163/download>
3.  Transpordiamet, portal *Teeregister* e informes de estado de las carreteras: <https://www.transpordiamet.ee/en/node/143>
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
