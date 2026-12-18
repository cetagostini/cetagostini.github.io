# Quando as estradas velhas parecem estar bem: modelação da deterioração rodoviária com PyMC Dims

> Com que precisão prevê um modelo bayesiano em PyMC 6.5 a irregularidade do pavimento? Comparação com 63 335 medições de 2026 na Estónia que não entraram no ajuste dos modelos.

By Carlos Trujillo

Source: https://cetagostini.github.io/pt/articles/when_old_roads_look_fine/when_old_roads_look_fine.html

## Introdução

Dois segmentos rodoviários da Estónia têm quase a mesma irregularidade do pavimento: 3,16 e 3,17 mm/m. Uma lista de reparações ordenada pela irregularidade coloca-os lado a lado. Mas a primeira medição é de 2026, quando o pavimento tinha oito anos. A segunda data de 2025, quando tinha apenas cinco.

Que estrada deve a viatura de auscultação visitar a seguir? O Registo Rodoviário público da Estónia apresenta uma medição a laser para cada segmento, mas apenas a mais recente. No ficheiro, um pavimento novo substitui o anterior. Os pavimentos antigos que subsistem refletem tanto a manutenção como o desgaste.

Um modelo bayesiano em **PyMC 6.5** partilha informação entre medições de estradas com características de construção semelhantes. Num cenário sem novas reparações, pode sinalizar segmentos que hoje parecem aceitáveis. Um único retrato da rede não basta, porém, para determinar a que ritmo se deteriorará cada estrada.

Os dados de dezembro de 2026 permitem confrontar as previsões com as medições. No conjunto, o modelo aproxima-se do número observado de segmentos acima do limiar, mas sobrestima o risco para aqueles a que dá maior prioridade. Isso pesa na decisão de onde enviar a viatura de auscultação ou de como gastar **50 milhões de euros**.

## Resumo rápido

- **A comparação:** O modelo bayesiano prevê que 8,71% das 63 335 medições excluídas do ajuste ultrapassem o limiar. A proporção observada é de 9,23%. Os erros serviram para rever os modelos, pelo que a comparação é exploratória.
- **A projeção:** No cenário sem reparações, o modelo sinaliza 208,0 km que respeitavam o limiar na última auscultação. O registo não permite verificar quantos quilómetros ultrapassarão esse limiar até 2031.
- **O orçamento:** Ordenar as reparações pelo benefício estimado por euro explica a maior parte do ganho face à ordenação pela irregularidade. Num orçamento de 50 milhões de euros, a projeção do desgaste acrescenta cerca de 32 000 euros ao benefício estimado.

## O que a Estónia publica sobre as suas estradas

O [serviço WFS público da Transpordiamet](https://andmed.eesti.ee/datasets/eesti-teeregister) fornece seis camadas. Os registos são cruzados pelo número da estrada, pela faixa de rodagem e pelo intervalo quilométrico. Quando a informação da faixa de rodagem não coincide, o cruzamento usa apenas o número da estrada e o intervalo.

1.  **`ms:n_tasas`** — Índice Internacional de Irregularidade (IRI, mm/m), data de auscultação e geometria em EPSG:3301. A auscultação a laser mede a irregularidade em troços de cerca de 100 m.
2.  **`ms:n_kate`** — material de revestimento e ano de construção (`kataasta`).
3.  **`ms:n_liiklussagedus`** — tráfego médio diário anual (AADT) em 2025. As categorias de veículos são automóveis e carrinhas (`SAPA`), camiões rígidos e autocarros (`VAAB`) e conjuntos de camião e reboque (`AR`).
4.  **`ms:n_kulmakerked`** — danos cartografados por empolamento por gelo. Qualquer sobreposição na mesma estrada ativa o indicador, independentemente da data do registo.
5.  **`ms:n_mnta_haldus`** — região de gestão (`Ida-Eesti`, `Lääne-Eesti`, `Lõuna-Eesti`, `Põhja-Eesti`).
6.  **`ms:n_liigitus`** — todas as linhas mantidas indicam `riigitee` (estrada nacional). A análise classifica como principais as estradas 1–11 e 92. Considera secundárias as restantes com números de 12 a 95. As demais têm quatro ou cinco algarismos e contam como locais.

**O que se considera crítico?** A Transpordiamet distingue os limites de IRI para troços rurais dos limites dentro das localidades no [KT_025_J7_r1, secções 10.1–10.3](https://transpordiamet.ee/media/163/download). Acima de 6 000 veículos por dia, o limite rural C1 é 3,0 mm/m. Dentro das localidades, o limite D1 é 4,0 mm/m.

Os dados não distinguem os troços rurais dos que ficam dentro das localidades. Nesta análise usam-se os **limiares rurais como aproximação** em toda a rede. Os limiares C1–C4 são de 3,0, 3,5, 3,8 e 4,5 mm/m. A tabela 1 deixa sem classe as estradas principais com até 500 veículos por dia. A análise atribui a classe C3 a esses 19 segmentos.

Aqui, «crítico» significa que o IRI é estritamente superior ao limiar adotado como referência. Não significa que a agência tenha selecionado o segmento para reparação.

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

A tabela agregada contém 126 936 segmentos. A exclusão de três troços em calçada (`munakivitee`) deixa 126 933. As variáveis preditoras registadas não têm valores em falta.

| Métrica | Valor |
|----|---:|
| Segmentos modelados da rede nacional pavimentada (100 m) | 126,933 (3 segmentos em calçada excluídos) |
| Comprimento da rede modelada | 12,582.2 km |
| Cobertura de covariáveis (pavimento, idade, tráfego, região, classe) | 100.0% |
| Campanhas de auscultação: 2023 / 2024 / 2025 (conjunto de treino) | 429 / 439 / 62,730 (total: 63,598) |
| Campanha de auscultação: 2026 (excluída do ajuste) | 63,335 |
| Acima do limiar de referência à data da auscultação | 8.91% (8.59% em 2023–2025, 9.23% em 2026) |

Código

``` sourceCode
fig = plot_network_map(df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-network-map-output-1.png" class="img-fluid figure-img" alt="Mapa da Estónia com a rede rodoviária pavimentada colorida segundo a relação entre o IRI e o limiar rural." />
<figcaption>Figura 1: Irregularidade medida em relação ao limiar rural adotado como referência. Um valor superior a um indica que o limiar foi ultrapassado na última auscultação.</figcaption>
</figure>

O mapa reúne quatro anos de auscultações. Cerca de metade das medições é de 2026. A maioria das restantes é de 2025, mas 868 ainda datam de 2023 ou 2024. O pavimento continua a envelhecer depois de a viatura se ir embora.

## Porque é que as estradas velhas parecem estar bem no registo

A análise parte dos 63 598 segmentos auscultados antes de 2026. Como varia a irregularidade em função da idade do pavimento e do tráfego pesado?

Código

``` sourceCode
fig = plot_naive_paradox(train)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-naive-paradox-output-1.png" class="img-fluid figure-img" alt="Curvas em função da idade para quatro famílias de pavimentos e mediana do IRI por decil de tráfego pesado." />
<figcaption>Figura 2: As curvas de idade mostram classes até aos 70 anos com pelo menos 40 medições por material. O decil com mais tráfego pesado tem a menor irregularidade mediana.</figcaption>
</figure>

O mastique betuminoso com agregado grosso apresenta um IRI mediano de 0,82 mm/m até aos três anos e de 0,75 na classe dos 16–22 anos. No betão betuminoso, a mediana sobe de 0,76 para 1,51 nas mesmas classes etárias. O decil com mais tráfego pesado tem mediana de 0,83, contra 2,80 no decil com menos tráfego pesado.

Abraham Wald deparou-se com um problema de seleção semelhante ao estudar os danos nas aeronaves que regressavam de combate (Mangel & Samaniego, 1984). O registo também mostra os sobreviventes. Se os pavimentos que se desgastam depressa forem substituídos cedo, desaparecem das classes de maior idade. Os corredores mais movimentados também podem ter uma construção mais robusta ou reparações mais frequentes.

Este padrão não implica que os camiões tornem o pavimento mais regular. Uma regressão flexível pode aprender estes padrões sem aprender o que acontece quando cessam as reparações.

## Um modelo de desgaste com dimensões nomeadas em `pymc.dims`

Quanto de uma leitura elevada do IRI se deve ao próprio segmento e quanto é partilhado com outros segmentos? Com uma única medição por segmento, o efeito independente do segmento e o erro de medição competem para explicar a mesma variação.

Uma **coorte de construção** agrupa segmentos com o mesmo número de estrada e ano de construção. Os segmentos partilham também a família de material, o ano de auscultação, a região de gestão e a classe da estrada. O modelo chama `stretch` a esta dimensão. Uma coorte pode incluir troços distintos da mesma estrada. Não têm de ser contíguos nem de pertencer à mesma faixa de rodagem.

O treino abrange **2 876 coortes** com uma mediana de 11 medições. Das 5 312 coortes de todas as campanhas, 907 incluem um só segmento. As coortes com vários segmentos ajudam a estimar a variação dentro de cada grupo e entre grupos. As coortes com um único segmento beneficiam dessas estimativas.

**A dimensão da coorte é informativa.** Dos 502 segmentos de treino que são o único elemento da sua coorte, 45,8% ultrapassam o limiar. Dos 11 341 segmentos de coortes com mais de 100, só 1,4% o ultrapassam. Cada modelo usa o logaritmo da razão entre a dimensão da coorte e dez medições. A cobertura da campanha e a maneira como as equipas dividem a estrada em segmentos podem afetar essa contagem.

O modelo assume desgaste positivo na ausência de reparações. Sejam f_g, r_g, c_g e a_g a família de material, a região, a classe e a idade da coorte g. A idade é a diferença entre o ano de auscultação e o ano de construção, com um mínimo de meio ano.

O tráfego pesado é medido pelo número diário de camiões e autocarros. O código soma um à contagem, calcula o logaritmo e padroniza o resultado com a média e o desvio-padrão do conjunto de treino. Limita o valor a \[-2.5,2.5\] antes de calcular a média em cada coorte. Essa média, h_g, entra na escala de desgaste a dez anos:

\text{wear}\_{10,g} = \exp\\\big(r_0 + r\_{\text{fam}}\[f_g\] + u\_{\text{reg}}\[r_g\] + u\_{\text{cls}}\[c_g\] + \beta\_{\text{heavy}}\\ h_g\big)

s_g = \beta\_{\text{size}}\log(n_g/10), \qquad \mu_g = \log\\\Big(\text{iri0}\[f_g\] + \text{wear}\_{10,g} \cdot \left(\frac{a_g}{10}\right)^{\gamma}\Big) + s_g

\theta_g \sim \mathcal{N}(\mu_g,\\ s\_\eta), \qquad \log(\text{IRI}\_i) \sim \mathcal{N}\\\big(\theta\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i,\\ \sigma\[f_i\]\big)

O modelo mede a idade em décadas e \gamma determina a curvatura do desgaste. O valor de referência \text{iri0} corresponde a uma coorte de dez segmentos, para a qual o ajuste pela dimensão s_g é nulo. Os segmentos da coorte partilham o logaritmo da irregularidade \theta_g. O indicador de empolamento por gelo desloca as medições individuais. As distribuições normais acima usam desvios-padrão.

**As medições de segmentos contíguos fornecem menos informação do que medições independentes.** A equação anterior descreve uma medição de cada vez. Dentro da mesma coorte e faixa de rodagem, os resíduos seguem um processo autorregressivo de primeira ordem. A correlação é de \rho entre segmentos contíguos e de \rho^2 entre segmentos com um segmento intermédio; uma interrupção inicia uma nova sequência. A amostra de treino contém 60 146 pares de segmentos contíguos.

O código usa cinco dimensões nomeadas: `family`, `region`, `road_class`, `stretch` e `segment`. Cada coorte tem um parâmetro centrado para o logaritmo da irregularidade. Os quatro desvios regionais usam uma parametrização não centrada, que facilita a exploração de valores baixos de dispersão regional pelo amostrador.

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

O exemplo executável seleciona 500 coortes completas do conjunto de treino, em vez de segmentos individuais. Usa o mesmo modelo que o ajuste completo. As figuras e as tabelas de decisão baseiam-se no ajuste completo, realizado em separado.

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

O ajuste completo usa quatro cadeias `nutpie`, com 1 500 passos de afinação e 4 000 amostras retidas por cadeia. O [apêndice](#full-fit-sampling-diagnostics) apresenta os diagnósticos de todos os parâmetros, incluindo os efeitos de coorte.

### Como 63 598 segmentos de treino informam a distribuição posterior

A tabela apresenta estimativas selecionadas do ajuste completo. Os valores de referência por material descrevem o modelo à idade zero. São extrapolações, sobretudo para materiais que já não se usam em estradas novas.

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
<th>Parâmetro</th>
<th>Média</th>
<th>DP</th>
<th>ESS (centro)</th>
<th>R-hat</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>IRI inicial: mastique betuminoso com agregado grosso (SMA)</td>
<td>1.018</td>
<td>0.054</td>
<td>2,108</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>IRI inicial: betão betuminoso</td>
<td>1.059</td>
<td>0.049</td>
<td>970</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>IRI inicial: mistura estabilizada</td>
<td>2.279</td>
<td>0.086</td>
<td>1,466</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>IRI inicial: betão de cinzas de xisto betuminoso*</td>
<td>1.393</td>
<td>0.404</td>
<td>2,436</td>
<td>1.001</td>
</tr>
<tr class="odd">
<td>IRI inicial: gravilha com tratamento superficial</td>
<td>1.924</td>
<td>0.126</td>
<td>1,736</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>Efeito de classe no logaritmo do desgaste: corredores principais</td>
<td>-0.665</td>
<td>0.134</td>
<td>949</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Efeito de classe no logaritmo do desgaste: estradas secundárias</td>
<td>+0.142</td>
<td>0.069</td>
<td>1,218</td>
<td>1.003</td>
</tr>
<tr class="even">
<td>Efeito de classe no logaritmo do desgaste: estradas locais da rede nacional</td>
<td>+0.523</td>
<td>0.075</td>
<td>1,000</td>
<td>1.002</td>
</tr>
<tr class="odd">
<td>Efeito regional no logaritmo do desgaste: Ida-Eesti (Leste)</td>
<td>-0.003</td>
<td>0.024</td>
<td>8,649</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Efeito regional no logaritmo do desgaste: Lääne-Eesti (Oeste)</td>
<td>-0.033</td>
<td>0.021</td>
<td>10,690</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Efeito regional no logaritmo do desgaste: Lõuna-Eesti (Sul)</td>
<td>+0.074</td>
<td>0.022</td>
<td>9,364</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Efeito regional no logaritmo do desgaste: Põhja-Eesti (Norte)</td>
<td>-0.039</td>
<td>0.025</td>
<td>8,946</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Efeito do tráfego pesado no logaritmo do desgaste (por DP do logaritmo do AADT de pesados)</td>
<td>-0.225</td>
<td>0.019</td>
<td>6,637</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Efeito do empolamento por gelo no logaritmo do IRI (+1 se sinalizado)</td>
<td>+0.057</td>
<td>0.008</td>
<td>18,128</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Coeficiente do logaritmo da dimensão da coorte</td>
<td>-0.168</td>
<td>0.004</td>
<td>7,428</td>
<td>1.000</td>
</tr>
<tr class="even">
<td>Correlação entre resíduos de segmentos contíguos</td>
<td>0.428</td>
<td>0.004</td>
<td>11,928</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Expoente da idade (gamma)</td>
<td>0.635</td>
<td>0.042</td>
<td>1,051</td>
<td>1.003</td>
</tr>
<tr class="even">
<td>DP do logaritmo do IRI entre coortes</td>
<td>0.233</td>
<td>0.004</td>
<td>10,022</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>DP do logaritmo do IRI dentro da coorte (betão betuminoso)</td>
<td>0.284</td>
<td>0.002</td>
<td>18,140</td>
<td>1.000</td>
</tr>
</tbody>
</table>
<figcaption>Tabela 1: Estimativas selecionadas a partir de 16 000 amostras das quatro cadeias. A amostra de treino inclui 63 598 segmentos.</figcaption>
</figure>

*\*O betão de cinzas de xisto betuminoso mais recente nos dados tinha 34 anos na data da auscultação.*

Código

``` sourceCode
fig = plot_prior_vs_posterior(draws)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-prior-vs-posterior-output-1.png" class="img-fluid figure-img" alt="Distribuições a priori e a posteriori do coeficiente do tráfego pesado e do expoente da idade, com intervalos para a classe da estrada e o empolamento por gelo." />
<figcaption>Figura 3: O coeficiente ajustado do tráfego pesado tem sinal contrário ao da média a priori. A curva ajustada em função da idade é côncava.</figcaption>
</figure>

**A associação com o tráfego persiste após o ajuste.** O coeficiente dos veículos pesados tem uma média a priori de +0,2 e uma média a posteriori de −0,225. Mesmo entre estradas da mesma classe e família de material, o modelo associa mais tráfego pesado a uma escala de desgaste menor. O retrato da rede não permite saber se a associação se deve à construção, à manutenção ou a outro fator.

O expoente da idade tem uma média a posteriori de 0,635. Com esse valor, a curva cresce mais devagar à medida que o pavimento envelhece. A própria construção do modelo exclui melhorias espontâneas. Os dados, por si só, não permitem estabelecer essa forma da curva.

As escalas de desgaste ajustadas variam mais entre classes de estrada do que entre regiões. Os coeficientes das estradas locais e principais diferem em 1,19 na escala logarítmica. A maior diferença entre regiões é de 0,11. O indicador de empolamento por gelo acrescenta 0,057 ao logaritmo do IRI ajustado.

O coeficiente da dimensão da coorte é de −0,168. Mantendo as restantes variáveis fixas, duplicar a dimensão da coorte corresponde a uma irregularidade mediana prevista cerca de 11% menor. Prolongar uma auscultação não tornaria o pavimento mais regular.

## Duas estradas, uma medição em cada, riscos diferentes

Voltando às duas estradas da introdução, em quanto excede a irregularidade de cada coorte a que o modelo prevê a partir das suas características?

Sejam y_i = \log(\text{IRI}\_i) e \mu\_{\text{det},i} = \mu\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i. O desvio da coorte é \eta_g = \theta_g - \mu_g. Condicionada a uma amostra dos parâmetros globais \phi, a verosimilhança normal permite uma atualização exata:

w_i = 1 - d_i \frac{\rho}{1+\rho}, \qquad v_g = \left(\frac{1}{s\_\eta^2} + \frac{\sum\_{i \in g} w_i}{\sigma\_{f_g}^2}\right)^{-1}

m_g = \frac{v_g}{\sigma\_{f_g}^2}\sum\_{i \in g} w_i(y_i - \mu\_{\text{det},i}), \qquad \eta_g \mid \mathbf{y}\_g,\phi \sim \mathcal{N}(m_g, \sqrt{v_g}).

Aqui, v_g é a variância condicional e d_i conta os segmentos contíguos ao segmento i na sua sequência. Com a correlação ajustada de 0,428, uma medição isolada recebe peso 1, uma medição numa extremidade recebe 0,70 e uma medição no interior recebe 0,40.

Cada campanha de auscultação tem as suas próprias coortes. Na projeção, as medições de 2026 informam os desvios das respetivas coortes sem alterar o ajuste global. As previsões resultam da média de 400 amostras dos parâmetros globais, 100 por cadeia.

Um desvio na irregularidade não equivale a uma taxa de desgaste medida. **A projeção assume que o desvio da coorte, o ajuste pela sua dimensão e o efeito do empolamento por gelo são fatores de escala do desgaste futuro.**

O cenário mantém fixa a última medição e acrescenta desgaste sem novas reparações. Para o segmento i da coorte g, auscultado no ano t_i, obtém-se:

\text{IRI}\_i(t) = \text{IRI}\_i + \exp\\\big(s_g + \eta_g + \beta\_{\text{frost}}\\\text{frost}\_i\big)\\\text{wear}\_{10,g} \left\[\left(\frac{a_g + (t - t_i)}{10}\right)^{\gamma} - \left(\frac{a_g}{10}\right)^{\gamma}\right\].

Ambos os segmentos têm betão betuminoso e o mesmo limiar C3 de 3,8 mm/m. As medições diferem apenas em 0,01 mm/m, mas a segunda estrada tem mais um ano para atingir o limiar.

Código

``` sourceCode
fig = plot_twin_roads(fc_df, draws, enc, oid_a=15029570, oid_b=13657627)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-twin-roads-output-1.png" class="img-fluid figure-img" alt="A probabilidade de ultrapassar 3,8 mm/m até 2031 é de 6,2% para a estrada A e de 84,5% para a estrada B." />
<figcaption>Figura 4: Cada projeção parte da última auscultação. A zona sombreada mostra os 80% centrais da distribuição da irregularidade projetada sem novas reparações.</figcaption>
</figure>

| Segmento | Estrada | Veículos/dia | Dimensão da coorte | IRI em 2031, 80% centrais | Probabilidade de exceder 3.8 |
|----|----|---:|---:|---:|---:|
| A | `20170 Märjamaa-Konuvere tee` | 709 | 3 | 3.58–3.78 | **6.2%** |
| B | `16136 Taebla-Kullamaa tee` | 640 | 9 | 3.78–4.00 | **84.5%** |

Com estes pressupostos, o segmento B merece nova auscultação. Tem pavimento mais recente e uma medição mais antiga. A curva ajustada atribui mais desgaste a esses primeiros anos. Nenhum dos segmentos tem uma segunda medição que permita verificar a previsão.

O agrupamento também importa. Os três troços da coorte do segmento A começam aos quilómetros 0, 6,0 e 6,1. O tráfego diário varia entre 709 e 3 798 veículos. Usar a mesma média da coorte no ajuste e na previsão mantém a comparação coerente. Isso não torna os troços equivalentes.

## O que a campanha de 2026 permite testar

Reservam-se agora as medições de irregularidade de 2026. Usando apenas os restantes campos dos dados, conseguem os modelos prever que segmentos ultrapassaram os respetivos limiares nesse ano?

O conjunto de treino contém 63 598 medições de 2023–2025. O conjunto reservado para o teste contém 63 335 segmentos de 638 estradas. Os dois conjuntos partilham 77 números de estrada. Trata-se de uma nova campanha de auscultação, não de um conjunto composto só por estradas ausentes do treino. As variáveis preditoras vêm dos dados agregados, não de um arquivo do que era conhecido pelas equipas de planeamento antes de cada campanha.

Os erros de 2026 levaram a duas alterações. Os três modelos passaram a incluir a dimensão da coorte como variável preditora, e o modelo bayesiano passou a considerar a correlação entre os erros de segmentos contíguos. Nenhum usa as medições de irregularidade de 2026 no ajuste. Um teste independente exigiria uma nova campanha de auscultação.

Nesta comparação, a previsão bayesiana é uma média sobre os possíveis valores do desvio da coorte e do ruído de uma única medição. Não usa medições de 2026 em segmentos vizinhos. **Esta comparação não permite validar as projeções a cinco anos nem a ordem de prioridade das reparações com o orçamento dado.**

Os dois modelos de referência usam o tráfego de cada segmento em vez da média da coorte. Ambos incluem a idade, o logaritmo da idade, o logaritmo da dimensão da coorte, o material, a região, a classe e o empolamento por gelo. O modelo log-linear usa uma pequena penalização ridge (`1e-6`) e um desvio-padrão residual por família. Nas tabelas, este ajuste, muito próximo do dos mínimos quadrados ordinários, surge como «OLS».

O LightGBM ajusta modelos distintos para a mediana e para os percentis 10 e 90. O seu classificador binário recebe também o limiar adotado como referência para o segmento. Os outros métodos avaliam as distribuições preditivas nesse limiar.

### Coerência e precisão num segmento reservado para o teste

Veja-se `22252 Lohkva-Kabina-Vanamõisa tee`. O segmento tem revestimento estabilizado, 41 anos e um limiar de 3,8. A auscultação de 2026 registou 3,82 mm/m.

Código

``` sourceCode
fig = plot_dot_vs_shape(audit_df, draws, enc, oid=15066018)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-dot-vs-shape-output-1.png" class="img-fluid figure-img" alt="Medianas e intervalos preditivos para um segmento reservado, com a densidade bayesiana sombreada acima do limiar." />
<figcaption>Figura 5: Três previsões para o mesmo segmento. A área sombreada sob a curva de densidade bayesiana indica a probabilidade de ultrapassar o limiar.</figcaption>
</figure>

O percentil 90 do LightGBM é de 4,25 mm/m. O seu classificador, ajustado em separado, prevê uma probabilidade de 17,6% de ultrapassar 3,8. Neste segmento, as duas previsões são coerentes entre si.

As duas previsões divergem em **5 018 segmentos (7,9%)** da campanha. Se o percentil 90 estiver acima do limiar, a probabilidade de o ultrapassar é de pelo menos 10%. O classificador pode indicar menos de 10% ou cometer o erro inverso quando o percentil fica abaixo do limiar.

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

O modelo bayesiano obtém da mesma distribuição a mediana de 3,29, o intervalo de 80% (2,07–5,25) e a probabilidade de 34,8% de ultrapassar o limiar. Tal como no OLS, as estimativas são coerentes por construção. Isso não garante que sejam precisas.

### Quadro completo de avaliação com os dados reservados de 2026

O declive de calibração indica quanto é necessário aumentar ou reduzir a dispersão do logaritmo das odds previstas. Não indica se o modelo prevê, em média, demasiadas ultrapassagens do limiar. Para o saber, compara-se a probabilidade média de cada modelo com a proporção observada de **9,23%**.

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
<th>Modelo</th>
<th>MAE (IRI)</th>
<th>Cobertura de 80%</th>
<th>Brier (crít.)</th>
<th>Risco médio</th>
<th>Termo independente</th>
<th>Declive</th>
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
<figcaption>Tabela 2: Precisão e calibração para 63 335 segmentos auscultados em 2026. Quanto menores forem o erro absoluto médio (MAE) e a pontuação de Brier, melhor.</figcaption>
</figure>

Código

``` sourceCode
fig = plot_2026_audit(audit_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-2026-audit-output-1.png" class="img-fluid figure-img" alt="Curvas de calibração e proporção do sobrecusto estimado para os utentes abrangida por diferentes orçamentos de inspeção." />
<figcaption>Figura 6: O modelo bayesiano subestima o risco em vários grupos, mas sobrestima-o no decil de maior risco. O segundo painel ordena os segmentos multiplicando a probabilidade de ultrapassar o limiar pelo tráfego.</figcaption>
</figure>

**A média esconde erros nos dois sentidos.** No decil de maior risco, o modelo bayesiano prevê que 35,7% dos segmentos ultrapassem o limiar. Apenas 31,3% o ultrapassam. O declive de calibração é de 0,76 e o termo independente de −0,32.

A dimensão da coorte ajuda a prever o risco, mas o modelo continua a sobrestimá-lo nos grupos pequenos. Nas coortes de dois a cinco segmentos, a previsão é de 25,8% face aos 17,7% observados. Nas coortes com mais de 100 segmentos, a previsão baixa para 1,6% face aos 3,5% observados.

**A pontuação de Brier não distingue claramente os modelos.** A diferença entre o modelo bayesiano e o OLS é de −0,00099 (erro-padrão de 0,00088). Face ao LightGBM, é de −0,00022 (erro-padrão de 0,00070). São estimativas emparelhadas que agrupam os erros pelo número de estrada, num total de 638 estradas. O cálculo considera as estradas independentes entre si e os modelos ajustados fixos.

**O LightGBM tem o menor MAE.** Numa análise à parte, a idade do pavimento aumenta cinco anos sem que as restantes variáveis mudem. O LightGBM prevê uma superfície mais regular em 29,3% dos segmentos. Nem o OLS nem o modelo bayesiano o fazem neste caso. Só a especificação bayesiana exclui essa possibilidade à partida.

**Que segmentos encontraria a viatura de auscultação?** Ordene os segmentos pela probabilidade de ultrapassar o limiar e ausculte os primeiros 10%. A lista bayesiana encontraria 33,8% dos segmentos acima do limiar. O OLS encontraria 34,1% e o LightGBM, 33,0%.

Multiplicar a probabilidade pelo tráfego diário muda o objetivo. A lista bayesiana passa a abranger 33,9% do sobrecusto anual estimado para os utentes. A lista OLS abrange 33,2% e a do LightGBM, 32,4%. A estimativa usa a irregularidade medida em 2026 e a tabela de preços apresentada abaixo. O total para essa campanha é de 4,91 milhões de euros.

### Quanto se consegue prever com medições de segmentos contíguos?

Os intervalos bayesianos de 80% abrangem 82,3% das medições individuais. E se a viatura só auscultasse a primeira metade de cada coorte? Nesta análise à parte, os segmentos são ordenados por faixa de rodagem e posição quilométrica. As medições da primeira metade servem para prever a média do logaritmo do IRI na segunda.

Nas 1 389 coortes com pelo menos dez medições, os intervalos de 80% abrangem **76,2%** das médias da segunda metade. Há erros nos dois sentidos: 11,1% das médias ficam abaixo do intervalo e 12,7% acima. A cobertura desce para **70,7%** nas 399 coortes com mais de 50 medições.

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

## Gastar 50 milhões de euros: distinguir o peso económico do tráfego do contributo da previsão

Um quilómetro irregular numa estrada movimentada custa mais tempo e dinheiro aos utentes. Para camiões com reboque, a tabela 5 do guia da agência indica 1,104 €/km com um IRI de 1,0. Com um IRI de 5,0, o custo indicado é de 1,248 €/km. São valores tabelados, não despesas observadas.

O cenário aplica os preços da tabela 4, no intervalo 19–52 € por metro quadrado, sem IVA. As larguras variam entre 7 e 9 metros. Usam-se 9 metros mesmo onde a classe de estrada mais elevada poderia exigir 10,75 metros por faixa de rodagem. O guia avalia os benefícios no primeiro ano. O horizonte de cinco anos é uma opção de modelação desta análise.

O modelo toma a campanha de auscultação de 2026 como ponto de partida comum. A viatura fez as medições entre julho e outubro. A avaliação usa horizontes de 0,5, 1,5, 2,5, 3,5 e 4,5 anos a partir desse ponto de partida, e não o meio de cada ano civil.

A cada passo, o cálculo compara o IRI projetado com o IRI de um pavimento reparado, fixo no valor inicial após a reparação. Interpola os valores da tabela 5 por tipo de veículo e mantém os custos constantes fora do intervalo tabelado. Só conta as poupanças positivas. O cenário de referência aplica a contagem integral de tráfego de 2025 a cada faixa de rodagem, sem descontar os valores futuros.

Cada regra seleciona os segmentos pela ordem da lista até que o seguinte ultrapasse o orçamento de **50 milhões de euros**. Trata-se de ordenar os segmentos, não de procurar a melhor combinação.

1.  **Piores primeiro:** ordenar pelo IRI mais recente, do mais alto para o mais baixo.
2.  **Prioridade aos segmentos críticos:** começar pelos segmentos críticos e, dentro de cada grupo, ordenar pelo IRI.
3.  **Benefício estático por euro:** manter o IRI constante e ordenar as reparações pelo custo evitado aos utentes ao longo de cinco anos por euro gasto.
4.  **Benefício bayesiano por euro:** usar, em alternativa, o custo esperado evitado no cenário sem reparações.

Código

``` sourceCode
fig = plot_budget_frontier(frontier_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-budget-frontier-output-1.png" class="img-fluid figure-img" alt="Comparação de quatro regras de ordenação das reparações para orçamentos entre zero e cem milhões de euros." />
<figcaption>Figura 7: No cenário com projeção de desgaste, as duas regras de benefício por euro dão resultados muito próximos. Ambas superam a ordenação apenas pela irregularidade.</figcaption>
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
<th>Regra de ordenação</th>
<th>km repavimentados</th>
<th>AADT médio</th>
<th>Desgaste projetado</th>
<th>IRI inalterado</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Piores primeiro</td>
<td>317.9</td>
<td>341</td>
<td>€8.80M</td>
<td>€8.56M</td>
</tr>
<tr class="even">
<td>Prioridade aos segmentos críticos</td>
<td>317.8</td>
<td>342</td>
<td>€8.81M</td>
<td>€8.57M</td>
</tr>
<tr class="odd">
<td>Benefício estático por euro</td>
<td>238.9</td>
<td>1,095</td>
<td>€13.21M</td>
<td>€12.68M</td>
</tr>
<tr class="even">
<td>Benefício por euro com projeção</td>
<td>236.3</td>
<td>1,138</td>
<td>€13.25M</td>
<td>€12.66M</td>
</tr>
</tbody>
</table>
<figcaption>Tabela 3: Custo evitado para os utentes ao longo de cinco anos em dois cenários. A ponderação de cada segmento combina o tráfego médio diário com o seu comprimento.</figcaption>
</figure>

Com o desgaste projetado, a regra estática eleva os benefícios estimados de **8,80 milhões para 13,21 milhões de euros** face à regra que dá prioridade aos piores segmentos. Usar as projeções tanto para ordenar as reparações como para calcular os benefícios acrescenta cerca de **32 000 euros**. Mantendo a irregularidade constante, a regra estática fica à frente por cerca de **22 500 euros**.

A regra com melhor resultado depende da hipótese de avaliação. Nenhuma das comparações mostra que a previsão melhore os retornos reais. Os montantes são benefícios brutos para os utentes ao longo de cinco anos, não benefícios líquidos depois de gastar 50 milhões de euros.

**A contagem de tráfego abrange uma ou ambas as faixas de rodagem?** Em 822 pares de faixas de rodagem, coincidem os números de estrada, os intervalos quilométricos e as contagens. Se uma contagem abranger os dois sentidos, aplicá-la duas vezes sobrestima os benefícios.

Repartir o tráfego em partes iguais pelas faixas de cada par reduz os benefícios projetados. O benefício pela regra estática passa a **12,93 milhões de euros** e o da regra baseada na projeção, a **12,96 milhões de euros**. Esta análise recalcula as duas ordenações sem alterar o desgaste, os limiares ou os preços das reparações. As estimativas variam mais com a hipótese sobre o tráfego do que com a escolha entre as duas regras.

## Que estradas merecem nova auscultação?

Na última auscultação, **1 091,3 km** já ultrapassavam o limiar adotado como referência. A projeção sinaliza todos esses quilómetros porque assume desgaste positivo e ausência de reparações.

Outros **208,0 km** respeitavam o limiar na última auscultação, mas têm pelo menos 50% de probabilidade de o ultrapassar até 2031. A figura chama-lhes quilómetros «silenciosos». A regra dos 50% conta todo o comprimento de cada segmento sinalizado. Não estima o comprimento esperado acima do limiar.

Código

``` sourceCode
fig = plot_silent_and_van(fc_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-silent-and-van-output-1.png" class="img-fluid figure-img" alt="Quilómetros sinalizados por classe de estrada e mapa dos locais candidatos a nova auscultação." />
<figcaption>Figura 8: A maior parte dos quilómetros sinalizados situa-se em estradas locais. A regra de seleção para auscultação dá mais peso ao tráfego e às medições mais antigas.</figcaption>
</figure>

| Classe de estrada | Rede (km) | Sinalizados para 2031 (km) | Sinalizados com `b_heavy = 0` (km) | Silenciosos (km) |
|----|---:|---:|---:|---:|
| Principais | 1,791.7 | 4.9 | 5.0 | 0.6 |
| Secundárias | 2,325.5 | 112.0 | 113.3 | 17.1 |
| Locais | 8,464.9 | 1,182.4 | 1,171.3 | 190.3 |
| **Total** | **12,582.2** | **1,299.3** | **1,289.6** | **208.0** |

As estradas locais representam 190,3 dos 208,0 km. Fixar em zero o coeficiente do tráfego altera a extensão total sinalizada de 1 299,3 para 1 289,6 km. Esta análise de sensibilidade atualiza os desvios das coortes sem voltar a ajustar o modelo. Não simula a retirada de camiões da rede.

Ao calcular em separado a extensão dos segmentos silenciosos com as 100 amostras de cada cadeia, obtém-se o intervalo **206,4–209,4 km**. Essa amplitude mede a variação de Monte Carlo, não a incerteza sobre o futuro. Os totais usam os comprimentos sem arredondamento.

**A irregularidade da superfície não é uma medida da resiliência estrutural.** Uma estrada regular pouco revela sobre a capacidade de carga das pontes ou das fundações.

Onde poderá ser útil uma nova medição a laser? O mapa aplica esta regra de seleção:

\text{van\\priority}\_i = p_i(1 - p_i) \cdot \text{AADT}\_i \cdot L_i \cdot \big(1 + 0.5\\\text{staleness}\_i\big).

Aqui, p_i é a probabilidade no cenário para 2031, L_i é o comprimento em quilómetros e \text{staleness}\_i = 2026 - t_i. O fator p_i(1-p_i) atinge o máximo quando a probabilidade é de 50%. A regra favorece casos incertos em estradas movimentadas com medições antigas. Não estima se uma nova medição alteraria uma decisão de reparação.

## Considerações

- **Seleção:** Um único retrato da rede não permite distinguir os efeitos da idade, das opções de construção e da repavimentação seletiva. O enviesamento pode dar-se num sentido ou no outro. As distâncias projetadas são estimativas de cenário, não limites inferiores.
- **Datas:** O ano de construção coincide com o de auscultação em 239 segmentos. O IRI mediano é 1,97, face a 0,79 nas idades de um e dois anos. Só pelo ano não se sabe se a medição foi feita antes ou depois da repavimentação. A hipótese de uma idade de meio ano tem mais peso nesta parte íngreme da curva.
- **Incerteza:** A projeção mantém fixa cada medição inicial. Inclui a incerteza dos parâmetros globais e das coortes, mas não abrange efeitos de fenómenos meteorológicos futuros nem novos erros de medição. O teste por metades sugere que os intervalos do modelo podem ser demasiado estreitos.
- **Validação:** A auditoria de 2026 é transversal. Verificar a deterioração real exige medições repetidas nos mesmos segmentos e registos das reparações efetuadas entretanto.
- **Economia:** Nenhum dos cenários de avaliação representa um retorno observado. O cálculo não considera o agrupamento de obras, os desvios de trânsito nem as reparações estruturais. A ponderação pelo tráfego também pode relegar estradas pouco movimentadas, mesmo quando os residentes não dispõem de um itinerário alternativo.

## Conclusões

Para a lista de reparações, a alteração útil mais simples consistiu em considerar o tráfego e o custo antes de ordenar as estradas. Para a lista de auscultações, vale a pena testar a distinção entre as duas estradas da introdução.

Uma segunda medição em Taebla-Kullamaa ajudaria a verificar a projeção. O mesmo se aplica a Märjamaa-Konuvere, onde o modelo prevê pouco risco. Auscultar apenas as estradas sinalizadas pelo modelo dificultaria a deteção dos casos que lhe escapam.

Que parte do próximo percurso da viatura deve passar por estradas que o modelo considera seguras?

## Apêndice: diagnósticos e reprodutibilidade

### Diagnósticos de amostragem do ajuste completo

O procedimento interrompe-se antes de guardar resultados se algum diagnóstico falhar. Verifica todos os parâmetros, incluindo os 2 876 efeitos de coorte, antes de selecionar um subconjunto de amostras para a previsão.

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
<th>Critério</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Divergências</td>
<td>0</td>
<td>0</td>
</tr>
<tr class="even">
<td>R-hat máximo</td>
<td>1.0042</td>
<td>&lt; 1.01</td>
</tr>
<tr class="odd">
<td>ESS mínimo (centro)</td>
<td>671</td>
<td>≥ 400</td>
</tr>
<tr class="even">
<td>ESS mínimo (caudas)</td>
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
<figcaption>Tabela 4: Diagnósticos de amostragem do ajuste completo, realizado em separado do exemplo executado no caderno.</figcaption>
</figure>

### Como reproduzir a análise

Use o [código-fonte do artigo, o ambiente e os dados de dezembro](https://github.com/cetagostini/cetagostini.github.io/tree/main/articles/when_old_roads_look_fine). O ambiente com versões fixas destina-se a macOS em computadores com Apple silicon. Noutras plataformas podem ser necessárias compilações diferentes dos pacotes. Comece na raiz do repositório, com o kernel do artigo e o ambiente do sítio instalados. Carregue as variáveis de ambiente do sítio antes de gerar o documento.

**Para reproduzir as figuras publicadas**, execute o caderno com o ajuste completo guardado. O caderno compara os hashes dos ficheiros de entrada e dos resultados com os valores registados e executa de raiz a demonstração com a amostra menor. Não execute `data.py`: esse script substitui os dados de dezembro por uma nova descarga.

``` sourceCode
I18N_RENDER_ALL=1 conda run -n cetagostini_site quarto render articles/when_old_roads_look_fine/when_old_roads_look_fine.qmd --execute --no-clean
```

**Para repetir o ajuste completo de raiz**, execute o comando seguinte numa cópia separada do repositório. O comando substitui os resultados guardados sem atualizar os valores citados no texto.

``` sourceCode
conda run -n when_old_roads_look_fine python articles/when_old_roads_look_fine/src/run_pipeline.py
```

Um segundo ajuste com a mesma semente sinalizou 208,3 km silenciosos, em vez de 208,0 km. Nesse ajuste, a ordenação pela projeção acrescentou cerca de 36 000 euros face à regra estática, em vez de 32 000 euros. Uma pequena alteração nas pontuações pode bastar para que uma reparação passe a caber no orçamento ou deixe de caber.

### Glossário

- **IRI (Índice Internacional de Irregularidade):** Movimento simulado da suspensão por unidade de distância ao longo de um perfil de estrada medido, em mm/m.
- **Limite crítico:** Limiar rural adotado como referência em função do tráfego e da classe da estrada a que pertence o segmento.
- **Coorte:** Segmentos de uma estrada com o mesmo ano de construção, família de material, campanha de auscultação, região e classe.
- **Calibração:** A recalibração logística relaciona os resultados observados com o logaritmo das odds previstas. Os valores ideais são zero para o termo independente e um para o declive.
- **Pontuação de Brier:** Erro quadrático médio das probabilidades de um evento. Quanto menor a pontuação, melhor.
- **Inferência por substituição do tempo pelo espaço:** Estimar curvas de envelhecimento comparando infraestruturas de idades diferentes num único retrato da rede.

## Referências

1.  Transpordiamet, [*Eesti teeregister* (Registo Rodoviário da Estónia)](https://andmed.eesti.ee/datasets/eesti-teeregister) e [serviço WFS público](https://teeregister.mnt.ee/290424/wfs?service=WFS&version=1.1.0&request=GetCapabilities).
2.  Transpordiamet, *Kattega teede rekonstrueerimise objektide valimine* (Metodologia de seleção de troços de estradas pavimentadas para reconstrução, `KT_025_J7_r1`, 20.12.2021): <https://transpordiamet.ee/media/163/download>
3.  Transpordiamet, portal *Teeregister* e relatórios de estado das estradas: <https://www.transpordiamet.ee/en/node/143>
4.  Mangel e Samaniego (1984). *Abraham Wald’s work on aircraft survivability*. Journal of the American Statistical Association, 79(386), 259–267.
5.  Sayers, Gillespie e Paterson (1986). *Guidelines for Conducting and Calibrating Road Roughness Measurements*. World Bank Technical Paper n.º 46.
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
