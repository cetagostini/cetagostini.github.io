# Quando as estradas velhas parecem estar bem: modelação da deterioração rodoviária com PyMC Dims

> Um modelo bayesiano hierárquico por troços de deterioração rodoviária construído com PyMC 6.5 (pymc.dims) e nutpie sobre o Registo Rodoviário aberto da Estónia, auditado em 63,335 segmentos rodoviários não vistos de 2026.

By Carlos Trujillo

Source: https://cetagostini.github.io/pt/articles/when_old_roads_look_fine/when_old_roads_look_fine.html

## Introdução

Um registo de manutenção rodoviária está cheio de armadilhas silenciosas. Abra o Registo Rodoviário público da Estónia numa manhã qualquer e pode obter a irregularidade da superfície medida a laser para cada troço de 100 metros da rede nacional pavimentada. Ordene a tabela pela idade do pavimento ou pelo volume de camiões pesados e os números em bruto oferecem-lhe duas conclusões tentadoras: os pavimentos mais velhos mal se tornam mais irregulares, e as autoestradas com o tráfego pesado mais intenso são as estradas mais regulares do país.

Ambos os padrões são reais no ficheiro e ambos são falsos enquanto física. Os corredores pesados parecem regulares porque o Estado os constrói com camadas mais robustas e os repavimenta cedo. As superfícies com trinta anos ainda de pé no registo parecem calmas porque os troços de desgaste rápido foram repavimentados há anos e voltaram a entrar na tabela com idade zero. O registo instantâneo regista como a Estónia gere a sua rede, a par de qualquer degradação física que tenha sobrevivido tempo suficiente para ser medida.

Isto cria uma dor de cabeça prática para quem gere um orçamento fixo de reparações. Duas secções de estrada podem apresentar quase a mesma leitura de irregularidade no ficheiro de hoje enquanto seguem trajetórias muito distintas: uma medida este verão após oito anos tranquilos num troço secundário, a outra medida um ano antes num troço local mais jovem que se tornou irregular rapidamente. Uma ordenação estática pela irregularidade trata-as como idênticas.

Neste artigo construo um modelo bayesiano hierárquico de deterioração sobre o Registo Rodoviário público da Estónia utilizando o **PyMC 6.5** e a sua API consciente das dimensões **`pymc.dims`**, amostrado com **`nutpie`**. O fluxo de trabalho extrai seis camadas WFS em direto e a metodologia oficial de reconstrução da Transpordiamet, obriga as taxas de desgaste a manterem-se estritamente positivas, testa honestamente a generalização transversal em **63,335 segmentos não vistos da vaga de auscultação de 2026**, projeta toda a rede de 126,933 segmentos para **2031** e verifica o que um orçamento de reparação de €50 milhões compra depois de separar de forma limpa a economia do tráfego da previsão da deterioração.

*(Tudo o que se segue é um protótipo exploratório construído a partir de um único registo instantâneo público descarregado em dezembro de 2026. O seu âmbito e os seus limites estão reunidos em [Considerações](#considerations).)*

## Resumo rápido

Este artigo percorre cinco passos, dos dados geográficos públicos à análise de decisão:

- **Tabela nacional de ativos:** A junção de seis camadas WFS em direto do Registo Rodoviário da Estónia produz **126,933** segmentos pavimentados modelados de 100 m (**12,582 km**), com 100% de cobertura de irregularidade (IRI), família de pavimento, ano de construção, volume de tráfego (AADT), histórico de empolamento por geada, região e classe de estrada.
- **Porque falham os ajustes ingénuos:** Os registos transversais confundem o envelhecimento do pavimento com a política de manutenção e a sobrevivência, levando modelos de árvores flexíveis a prever que um terço da rede fica mais regular ao envelhecer cinco anos.
- **Estrutura consciente das dimensões em `pymc.dims`:** Modelar o desgaste ao longo de cinco dimensões nomeadas (`family`, `region`, `road_class`, `stretch`, `segment`) com uma hierarquia centrada por troço de construção resolve a não identificabilidade ao nível do segmento individual e amostra 63,598 segmentos de treino em menos de 50 segundos (`0` divergências, `max R-hat = 1.005`).
- **Separação honesta das afirmações:** Uma auditoria fora da amostra na **vaga de 2026** não vista avalia a deteção de irregularidade e a calibração baseadas em covariáveis (`slope = 1.04` vs `0.68` em OLS e `0.65` em LightGBM). Essa auditoria verifica a generalização transversal; não testa diretamente as projeções plurianuais para 2031 nem a regra de carteira de €50M.
- **O que o modelo acrescenta:** Num orçamento de €50M, passar da ordenação apenas por irregularidade para o benefício por euro ponderado pelo tráfego produz a maior parte do ganho económico (de €8.8M para €13.16M em custos evitados para o utilizador a 5 anos). As contribuições distintas do modelo bayesiano são detetar **184.6 km de estradas de risco silencioso** aceitáveis no ficheiro de hoje (92% das quais estradas nacionais locais), deslocar capital marginal para troços de desgaste mais rápido e fornecer probabilidades calibradas para direcionar a carrinha de auscultação no próximo verão.

## O que a Estónia publica sobre as suas estradas

Poucas agências nacionais de transportes expõem dados sobre o estado dos ativos com resolução de 100 metros através de um serviço de mapas aberto \[1\]. Através do serviço WFS público da Transpordiamet (`teeregister.mnt.ee/290424/wfs`), qualquer pessoa pode consultar seis camadas e juntá-las ao longo do sistema nacional de endereçamento rodoviário (número da estrada, faixa de rodagem e intervalo quilométrico):

1.  **`ms:n_tasas`** — Índice de Irregularidade Internacional medido a laser (IRI, em mm/m) para cada secção nacional pavimentada de 100 m, além da data da auscultação e da geometria EPSG:3301 \[5\].
2.  **`ms:n_kate`** — material de revestimento e ano de construção (`kataasta`).
3.  **`ms:n_liiklussagedus`** — tráfego médio diário anual (AADT) dividido em ligeiros de passageiros/carrinhas (`SAPA`), camiões rígidos e autocarros (`VAAB`), e conjuntos pesados camião-reboque (`AR`).
4.  **`ms:n_kulmakerked`** — intervalos cartografados de danos por empolamento por geada.
5.  **`ms:n_mnta_haldus`** — região de gestão (`Ida-Eesti`, `Lääne-Eesti`, `Lõuna-Eesti`, `Põhja-Eesti`).
6.  **`ms:n_liigitus`** — classe oficial de estrada nacional (`main`, `secondary`, `local`).

Os limites oficiais de aviso, os limites críticos, os preços unitários de repavimentação (€/m², sem IVA) e as tabelas de custos para o utilizador rodoviário (€/veículo-km por IRI) provêm diretamente da metodologia de reconstrução `KT_025_J7_r1` da Transpordiamet \[2\]. Para estradas rurais, os grupos de manutenção `C1` a `C4` fixam limites críticos de irregularidade entre `3.0 mm/m` nos corredores principais movimentados e `4.5 mm/m` nas estradas locais calmas. Ultrapassar o limite crítico significa que é necessário planear intervenção.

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

Todas as contagens reconciliam-se com exatidão antes de começar a modelação. A extração WFS em bruto contém **126,936** segmentos; excluindo três segmentos históricos em calçada (`munakivitee`), restam **126,933** segmentos pavimentados (**12,582.1 km**), sem qualquer covariável em falta.

| Métrica | Valor |
|----|---:|
| Segmentos nacionais pavimentados modelados (100 m) | 126,933 (3 de calçada excluídos) |
| Comprimento da rede modelada | 12,582.1 km |
| Cobertura de covariáveis (pavimento, idade, tráfego, região, classe) | 100.0% |
| Vagas de auscultação: 2023 / 2024 / 2025 (partição de treino) | 429 / 439 / 62,730 (total 63,598) |
| Vaga de auscultação: 2026 (auditoria em amostra reservada) | 63,335 |
| Acima do limite crítico oficial de IRI na auscultação | 8.91% (8.60% em ≤2025; 9.23% em 2026) |

Código

``` sourceCode
fig = plot_network_map(df)
plt.show()
```

    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.
    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-network-map-output-2.png" class="img-fluid figure-img" />
<figcaption>Figura 1: Rede rodoviária nacional pavimentada da Estónia (126,933 segmentos, 12,582 km), desenhada diretamente a partir dos pontos médios dos segmentos WFS e colorida pelo IRI medido dividido pelo limite crítico oficial de cada segmento.</figcaption>
</figure>

Um detalhe permanece invisível num mapa estático: a cadência de auscultação. As carrinhas a laser da Transpordiamet cobrem aproximadamente metade da rede nacional em cada verão. Metade das leituras no registo instantâneo de dezembro de 2026 provém do verão de 2026 e a outra metade de 2025 (com 868 segmentos ainda datados de 2023 ou 2024). Um registo rodoviário é sempre um mosaico de verões de auscultação distintos, e o asfalto continua a envelhecer depois de a carrinha seguir viagem.

## Porque é que as estradas velhas parecem estar bem no registo

Suponha que inspecionamos os 63,598 segmentos de treino (vagas `<= 2025`) da forma habitual: representar graficamente a irregularidade em função da idade do pavimento por material, e a irregularidade em função do tráfego de veículos pesados.

Código

``` sourceCode
fig = plot_naive_paradox(train)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-naive-paradox-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 2: Dois padrões enganadores no registo estático. Esquerda: a mediana do IRI medido por idade do pavimento achata ao longo das décadas nas superfícies geridas. Direita: os decis com maior tráfego são as estradas mais regulares da Estónia.</figcaption>
</figure>

Durante a Segunda Guerra Mundial, Abraham Wald examinou mapas de buracos de bala em aviões que regressavam e assinalou que os analistas estavam a estudar os sobreviventes \[4\]. A tabela rodoviária da Estónia tem a mesma geometria de seleção. Uma secção que se deteriora depressa é fresada e repavimentada, voltando a entrar no ficheiro com idade zero e uma irregularidade fresca perto de `0.8 mm/m`. Um pavimento que sobrevive trinta anos sem repavimentação pertence desproporcionadamente a solos estáveis, cargas mais ligeiras ou padrões locais mais tolerantes. Entretanto, os corredores de mercadorias mais movimentados são construídos com sub-bases estruturais mais profundas e asfalto mastique pétreo (`killustikmastiksasfalt`), sendo reparados antes que a irregularidade suba.

Qualquer regressão sem restrições ou árvore com gradient boosting treinada diretamente neste registo absorve essa política de gestão como se fosse desgaste físico. Pergunte-lhe o que acontece se um troço ficar sem manutenção durante mais cinco anos e um modelo de árvores prevê alegremente que muitas estradas ficam mais regulares por si sós. Aprendizes mais flexíveis não conseguem curar um problema estrutural de identificação; o próprio modelo tem de codificar aquilo que o ficheiro estático esconde.

## Um modelo de desgaste consciente das dimensões em `pymc.dims`

Três factos do domínio restringem o espaço de trajetórias plausíveis antes de o MCMC extrair uma única amostra:

1.  **Os pavimentos não se regeneram sem reparação.** As taxas de desgaste têm de ser estritamente positivas.
2.  **Os materiais partem de patamares diferentes.** O asfalto mastique pétreo e o betão asfáltico denso são aplicados perto de `0.8 mm/m`, ao passo que as misturas estabilizadas com betume e a gravilha com tratamento superficial começam mais irregulares.
3.  **As estradas constroem-se em troços, não em cubos isolados de 100 metros.** Segmentos adjacentes de 100 m pavimentados no mesmo ano e na mesma estrada partilham subleito, lote de mistura e drenagem.

Esse terceiro ponto resolve uma armadilha estatística subtil. Protótipos anteriores colocavam um efeito aleatório latente \eta_i em cada segmento individual de 100 m (N = 1 observação por parâmetro latente). Com apenas uma medição por segmento, \eta_i por segmento compete diretamente com o ruído de observação \sigma\_{f(i)}, criando cristas bimodais e mistura lenta do MCMC. Agrupar segmentos por **troço de construção** (número da estrada \times ano de construção \times família de pavimento \times vaga de auscultação: **2,844 troços** no treino e **5,242** em toda a rede, mediana de **11 segmentos por troço**) separa de forma limpa a variação de irregularidade dentro do troço (\sigma\_{f}) do temperamento entre troços (s\_\eta).

Para cada troço de construção g com família f_g, região r_g, classe de estrada c_g, idade a_g e contagem logarítmica padronizada de veículos pesados h_g:

\text{wear}\_{10,g} = \exp\\\big(r_0 + r\_{\text{fam}}\[f_g\] + u\_{\text{reg}}\[r_g\] + u\_{\text{cls}}\[c_g\] + \beta\_{\text{heavy}}\\ h_g\big)

\mu_g = \log\\\Big(\text{iri0}\[f_g\] + \text{wear}\_{10,g} \cdot \left(\frac{a_g}{10}\right)^{\gamma}\Big)

\theta_g \sim \mathcal{N}(\mu_g,\\ s\_\eta), \qquad \log(\text{IRI}\_i) \sim \mathcal{N}\\\big(\theta\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i,\\ \sigma\[f_i\]\big)

Duas escolhas de parametrização fazem o NUTS voar aqui:

- **Escalonamento da idade a 10 anos (`age / 10`)** centra \log(a_g / 10) perto de zero, quebrando a forte colinearidade entre o log-desgaste base r_0 e o expoente de lei de potência \gamma.
- **Médias centradas por troço (`theta_stretch ~ Normal(mu_stretch, s_eta)`)** tiram partido do facto de cada troço conter ~11–22 segmentos em média. As 63,598 leituras de segmentos fixam `theta_stretch` diretamente, deixando os parâmetros globais (`iri0`, `r0`, `u_cls`, `b_heavy`, `gamma`) ortogonais e rápidos de amostrar.

Escrever este modelo em **`pymc.dims` do PyMC 6.5** (`import pymc.dims as pmd`) torna explícitos todos os cinco eixos estruturais (`family`, `region`, `road_class`, `stretch` e `segment`), de modo que as restrições de soma nula (`core_dims`) e a indexação entre níveis se mantêm autodocumentadas sem manipulação manual de dimensões.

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

Na partição completa de treino de **63,598 segmentos** (`2,000` amostras \times `4` cadeias, `1,500` passos de afinação), o `nutpie` conclui em **46.8 segundos** com **0 divergências**, **`max R-hat = 1.005`** e **`min bulk ESS = 558`** em todos os parâmetros globais.

### O que 63,598 segmentos de treino ensinaram à posterior

Todos os parâmetros globais do ajuste de treino completo são apresentados abaixo, incluindo o empolamento por geada, as cinco famílias de pavimento, as quatro regiões de gestão e as três classes de estrada.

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
<th>Parâmetro</th>
<th>Média</th>
<th>DP</th>
<th>ESS (bulk)</th>
<th>R-hat</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>IRI base novo: asfalto mastique (SMA)</td>
<td>0.802</td>
<td>0.067</td>
<td>1,322</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>IRI base novo: betão asfáltico</td>
<td>0.779</td>
<td>0.062</td>
<td>629</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>IRI base novo: mistura estabilizada</td>
<td>1.285</td>
<td>0.119</td>
<td>1,196</td>
<td>1.005</td>
</tr>
<tr class="even">
<td>IRI base novo: betão de xisto betuminoso*</td>
<td>1.139</td>
<td>0.322</td>
<td>2,699</td>
<td>1.001</td>
</tr>
<tr class="odd">
<td>IRI base novo: gravilha revestida</td>
<td>1.097</td>
<td>0.174</td>
<td>1,529</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Log-desgaste por classe: corredores principais</td>
<td>-0.849</td>
<td>0.150</td>
<td>576</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Log-desgaste por classe: estradas secundárias</td>
<td>+0.156</td>
<td>0.071</td>
<td>761</td>
<td>1.002</td>
</tr>
<tr class="even">
<td>Log-desgaste por classe: estradas nacionais locais</td>
<td>+0.693</td>
<td>0.087</td>
<td>579</td>
<td>1.003</td>
</tr>
<tr class="odd">
<td>Log-desgaste regional: Ida-Eesti (Leste)</td>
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
<td>Log-desgaste regional: Lõuna-Eesti (Sul)</td>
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
<td>Log-desgaste por veículos pesados (por DP de log AADT pesado)</td>
<td>-0.249</td>
<td>0.018</td>
<td>2,807</td>
<td>1.001</td>
</tr>
<tr class="even">
<td>Desvio de empolamento por geada no log-IRI (+1 se sinalizado)</td>
<td>+0.060</td>
<td>0.008</td>
<td>9,370</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>Expoente da curva de idade (gamma)</td>
<td>0.397</td>
<td>0.024</td>
<td>833</td>
<td>1.003</td>
</tr>
<tr class="even">
<td>Dispersão do temperamento entre troços (s_eta)</td>
<td>0.318</td>
<td>0.005</td>
<td>9,427</td>
<td>1.000</td>
</tr>
<tr class="odd">
<td>DP do log-IRI dentro do troço (betão asfáltico)</td>
<td>0.277</td>
<td>0.001</td>
<td>17,605</td>
<td>1.001</td>
</tr>
</tbody>
</table>
<figcaption>Tabela 1: Resumo da posterior dos parâmetros globais ajustados nos 63,598 segmentos de treino (vagas &lt;= 2025, 2,000 amostras x 4 cadeias via nutpie).</figcaption>
</figure>

*\*O betão histórico de cinzas de xisto betuminoso da era soviética na Estónia (`põlevkivituhkbetoon`) não tem nenhum segmento com menos de 20 anos no registo, o que explica a sua maior incerteza no patamar base (`SD = 0.32`).*

Código

``` sourceCode
fig = plot_prior_vs_posterior(draws)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-prior-vs-posterior-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 3: Prior versus posterior nos parâmetros em que os dados e a física divergem (tráfego pesado e curvatura da idade), juntamente com a hierarquia confirmada de classes de estrada e o efeito positivo do empolamento por geada.</figcaption>
</figure>

Quatro conclusões sobressaem de imediato:

- **A classe de estrada domina as diferenças regionais.** Assim que `road_class` entra explicitamente, as estradas nacionais locais (`u_cls = +0.69`) acumulam irregularidade cerca de **4.7 vezes mais depressa** do que os corredores principais (`u_cls = -0.85`), mantendo iguais o material do pavimento, a idade e o tráfego. As diferenças regionais estreitam-se consideravelmente (`Lõuna-Eesti` mais alta com `+0.065`, `Põhja-Eesti` mais baixa com `-0.040`).
- **Duas priors perderam a discussão com os dados, às claras.** Colocámos uma prior positiva moderada no tráfego pesado (`Normal(+0.2, 0.3)`), refletindo a física das cargas por eixo; 63,598 segmentos empurraram `b_heavy` para **`-0.249`**. Centrámos o expoente de idade `gamma` num desgaste linear (`1.0`); a sobrevivência achatou-o para **`0.397`**. Ambos os números medem a política ativa de manutenção da Estónia dentro do registo. Manter `wear_10` estritamente positivo garante que, mesmo com `b_heavy < 0`, o modelo nunca prevê que a negligência regenera uma estrada, e o `gamma` achatado torna as nossas projeções de desgaste limites inferiores conservadores.
- **O empolamento por geada é claramente positivo.** Os segmentos que intersetam a camada de empolamento por geada da Transpordiamet situam-se **`+0.060`** acima na escala log-IRI (cerca de **+6.2%** mais irregulares, `ESS = 9,370`, `R-hat = 1.00`).
- **O temperamento entre troços separa-se do ruído por segmento.** A dispersão entre troços `s_eta = 0.318` (`ESS = 9,427`) e o ruído dentro do troço `sigma = 0.255–0.277` (`ESS > 17,000`) convergem de forma limpa, sem qualquer patologia de crista.

## Duas estradas, um número, probabilidades diferentes

Como transformamos um ajuste transversal numa projeção prospetiva da irregularidade para **2031** (cinco anos após o registo de 2026)? Como \log(\text{IRI}\_i) é gaussiano dada a log-irregularidade do troço \theta_g, o resíduo de temperamento de cada troço de construção \eta_g = \theta_g - \mu_g tem uma **posterior Normal conjugada exata em forma fechada** dados todos os segmentos de 100 m observados \\y_i\\\_{i \in g} nesse troço:

v_g = \left(\frac{1}{s\_\eta^2} + \sum\_{i \in g}\frac{1}{\sigma\_{f(i)}^2}\right)^{-1}, \qquad m_g = v_g \sum\_{i \in g}\frac{y_i - \mu\_{\text{det},i}}{\sigma\_{f(i)}^2}, \qquad \eta_g \mid \mathbf{y}\_g \sim \mathcal{N}(m_g, v_g).

Condicionar em todo o troço dilui ruídos pontuais do laser num segmento individual, ao mesmo tempo que capta troços que se desgastaram invulgarmente depressa para a sua idade e classe. Para qualquer ano-alvo t posterior ao ano de auscultação t_i, ancoramos cada segmento na sua irregularidade medida \text{IRI}\_i e somamos um desgaste incremental estritamente positivo:

\text{IRI}\_i(t) = \text{IRI}\_i + \exp\\\big(\eta\_{g(i)} + \beta\_{\text{frost}}\\\text{frost}\_i\big)\\\text{wear}\_{10,i} \left\[\left(\frac{a_i + (t - t_i)}{10}\right)^{\gamma} - \left(\frac{a_i}{10}\right)^{\gamma}\right\].

Veja o que essa equação revela em dois segmentos reais locais de betão asfáltico no grupo de manutenção `C3` (limite crítico oficial `3.8 mm/m`), com irregularidade quase idêntica no registo de hoje (`3.16` vs `3.17 mm/m`) e tráfego diário comparável (`709` vs `640` veículos/dia):

Código

``` sourceCode
fig = plot_twin_roads(fc_df, draws, enc, oid_a=15029570, oid_b=13657627)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-twin-roads-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 4: Dois segmentos reais locais de betão asfáltico do Grupo C3 com irregularidade praticamente idêntica no ficheiro (3.16 vs 3.17 mm/m). A idade, o histórico do troço e a data da auscultação geram trajetórias divergentes para 2031; a posterior exprime essa diferença como 6% versus 85% de probabilidade de ultrapassar 3.8 mm/m.</figcaption>
</figure>

| Segmento | Estrada | Família e classe | IRI no ficheiro | Ano da auscultação | Idade | Extensão do troço | Veículos/dia | Intervalo de 80% em 2031 | P(\> 3.8 até 2031) |
|----|----|----|---:|---:|---:|---:|---:|----|---:|
| A | `20170 Märjamaa-Konuvere tee` | Betão asfáltico (local) | 3.16 | 2026 | 8 anos | 3 segs. | 709 | 3.59–3.77 | **6%** |
| B | `16136 Taebla-Kullamaa tee` | Betão asfáltico (local) | 3.17 | 2025 | 5 anos | 9 segs. | 640 | 3.78–3.96 | **85%** |

O mérito pertence ao mecanismo certo. A distribuição posterior não *cria* o fosso entre estas duas estradas, nem decide por si só que uma equipa de pavimentação deva rumar a Taebla-Kullamaa amanhã. Três factos físicos presentes no registo criam a diferença: o Segmento B atingiu `3.17` em apenas cinco anos num troço de nove segmentos que está irregular para a sua idade, e a sua leitura a laser já tem mais um ano (seis anos de desgaste até 2031 em vez de cinco). O modelo traduz esses factos em **6% versus 85% de probabilidade** de ultrapassar o limiar crítico. A decisão de enviar ou não uma equipa de reparação para uma das estradas continua a depender do custo de reparação e do valor do tráfego, que entram mais adiante.

Em toda a rede modelada, **1,275.9 km** apresentam pelo menos 50% de probabilidade de ultrapassar o seu limite crítico até 2031. Desse total, **184.6 km** ainda parecem aceitáveis no ficheiro de hoje. Esses 184.6 quilómetros silenciosos são invisíveis para qualquer regra que espere que uma estrada ultrapasse o seu limiar antes de a sinalizar.

## Auditoria em 63,335 estradas não vistas de 2026

Antes de confiar em qualquer probabilidade, verifique o que podemos testar diretamente. O modelo acima foi ajustado estritamente em segmentos medidos em **2025 ou antes** (`63,598` segmentos). Nenhuma medição de irregularidade da **vaga de auscultação de 2026** (`63,335` segmentos) entrou no treino.

Sejamos precisos quanto ao que esta amostra reservada de 2026 testa e quanto ao que **não** testa:

- **O que testa:** Dadas apenas as covariáveis (família de pavimento, idade, região, classe de estrada, tráfego pesado e indicador de geada, **sem** observar a irregularidade de 2026 nem atualizar o temperamento do troço \eta_g), quão bem prevê cada modelo a irregularidade, constrói intervalos de incerteza de 80%, calibra probabilidades de limiar e ordena estradas não vistas para inspeção?
- **O que não testa:** **Não** valida as probabilidades longitudinais a cinco anos para 2031 apresentadas acima (faltam medições repetidas ao longo de vários anos dos mesmos segmentos de 100 m no registo WFS público), e **não** valida a ordenação de carteira de benefício por euro de €50M abaixo.

Duas referências padrão realizam exatamente o mesmo exame de 2026 com exatamente as mesmas variáveis: uma regressão **OLS** log-linear (com desvios-padrão residuais por família) e um conjunto **LightGBM** dotado de todas as vantagens práticas (um regressor de mediana L1 dedicado, regressores de quantis 10 e 90 separados para intervalos de 80% e um classificador binário dedicado alimentado com o limite crítico oficial `iri_crit`).

### Coerência versus exatidão numa estrada reservada

Antes do quadro completo de avaliação dos 63,335 segmentos, inspecione um único segmento reservado de 2026 (`22252 Lohkva-Kabina-Vanamõisa tee`, mistura estabilizada local, idade 41, limite crítico `3.8`, IRI medido em 2026 de `3.82`).

Código

``` sourceCode
fig = plot_dot_vs_shape(audit_df, draws, enc, oid=15066018)
plt.show()
```

    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-dot-vs-shape-output-2.png" class="img-fluid figure-img" />
<figcaption>Figura 5: Uma estrada não vista de 2026 (22252 Lohkva-Kabina-Vanamõisa tee, limite crítico 3.8, valor real 3.82). O modelo de percentil 90 do LightGBM atinge 4.13 (acima de 3.8), enquanto o seu classificador binário separado indica apenas 6.3% de probabilidade de ultrapassar 3.8. A posterior bayesiana produz todos os resumos a partir de uma única distribuição conjunta.</figcaption>
</figure>

Olhe com atenção para o que esta figura prova e para o que não prova. Os três métodos chegam perto da mesma mediana (`2.88` a `2.98 mm/m`), pelo que este exemplo demonstra **consistência interna**, e não maior exatidão pontual. O modelo de percentil 90 do LightGBM coloca o extremo superior do seu intervalo de 80% em **`4.13 mm/m`** (bem acima de `3.8`, o que matematicamente exige uma probabilidade de cauda superior a 10% acima de `3.8`), mas o seu classificador separado devolve **`6.3%`**. Coser modelos separados para estimativas pontuais, quantis e probabilidades de limiar permite que esses modelos se contradigam entre si. No modelo bayesiano, a mediana (`2.91`), o intervalo de 80% e a probabilidade de limiar (`28.5%`) são todos lidos de uma única densidade preditiva simulada, pelo que não podem discordar.

### Quadro completo de avaliação da amostra reservada de 2026

Ao longo dos **63,335** segmentos não vistos de 2026, os três modelos de previsão separam-se segundo linhas claras:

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
<th>Modelo</th>
<th>MAE (IRI)</th>
<th>Cobertura de 80%</th>
<th>Brier (crít.)</th>
<th>Declive calib.</th>
<th>Regeneração a 5 anos</th>
<th>Captura crít. top-10%</th>
<th>Custo top-10% (P × tráfego)</th>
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
<figcaption>Tabela 2: Auditoria fora da amostra de 2026 em 63,335 segmentos não vistos (apenas covariáveis). A regeneração contrafactual a 5 anos mede a proporção de segmentos previstos como ficando mais regulares quando a idade aumenta 5 anos.</figcaption>
</figure>

Código

``` sourceCode
fig = plot_2026_audit(audit_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-2026-audit-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 6: Auditoria na vaga reservada de 2026 (63,335 segmentos). Esquerda: curvas de fiabilidade face à diagonal ideal. O modelo bayesiano hierárquico por troços mantém um declive de calibração próximo da unidade (1.04 vs 0.68 em OLS e 0.65 em LightGBM) sem achatar na cauda superior, embora a sua ordenada na origem fique ligeiramente acima porque os troços com igual ponderação são, em média, mais irregulares do que as autoestradas ponderadas por segmento. Direita: proporção do custo excedentário medido de 2026 para os utilizadores capturada ao inspecionar por P(critical) × AADT.</figcaption>
</figure>

Leia o quadro de avaliação com honestidade, com todos os seus prós e contras:

1.  **O declive de calibração é onde a hierarquia compensa de imediato.** O OLS (`slope = 0.68`) e o LightGBM (`slope = 0.65`) achatam na cauda superior porque tratam 63,598 segmentos correlacionados de 100 m distribuídos por 2,844 troços como observações independentes. O nosso modelo hierárquico por troços sabe que troços não vistos acarretam dispersão entre troços `s_eta = 0.32`, mantendo um declive de calibração logística próximo da unidade (**`1.04`**) e assegurando **`82.0%`** de cobertura empírica nos seus intervalos de 80% (face a **`69.8%`** no LightGBM). A sua curva situa-se ligeiramente abaixo da diagonal em nível porque os troços com igual ponderação são, em média, mais irregulares do que os longos troços de autoestrada.
2.  **O MAE por segmento e o Brier mostram um compromisso real.** O OLS alcança um MAE por segmento (`0.651` vs `0.712`) e um Brier (`0.0768` vs `0.0806`; diferença emparelhada `+0.0038 ± 0.0003`) ligeiramente mais baixos, enquanto o modelo bayesiano supera ligeiramente o LightGBM no Brier (`-0.0006 ± 0.0003`), na deteção de segmentos críticos (`30.8%` vs `28.1%`) e em ambas as ordenações de captura de custos. Porque é que o OLS bate ligeiramente o modelo bayesiano no MAE bruto por segmento? Porque a nossa hierarquia por troços pondera igualmente cada um dos 2,844 troços ao estimar os efeitos globais, ao passo que os longos troços regulares de autoestrada contêm muito mais segmentos de 100 m do que os troços locais curtos e irregulares. O OLS pondera igualmente cada linha de 100 m, favorecendo o MAE ponderado por segmento à custa de probabilidades excessivamente confiantes.
3.  **O envelhecimento contrafactual separa os modelos.** Acrescente cinco anos à idade de cada segmento de 2026 mantendo todas as outras covariáveis fixas: **o LightGBM prevê que 33.3% da rede fica mais regular** (`delta_5yr < 0`), reproduzindo fielmente o viés de sobrevivência do registo de treino. Tanto o OLS log-linear como o nosso modelo bayesiano preveem **0.0% de regeneração**, permitindo o modelo bayesiano relógios de desgaste específicos por troço em vez de um único declive log-linear global.
4.  **A ordenação de inspeções sobrevive ao contacto com os custos medidos de 2026.** Com um orçamento de inspeção de 10% ordenado por `P(critical) × traffic` e avaliado estritamente face ao custo excedentário medido de 2026 para os utilizadores rodoviários (usando a Tabela 5 oficial da Transpordiamet), a lista bayesiana captura **30.0%** do custo excedentário da vaga (vs **26.0%** para LightGBM, **31.8%** para OLS e **10.0%** para uma escala aleatória). Mesmo ordenando apenas por `P(critical)` não ponderado, captura **23.9%** do custo excedentário medido para os utilizadores e **30.8%** dos segmentos verdadeiramente críticos.

## Gastar €50 milhões: separar a economia do tráfego da previsão

Passar de auditar a irregularidade de hoje para gastar um orçamento de reparação a cinco anos introduz uma regra de decisão diferente. Ao abrigo da `KT_025_J7_r1`, os preços de repavimentação escalam consoante a classe de tráfego, de **€19/m²** (`7 m` de largura, camada ligeira) em estradas abaixo de 500 veículos/dia até **€52/m²** (`9 m` de largura, SMA) acima de 6,000 veículos/dia. Um pavimento irregular aumenta os custos de combustível, pneus, manutenção e tempo de viagem para cada veículo; a Tabela 5 da Transpordiamet avalia um conjunto pesado camião-reboque (`AR`) em **€1.248/km** a IRI 5.0 face a **€1.104/km** a IRI 1.0 (**+13.1%** por quilómetro).

Para isolar o que o modelo bayesiano de deterioração acrescenta, e evitar confundir inferência bayesiana com aritmética elementar de custo-benefício, comparamos **quatro** formas de gastar os mesmos **€50 milhões**:

1.  **Pior primeiro (IRI do ficheiro):** ordenar pela irregularidade medida no registo.
2.  **Limiar primeiro:** dar prioridade aos segmentos que já ultrapassaram o seu limite crítico, dos mais irregulares para os menos irregulares.
3.  **Benefício estático / EUR (IRI do ficheiro × tráfego):** ordenar pelo custo evitado para o utilizador a 5 anos por euro de reparação assumindo que a irregularidade atual do ficheiro permanece congelada. Esta referência utiliza economia do tráfego *sem* qualquer modelo de deterioração.
4.  **Benefício bayesiano / EUR (posterior 2026–2031):** ordenar pelo custo esperado evitado para o utilizador a 5 anos por euro de reparação, calculado em média sobre o leque posterior ancorado de 2026–2031 de cada segmento.

Código

``` sourceCode
fig = plot_budget_frontier(frontier_df)
plt.show()
```

    findfont: Failed to find font weight semibold for DejaVu Sans, now using 700.

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-budget-frontier-output-2.png" class="img-fluid figure-img" />
<figcaption>Figura 7: Custo esperado evitado para os utilizadores rodoviários a 5 anos em orçamentos de reparação até €100M segundo quatro ordenações (preços e tabela de custos para o utilizador da KT_025_J7_r1). Incluir a referência estática de benefício por euro revela que a valorização do tráfego explica a maior parte do ganho face à ordenação do pior para o melhor.</figcaption>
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
<th>Regra de ordenação</th>
<th>km repavimentados</th>
<th>AADT médio</th>
<th>Benefício a 5 anos (posterior)</th>
<th>Benefício a 5 anos (verif. estática)</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Pior primeiro (IRI do ficheiro)</td>
<td>317.9</td>
<td>341</td>
<td>€8.78M</td>
<td>€8.56M</td>
</tr>
<tr class="even">
<td>Limiar primeiro (acima do crítico, mais irregular)</td>
<td>317.8</td>
<td>342</td>
<td>€8.78M</td>
<td>€8.57M</td>
</tr>
<tr class="odd">
<td>Benefício estático / EUR (IRI do ficheiro x tráfego)</td>
<td>238.9</td>
<td>1,095</td>
<td>€13.16M</td>
<td>€12.68M</td>
</tr>
<tr class="even">
<td>Benefício bayesiano / EUR (posterior 2026-2031)</td>
<td>237.2</td>
<td>1,130</td>
<td>€13.20M</td>
<td>€12.67M</td>
</tr>
</tbody>
</table>
<figcaption>Tabela 3: O que €50 milhões compram segundo quatro ordenações, avaliadas tanto sob a posterior de 2026–2031 como (enquanto verificação não circular) sob custos para o utilizador com IRI constante do ficheiro.</figcaption>
</figure>

Incluir a referência estática de benefício por euro mantém a conclusão honesta:

- **A maior parte do salto económico vem da valorização do tráfego, não do MCMC.** Passar de uma ordenação baseada apenas na irregularidade (`317.9 km` com média de `341` veículos/dia, **€8.78M** em custos evitados) para o benefício estático por euro (`238.9 km` com média de `1,095` veículos/dia, **€13.16M**) captura quase todo o ganho principal. Qualquer análise que compare uma pontuação bayesiana ponderada pelo tráfego apenas com a irregularidade não ponderada do ficheiro atribuiria erradamente a ponderação do tráfego à modelação bayesiana.
- **O que o modelo bayesiano acrescenta por cima é cirúrgico e específico.** Avaliada na posterior de 2026–2031, a ordenação bayesiana adianta-se ligeiramente para **€13.20M** (`237.2 km`, elevando o tráfego médio diário para **`1,130`** veículos/dia) ao antecipar troços mais jovens e de desgaste mais rápido que ainda não atingiram o pico no ficheiro atual. Avaliada no IRI estático constante (a verificação não circular), mantém-se praticamente empatada com o ótimo estático (`€12.67M` vs `€12.68M`), o que significa que a priorização prospetiva quase não sacrifica retorno imediato.

## Onde vivem os quilómetros silenciosos e para onde enviar a carrinha de auscultação

A contribuição mais incisiva do modelo à escala da rede é trazer à superfície os **184.6 km de risco silencioso**: segmentos que se situam abaixo do seu limite crítico oficial no registo atual, mas apresentam pelo menos 50% de probabilidade posterior de o ultrapassar até 2031.

Código

``` sourceCode
fig = plot_silent_and_van(fc_df)
plt.show()
```

<figure class="quarto-float quarto-float-fig figure">
<img src="when_old_roads_look_fine_files/figure-html/fig-silent-and-van-output-1.png" class="img-fluid figure-img" />
<figcaption>Figura 8: Esquerda: distribuição exata dos 184.6 quilómetros de risco silencioso (aceitáveis hoje, risco ≥50% até 2031) por classe de estrada nacional. Direita: pontuação de prioridade da carrinha de auscultação, destacando segmentos limítrofes, com maior tráfego e medições mais antigas, onde uma nova passagem a laser mais altera as decisões de planeamento.</figcaption>
</figure>

| Classe de estrada | Rede modelada (km) | ≥50% crítico até 2031 (km) | ≥50% crítico, sensibilidade `b_heavy = 0` (km) | Risco silencioso: aceitável hoje, ≥50% até 2031 (km) | Quota de km silenciosos |
|----|---:|---:|---:|---:|---:|
| Corredores principais (`põhimaanteed`) | 1,795.4 | 4.7 | 5.0 | **0.4** | **0.2%** |
| Estradas secundárias (`tugimaanteed`) | 2,329.3 | 109.2 | 109.9 | **14.3** | **7.7%** |
| Estradas nacionais locais (`kõrvalmaanteed`) | 8,457.4 | 1,162.0 | 1,154.1 | **169.9** | **92.1%** |
| **Total** | **12,582.1** | **1,275.9** | **1,269.0** | **184.6** | **100.0%** |

Cada coluna soma 100%. Os corredores principais como a Estrada 1 (Tallinn–Narva) e a Estrada 4 (Via Baltica) contribuem com **0.4 km** (0.2%) do subconjunto de risco silencioso e **4.7 km** do comprimento total de risco elevado em 2031. Esse número mal se mexe (`5.0 km`) mesmo quando desligamos por completo o termo protetor `b_heavy`, porque os corredores principais se situam atualmente muito abaixo dos seus limites de irregularidade. Quase toda a bolsa de risco silencioso (**99.8%**, ou **184.2 km**) encontra-se um nível abaixo, nas estradas alimentadoras locais e secundárias (`169.9 km` locais, `14.3 km` secundárias).

Importa marcar aqui uma fronteira antes de traduzir mapas de irregularidade em afirmações sobre logística ou defesa europeia: **a irregularidade da superfície (IRI) não é resiliência estrutural de um corredor.** Uma pontuação baixa de IRI numa autoestrada principal diz-lhe que o asfalto proporciona hoje uma condução suave; não lhe diz se pontes, aquedutos ou sub-bases de pavimento conseguem suportar colunas militares pesadas contínuas ou absorver tráfego pesado desviado sem fissurar. O que este modelo *mostra* de facto é onde a deterioração superficial se acumula fora das vias troncais, na rede alimentadora que liga depósitos, explorações agrícolas, fábricas e itinerários de desvio.

Por fim, a incerteza calibrada orienta tanto a medição como a reparação. Como metade do registo tem pelo menos uma época de auscultação de antiguidade, podemos pontuar cada segmento com uma heurística explícita de incerteza de decisão (distinta de um valor esperado formal da informação amostral, EVSI, que exigiria modelar toda a otimização futura de reparações), definida por:

\text{van\\priority}\_i = p_i(1 - p_i) \cdot \text{AADT}\_i \cdot L_i \cdot \big(1 + 0.5\\\text{staleness}\_i\big),

onde p_i é a probabilidade crítica do segmento em 2031, L_i é o comprimento do segmento em km e \text{staleness}\_i = 2026 - t_i. O termo p_i(1 - p_i) atinge o máximo em casos limítrofes 50/50 e anula-se quando uma estrada está claramente segura ou claramente degradada. O mapa resultante à direita na figura acima tem um aspeto muito diferente do mapa inicial de irregularidade: a carrinha de auscultação vai onde uma medição nova pode inverter uma decisão ativa num troço movimentado, em vez de reconfirmar estradas que todos já sabem estar degradadas.

## Considerações

Cinco limites balizam todos os números deste protótipo:

- **O espaço substitui o tempo.** O WFS público disponibiliza apenas a leitura a laser mais recente de cada segmento, e não o arquivo histórico de auscultações repetidas. As taxas de desgaste são inferidas transversalmente entre idades e agregadas dentro dos troços de construção. Validar trajetórias longitudinais plurianuais exige o arquivo multivaga da Transpordiamet.
- **Os leques ancorados mostram incerteza paramétrica do desgaste, não volatilidade de passeio aleatório.** A projeção para 2031 mantém fixo o IRI inicial medido de cada segmento e propaga a incerteza nos parâmetros globais e no temperamento do troço \eta_g. Como troços longos (40–70 segmentos) fixam \eta_g de forma apertada, as suas bandas de taxa de desgaste são estreitas; choques meteorológicos anuais ou ciclos de gelo-degelo não modelados alargariam as dispersões reais em 2031.
- **O viés de sobrevivência torna conservador o risco prospetivo.** As estradas que se degradam depressa saem da amostra por repavimentação, achatando \gamma para `0.40` e empurrando `b_heavy` para terreno negativo (`-0.25`). Os totais de risco elevado e de risco silencioso para 2031 devem ser lidos como limites inferiores daquilo que uma rede sem manutenção enfrentaria.
- **A auditoria de 2026 valida a deteção transversal, não as previsões de 2031 nem os orçamentos de €50M.** Reservar a vaga não vista de 2026 comprova uma calibração limpa (`slope = 1.04`) e física sem regeneração em segmentos não vistos apenas a partir de covariáveis. A calibração de previsões plurianuais permanece por testar sem vagas longitudinais, e a fronteira de €50M avaliada pela posterior pontua a ordenação bayesiana sob a sua própria posterior (razão pela qual reportamos também a pontuação com IRI estático lado a lado).
- **Economia simplificada e âmbito limitado à superfície.** Os custos usam preços unitários e tabelas de custos para o utilizador da `KT_025_J7_r1` sem agrupamento de empreitadas, atrasos por desvios, capacidade de carga medida por defletómetro de impacto ou registos de inspeção de pontes.

## Conclusões

1.  **Os registos estáticos de ativos registam a política de manutenção a par do desgaste físico.** Tomar pelo valor facial o registo rodoviário aberto da Estónia sugere que os camiões pesados alisam o asfalto e que os pavimentos velhos deixam de envelhecer, levando o gradient boosting sem restrições a prever que um terço da rede se regenera em cinco anos.
2.  **A estrutura hierárquica em `pymc.dims` resolve tanto a identificabilidade como a calibração.** Colocar o temperamento ao nível do troço de construção em cinco dimensões nomeadas (`family`, `region`, `road_class`, `stretch`, `segment`) elimina a não identificabilidade ao nível do segmento individual, converge em 47 segundos com `nutpie` (`max R-hat = 1.005`, `0` divergências) e produz probabilidades bem calibradas em vagas não vistas (`slope = 1.04` vs `0.68` em OLS e `0.65` em LightGBM).
3.  **Separar a economia do tráfego da previsão.** Num orçamento de reparação de €50M, valorizar o tráfego através do benefício estático por euro produz a maior parte do ganho face à ordenação apenas por irregularidade (de €8.78M para €13.16M); o valor distinto do modelo de deterioração reside em detetar **184.6 km de segmentos de risco silencioso** (92% em estradas nacionais locais), antecipar troços de desgaste mais rápido e orientar inspeções a laser em casos limítrofes.
4.  **A transparência é infraestrutura reutilizável.** A Estónia publica dados abertos sobre pavimentos suficientes para construir e auditar todo este pipeline em público, e a mesma estrutura em três partes (um patamar base por material, um relógio de desgaste estritamente positivo e temperamento ao nível da coorte) transfere-se de forma limpa para qualquer frota de ativos físicos inspecionada periodicamente.

## Apêndice: diagnósticos e reprodutibilidade

### Diagnósticos de amostragem do ajuste completo

| Métrica | Valor |
|----|----|
| Segmentos de treino (vagas `<= 2025`) | 63,598 em 2,844 troços |
| Amostrador | `nutpie` (4 cadeias × 2,000 amostras, 1,500 afinação) |
| Tempo de execução real (Apple Silicon) | 46.8 s |
| Transições divergentes | 0 |
| Pior R-hat (todos os parâmetros globais) | 1.005 |
| ESS bulk mínimo (todos os parâmetros globais) | 558 (`r0`) |

### Pipeline de reprodutibilidade

Todas as camadas em bruto provêm do serviço WFS público da Transpordiamet (`teeregister.mnt.ee/290424/wfs`) e da metodologia `KT_025_J7_r1` (2021), descarregados em dezembro de 2026:

``` sourceCode
python articles/when_old_roads_look_fine/src/data.py          # WFS GeoJSON layers -> estonia_roads.parquet
python articles/when_old_roads_look_fine/src/run_pipeline.py  # pymc.dims fit, 2026 audit, 2031 forecast, €50M frontier
quarto render articles/when_old_roads_look_fine/when_old_roads_look_fine.qmd --execute
```

### Glossário

- **IRI (Índice de Irregularidade Internacional):** Oscilação vertical da suspensão medida a laser por unidade de distância, em mm/m; o asfalto novo de autoestrada situa-se perto de `0.8`, enquanto os limites críticos variam entre `3.0` e `4.5`.
- **Limite crítico:** Limiar oficial de irregularidade por grupo de manutenção (`C1`–`C4`) que sinaliza que deve ser planeada reconstrução ou repavimentação.
- **Troço (coorte de construção):** Segmentos contíguos que partilham número de estrada, ano de construção, família de pavimento e vaga de auscultação.
- **Declive de calibração:** Declive de recalibração logística que liga os log-odds previstos aos resultados observados (`1.0` é ideal; `< 1.0` sinaliza excesso de confiança).
- **Pontuação de Brier:** Erro quadrático médio das probabilidades previstas de eventos; quanto mais baixo, melhor.
- **Inferência espaço-por-tempo:** Estimar curvas de envelhecimento comparando ativos mais jovens e mais velhos num único registo instantâneo quando não existem históricos longitudinais.

## Referências

1.  Transpordiamet, *Eesti teeregister* (Registo Rodoviário da Estónia), conjunto de dados aberto e serviço WFS público (`teeregister.mnt.ee/290424/wfs`). Portal de Dados Abertos da Estónia: <https://andmed.eesti.ee/datasets/eesti-teeregister>
2.  Transpordiamet, *Kattega teede rekonstrueerimise objektide valimine* (Metodologia de seleção de objetos para reconstrução de estradas pavimentadas, `KT_025_J7_r1`, 20.12.2021): <https://transpordiamet.ee/media/163/download>
3.  Transpordiamet, portal *Teeregister* e relatórios de estado das estradas: <https://www.transpordiamet.ee/en/node/143>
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
