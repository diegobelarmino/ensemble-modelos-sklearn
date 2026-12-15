# Ensemble de Modelos com Scikit-learn — Classificação e Regressão

[![CI](https://github.com/diegobelarmino/ensemble-modelos-sklearn/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/ensemble-modelos-sklearn/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Resolução completa do **Desafio Ensemble de Modelos — Introdução com Sklearn** da
[Rocketseat](https://app.rocketseat.com.br/): comparação prática de **Bagging, Boosting,
Voting e Stacking** em dois problemas reais — classificação de satisfação de passageiros
aéreos e regressão de preço de corridas de táxi.

O projeto vai além do mínimo pedido: EDA narrada com decisões justificadas, pipeline sem
vazamento ajustado apenas no treino, baselines, busca de hiperparâmetros com validação
cruzada, avaliação única no holdout, persistência padronizada dos resultados, figuras e
relatório final gerado automaticamente a partir dos JSONs de resultado.

📄 **Relatório completo:** [`reports/relatorio.md`](reports/relatorio.md)

## Resultados

### Classificação — Airline Passenger Satisfaction

Melhor modelo por técnica no conjunto de teste (25.976 passageiros):

| Técnica | Modelo | F1 CV | F1 teste | Acurácia teste | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Stacking | Stacking (passthrough=False) | 0,9584 | **0,9601** | **0,9655** | 0,9950 |
| Boosting | HistGradientBoosting Classifier | 0,9588 | 0,9592 | 0,9648 | **0,9956** |
| Voting | Voting Classifier (soft) | 0,9561 | 0,9578 | 0,9635 | 0,9924 |
| Bagging | Bagging (Árvore de Decisão) | 0,9549 | 0,9565 | 0,9624 | 0,9940 |
| Baseline | Árvore de Decisão única | 0,9365 | 0,9403 | 0,9475 | 0,9469 |
| Baseline | Regressão Logística | 0,8531 | 0,8509 | 0,8718 | 0,9256 |

**Leituras principais**

- Todos os ensembles superaram os baselines individuais. O **Stacking** teve o melhor F1
  e a melhor acurácia no teste; o **HistGradientBoosting** ficou muito próximo, com o melhor
  ROC-AUC e menor custo de treino.
- Bagging reduziu a variância da árvore única (F1 0,9403 → 0,9565), e o Boosting capturou
  as interações não lineares que a Regressão Logística não alcança.
- As variáveis mais importantes foram **Online boarding**, **Inflight entertainment** e
  **Seat comfort**, coerentes com a EDA.
- Em produção, o `HistGradientBoosting` (ou o Voting soft, por diversidade) tende a ter
  melhor custo-benefício; o Stacking é o mais caro computacionalmente para um ganho pequeno.

### Regressão — Taxi Price Prediction

Melhor modelo por técnica no conjunto de teste (169 corridas). O RMSE é reportado também
**sem as corridas anômalas** (tarifa acima da fórmula tarifária):

| Técnica | Modelo | RMSE CV | RMSE teste | R² teste | RMSE regulares |
| --- | --- | ---: | ---: | ---: | ---: |
| Boosting | AdaBoost Regressor | 10,5252 | **6,8137** | **0,9786** | 0,4036 |
| Stacking | Stacking (passthrough=False) | 9,4983 | 7,5417 | 0,9738 | 1,4149 |
| Bagging | Bagging (Árvore de Decisão) | 8,4623 | 8,4927 | 0,9668 | 1,7111 |
| Voting | Voting Regressor | 8,3200 | 8,7533 | 0,9647 | **0,2716** |
| Boosting | Gradient Boosting Regressor | 7,5914 | 8,3238 | 0,9681 | 0,7054 |
| Baseline | Árvore de Decisão única | 12,0422 | 11,2935 | 0,9413 | 2,2113 |
| Baseline | Regressão Linear | 14,8727 | 14,4539 | 0,9039 | 9,5863 |
| Baseline | Dummy (média) | 41,6430 | 46,6170 | −0,0000 | 24,4442 |

**Leituras principais**

- **Descoberta da EDA:** ~97,7% das corridas seguem exatamente a fórmula
  `Base_Fare + Per_Km_Rate × Trip_Distance_km + Per_Minute_Rate × Trip_Duration_Minutes`.
  As 9 corridas anômalas do treino (todas com distância > 100 km) e 5 do teste foram
  **mantidas** — removê-las esconderia o problema e viesaria a avaliação. O atributo derivado
  `Custo_Estimado`, construído só com variáveis de entrada, foi decisivo.
- O **AdaBoost Regressor** obteve o melhor RMSE e R² no teste, mas foi menos estável na
  validação cruzada; o **Gradient Boosting** teve o melhor RMSE médio na CV, e o
  **Stacking** (meta-modelo Ridge) ficou logo atrás do AdaBoost no teste.
- O **Voting** deu o melhor erro nas corridas regulares (RMSE 0,2716), mas a média com o
  HuberRegressor suaviza o prêmio de longa distância e piora o RMSE geral.
- A Regressão Linear sofreu com os outliers do treino; o HuberRegressor (base do Voting e
  do Stacking) zera o erro nas corridas regulares, mas paga RMSE alto nas anômalas.

> Diferenças de RMSE no Taxi devem ser lidas com cautela: são 393 linhas de treino e apenas
> 5 corridas anômalas no teste. O relatório detalha essa limitação.

## Datasets

| Dataset | Tarefa | Treino | Teste | Fonte |
| --- | --- | ---: | ---: | --- |
| Airline Passenger Satisfaction | Classificação binária (`satisfaction`) | 103.904 | 25.976 | [Kaggle](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) |
| Taxi Price Prediction | Regressão (`Trip_Price`) | 393 | 169 | [Kaggle](https://www.kaggle.com/datasets/denkuznetz/taxi-price-prediction) |

Os arquivos originais estão em `data/raw/` e os artefatos gerados pelo pré-processamento em
`data/processed/`.

## Estrutura do repositório

```text
ensemble-modelos-sklearn/
├── .github/
│   ├── workflows/ci.yml        lint, formatação e testes
│   └── dependabot.yml
├── data/
│   ├── raw/                    CSVs originais do desafio
│   └── processed/              CSVs limpos, pré-processadores .joblib e resumo JSON
├── notebooks/
│   ├── 01_eda_classificacao_airline.ipynb
│   ├── 02_eda_regressao_taxi.ipynb
│   ├── 03_preprocessamento.ipynb
│   ├── 04_bagging_classificacao.ipynb
│   ├── 05_boosting_classificacao.ipynb
│   ├── 06_voting_classificacao.ipynb
│   ├── 07_stacking_classificacao.ipynb
│   ├── 08_bagging_regressao.ipynb
│   ├── 09_boosting_regressao.ipynb
│   ├── 10_voting_regressao.ipynb
│   ├── 11_stacking_regressao.ipynb
│   └── 12_comparacao_final.ipynb
├── reports/
│   ├── figuras/                28 figuras PNG geradas pelos notebooks
│   ├── resultados/             um JSON por modelo + comparacao_final.csv
│   ├── relatorio.md            relatório final gerado automaticamente
│   └── post-linkedin.md        rascunho de post para compartilhar o projeto
├── scripts/
│   └── executar_notebooks.py   executa todos os notebooks em ordem
├── src/ensemble_modelos/
│   ├── config.py               caminhos, semente, estilo visual
│   ├── preprocessamento.py     limpeza, Custo_Estimado, ColumnTransformers
│   ├── dados.py                leitura dos dados processados
│   ├── avaliacao.py            métricas, CV, persistência de resultados
│   └── graficos.py             figuras padronizadas
├── tests/                      testes unitários e de integridade (artefatos + notebooks)
├── pyproject.toml
├── requirements.txt
├── AGENTS.md
├── CHANGELOG.md
└── LICENSE
```

## Como rodar

Requer Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev,notebook]"
python -m ipykernel install --sys-prefix --name ensemble-modelos --display-name "Python (ensemble-modelos)"

pytest
ruff check .
```

Para executar todos os notebooks em ordem (o `03` gera os artefatos usados pelos demais):

```bash
python scripts/executar_notebooks.py
```

Ou um notebook específico:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03_preprocessamento.ipynb
```

Depois da execução, o relatório é atualizado em `reports/relatorio.md` pelo notebook `12`.

## Metodologia em resumo

1. **EDA** por dataset (`01`, `02`): qualidade dos dados, distribuições, alvo, correlações,
   teste de independência do qui-quadrado com V de Cramér (classificação) e descoberta da
   fórmula tarifária no Taxi; cada decisão de limpeza é justificada.
2. **Pré-processamento** (`03`): `ColumnTransformer` ajustado **apenas no treino** —
   `SimpleImputer(median)` + `StandardScaler` para numéricas, `OrdinalEncoder` explícito
   `[0..5]` para avaliações de serviço, `OneHotEncoder(handle_unknown="ignore")` para
   nominais. Artefatos persistidos em `data/processed/`.
3. **Modelagem** (`04`–`11`): cada notebook treina baselines, ajusta a técnica de ensemble
   com validação cruzada no treino, avalia uma única vez no teste e salva o resultado via
   `salvar_resultado`.
4. **Comparação** (`12`): agrega todos os JSONs, gera os rankings, figuras comparativas e o
   relatório final. Todos os números do relatório vêm dos artefatos — nenhum valor é
   digitado à mão.

## Testes e qualidade

- **35 testes**: 18 unitários (limpeza, engenharia de atributos, ausência de vazamento na
  imputação, robustez a categorias novas, dimensões dos pré-processadores, métricas,
  serialização de resultados e validação cruzada com splitters), 5 de integridade dos
  artefatos versionados e do relatório, e 12 verificações parametrizadas de execução sem
  erros dos notebooks.
- `ruff check` e `ruff format --check` configurados; CI no GitHub Actions em Python
  3.11, 3.12 e 3.13.
- Notebooks executados de ponta a ponta com saídas salvas.

## Auditoria: atendimento ao desafio e comparação com a referência

A tabela abaixo confronta os requisitos do enunciado com o que foi entregue neste repositório
e com o que existe na resolução de referência publicada pela Rocketseat (lida apenas para
auditoria; nenhum código foi copiado):

| Requisito / item | Nosso projeto | Resolução de referência |
| --- | --- | --- |
| EDA de classificação e de regressão | 2 notebooks narrados (`01`, `02`), com hipóteses e decisões justificadas | 2 notebooks exploratórios |
| Notebook de pré-processamento | 1 notebook cobrindo os dois datasets (`03`), fit exclusivo no treino, artefatos em `data/processed/` | 2 notebooks (um por dataset) |
| Modelagem por técnica de ensemble | 8 notebooks (`04`–`11`), um por técnica e tarefa, com baselines, CV, busca de hiperparâmetros e holdout | 8 notebooks (AdaBoost, Bagging, Voting e Stacking × 2 tarefas) |
| Boosting além do AdaBoost | AdaBoost + HistGradientBoosting (classificação) e AdaBoost + GradientBoosting (regressão) | Apenas AdaBoost |
| Comparação consolidada | Notebook `12` + ranking em CSV + relatório automático | Sem comparação consolidada |
| Relatório, figuras e resultados versionados | `reports/relatorio.md`, 28 figuras PNG e 18 resultados JSON | Sem relatório ou figuras versionadas |
| Pacote, testes e CI | `src/ensemble_modelos/`, 35 testes, `ruff` e CI em Python 3.11–3.13 | Apenas notebooks |
| Metodologia sem vazamento | Todo ajuste no treino; teste avaliado uma única vez ao final | Pré-processadores salvos em `.pkl` e avaliação direta |

**Desempenho no mesmo split oficial de teste** (valores da referência extraídos das saídas
publicadas nos notebooks dela):

| Tarefa | Métrica | Referência — melhor valor reportado | Nosso melhor modelo |
| --- | --- | ---: | ---: |
| Classificação (Airline) | Acurácia | 0,9380 (Stacking blending) | **0,9655** (Stacking, `passthrough=False`) |
| Classificação (Airline) | F1 | 0,9291 (Stacking blending) | **0,9601** (Stacking, `passthrough=False`) |
| Regressão (Taxi) | RMSE | 11,593 (Stacking vanilla) | **6,814** (AdaBoost Regressor) |
| Regressão (Taxi) | R² | 0,9382 (Stacking vanilla) | **0,9786** (AdaBoost Regressor) |

Os ganhos vêm de um pipeline ajustado apenas no treino, da engenharia de atributos
`Custo_Estimado` no Taxi, de estimadores base mais fortes (Random Forest e
HistGradientBoosting/GradientBoosting em vez de modelos lineares simples) e da escolha de
hiperparâmetros por validação cruzada — não de copiar a solução de referência.

## Licença

MIT © 2026 Diego Belarmino — veja [`LICENSE`](LICENSE).
