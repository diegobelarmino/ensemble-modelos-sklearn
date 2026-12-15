# Relatório final — Ensemble de Modelos com Scikit-learn

**Desafio Rocketseat · Introdução a Ensemble Learning com Sklearn**
Gerado em 15/12/2026 a partir de `notebooks/12_comparacao_final.ipynb`.

## 1. Resumo executivo

- **Classificação (Airline Passenger Satisfaction):** o melhor modelo no teste foi
  **Stacking (passthrough=False)** (stacking), com F1 =
  **0.9601**, acurácia = **0.9655** e ROC-AUC =
  **0.9950**.
- **Regressão (Taxi Price Prediction):** o melhor modelo no teste foi
  **AdaBoost Regressor** (boosting), com RMSE = **6.814**,
  R² = **0.9786** e MAE = **1.350**. Nas corridas regulares,
  o RMSE cai para **0.404**.
- As duas tarefas confirmam o valor prático dos ensembles: Bagging e Boosting superam
  claramente os baselines individuais, enquanto Voting e Stacking entregam ganhos
  marginais e custam mais tempo de treino quando um dos modelos base já é forte.
- No Taxi, a descoberta da fórmula tarifária (97.7% das corridas seguem
  exatamente `Base_Fare + Per_Km_Rate × distância + Per_Minute_Rate × duração`) foi
  decisiva para a engenharia de atributos e para interpretar os erros.

## 2. Datasets e metodologia

| Dataset | Tarefa | Treino | Teste | Alvo | Observação |
| --- | --- | ---: | ---: | --- | --- |
| Airline Passenger Satisfaction | Classificação binária | 103.904 | 25.976 | `satisfaction` | 43.3% satisfeitos no treino; 310 nulos em `Arrival Delay in Minutes` |
| Taxi Price Prediction | Regressão | 393 | 169 | `Trip_Price` | 97.7% seguem a fórmula tarifária; 9 corridas anômalas no treino |

**Fluxo adotado**

1. **EDA** separada por dataset (`notebooks/01_...` e `02_...`), com decisões de limpeza
   justificadas.
2. **Pré-processamento** (`notebooks/03_preprocessamento.ipynb`): pipeline ajustado
   exclusivamente no treino, com imputação, padronização, one-hot e ordinal encoding.
   Artefatos salvos em `data/processed/` (CSVs limpos, `.joblib` e resumo JSON).
3. **Modelagem** em notebooks separados por técnica e problema, sempre com baseline,
   validação cruzada no treino e avaliação única no teste (holdout).
4. **Comparação final** e geração automática deste relatório.

**Regra de ouro:** o conjunto de teste nunca foi usado para escolher hiperparâmetros ou
variantes — apenas a validação cruzada no treino. O teste aparece somente como estimativa
final de generalização.

## 3. Resultados — Classificação (Airline)

### 3.1 Ranking completo no teste

| Técnica   | Modelo                          |   Acurácia CV |   F1 CV |   Folds CV |   Acurácia teste |   Precisão teste |   Recall teste |   F1 teste | ROC-AUC teste   | PR-AUC teste   |   Tempo (s) |
|:----------|:--------------------------------|--------------:|--------:|-----------:|-----------------:|-----------------:|---------------:|-----------:|:----------------|:---------------|------------:|
| baseline  | Arvore de Decisao (unica)       |        0.9448 |  0.9365 |          5 |           0.9475 |           0.9387 |         0.9419 |     0.9403 | 0.9469          | 0.9097         |      0.6021 |
| baseline  | Regressao Logistica             |        0.8752 |  0.8531 |          5 |           0.8718 |           0.8692 |         0.8334 |     0.8509 | 0.9256          | 0.9305         |      0.3445 |
| bagging   | Bagging (Arvore de Decisao)     |        0.9615 |  0.9549 |          5 |           0.9624 |           0.9716 |         0.9419 |     0.9565 | 0.9940          | 0.9930         |      2.9702 |
| boosting  | HistGradientBoosting Classifier |        0.9649 |  0.9588 |          5 |           0.9648 |           0.976  |         0.943  |     0.9592 | 0.9956          | 0.9949         |      5.0214 |
| boosting  | AdaBoost Classifier             |        0.9426 |  0.933  |          3 |           0.9464 |           0.9472 |         0.9298 |     0.9384 | 0.9902          | 0.9888         |     23.6192 |
| voting    | Voting Classifier (soft)        |        0.9626 |  0.9561 |          5 |           0.9635 |           0.9725 |         0.9435 |     0.9578 | 0.9924          | 0.9915         |      4.8947 |
| voting    | Voting Classifier (hard)        |        0.9634 |  0.957  |          5 |           0.9633 |           0.9731 |         0.9424 |     0.9575 | —               | —              |      3.3923 |
| stacking  | Stacking (passthrough=False)    |        0.9644 |  0.9584 |          3 |           0.9655 |           0.973  |         0.9476 |     0.9601 | 0.9950          | 0.9945         |     14.7208 |
| stacking  | Stacking (passthrough=True)     |        0.9638 |  0.9577 |          3 |           0.9648 |           0.9712 |         0.9478 |     0.9594 | 0.9946          | 0.9942         |     13.2382 |

### 3.2 Melhor modelo por técnica

| Técnica   | Modelo                          |   F1 CV |   F1 teste |   Acurácia teste |   ROC-AUC teste |   Tempo (s) |
|:----------|:--------------------------------|--------:|-----------:|-----------------:|----------------:|------------:|
| stacking  | Stacking (passthrough=False)    |  0.9584 |     0.9601 |           0.9655 |          0.995  |     14.7208 |
| boosting  | HistGradientBoosting Classifier |  0.9588 |     0.9592 |           0.9648 |          0.9956 |      5.0214 |
| voting    | Voting Classifier (soft)        |  0.9561 |     0.9578 |           0.9635 |          0.9924 |      4.8947 |
| bagging   | Bagging (Arvore de Decisao)     |  0.9549 |     0.9565 |           0.9624 |          0.994  |      2.9702 |

### 3.3 Análise

- **Baseline:** o melhor modelo individual de referência foi
  **Arvore de Decisao (unica)**, com F1 = 0.9403 e acurácia =
  0.9475. A árvore única sofre de alta variância e a
  regressão logística não captura as interações não lineares entre as avaliações.
- **Bagging:** o **Bagging (Arvore de Decisao)** elevou o F1 para
  **0.9565** (acurácia 0.9624), mostrando que reduzir
  a variância da árvore faz diferença real.
- **Boosting:** o melhor modelo de boosting foi **HistGradientBoosting Classifier**, com F1 =
  0.9592 e acurácia 0.9648. O
  HistGradientBoosting foi superior ao AdaBoost e também muito mais rápido.
- **Voting:** **Voting Classifier (soft)** obteve F1 =
  0.9578. O soft voting superou o hard voting e assegurou
  robustez por combinar um modelo linear com dois ensembles não lineares.
- **Stacking:** **Stacking (passthrough=False)** alcançou F1 =
  0.9601. O meta-modelo concentrou peso nos modelos não
  lineares, mas o ganho sobre o boosting foi pequeno diante do custo computacional.
- **Conclusão da classificação:** o **Stacking (passthrough=False)** foi o melhor no teste. Para
  produção, um modelo único de boosting bem ajustado (ou um Voting soft, se robustez a
  falha de um algoritmo for prioritária) oferece o melhor custo-benefício. As variáveis
  mais importantes foram **Online boarding**, **Inflight entertainment** e **Seat
  comfort**, consistentes com a EDA.

## 4. Resultados — Regressão (Taxi)

### 4.1 Ranking completo no teste

| Técnica   | Modelo                       |   RMSE CV |   R² CV |   RMSE teste |   MAE teste |   MedAE teste |   R² teste |   RMSE (regulares) |   MAE (regulares) |   MAPE (%) |   Tempo (s) |
|:----------|:-----------------------------|----------:|--------:|-------------:|------------:|--------------:|-----------:|-------------------:|------------------:|-----------:|------------:|
| baseline  | Arvore de Decisao (unica)    |   12.0422 |  0.9042 |      11.2935 |      2.1461 |        0.2563 |     0.9413 |             2.2113 |            0.5969 |     1.7402 |      0.0017 |
| baseline  | Regressao Linear             |   14.8727 |  0.871  |      14.4539 |      8.6733 |        5.827  |     0.9039 |             9.5863 |            7.3684 |    20.4168 |      0.0008 |
| baseline  | Dummy (media)                |   41.643  | -0.0146 |      46.617  |     26.5532 |       20.4445 |    -0      |            24.4442 |           20.4219 |    63.0189 |      0.0004 |
| bagging   | Bagging (Arvore de Decisao)  |    8.4623 |  0.957  |       8.4927 |      2.3401 |        1.0361 |     0.9668 |             1.7111 |            1.1819 |     3.4359 |      0.0606 |
| boosting  | AdaBoost Regressor           |   10.5252 |  0.9348 |       6.8137 |      1.35   |        0.2087 |     0.9786 |             0.4036 |            0.2835 |     1.2673 |      0.1543 |
| boosting  | Gradient Boosting Regressor  |    7.5914 |  0.9671 |       8.3238 |      1.6337 |        0.2361 |     0.9681 |             0.7054 |            0.3888 |     1.2299 |      0.1583 |
| voting    | Voting Regressor             |    8.32   |  0.9543 |       8.7533 |      1.4299 |        0.1376 |     0.9647 |             0.2716 |            0.1811 |     0.9255 |      0.4101 |
| stacking  | Stacking (passthrough=False) |    9.4983 |  0.9436 |       7.5417 |      2.0262 |        0.7885 |     0.9738 |             1.4149 |            0.9887 |     2.7949 |      4.0089 |
| stacking  | Stacking (passthrough=True)  |   10.0387 |  0.9376 |       7.5934 |      2.5415 |        1.2321 |     0.9735 |             1.9267 |            1.5384 |     4.0777 |      1.685  |

### 4.2 Melhor modelo por técnica

| Técnica   | Modelo                       |   RMSE CV |   RMSE teste |   R² teste |   RMSE (regulares) |   Tempo (s) |
|:----------|:-----------------------------|----------:|-------------:|-----------:|-------------------:|------------:|
| boosting  | AdaBoost Regressor           |   10.5252 |       6.8137 |     0.9786 |             0.4036 |      0.1543 |
| stacking  | Stacking (passthrough=False) |    9.4983 |       7.5417 |     0.9738 |             1.4149 |      4.0089 |
| bagging   | Bagging (Arvore de Decisao)  |    8.4623 |       8.4927 |     0.9668 |             1.7111 |      0.0606 |
| voting    | Voting Regressor             |    8.32   |       8.7533 |     0.9647 |             0.2716 |      0.4101 |

### 4.3 Análise

- **Achado estrutural:** 97.7% das corridas do treino seguem exatamente a
  fórmula `Base_Fare + Per_Km_Rate × distância + Per_Minute_Rate × duração`. As
  9 corridas anômalas do treino (todas com distância acima de 100 km) foram
  mantidas; o teste tem 5 corridas nesse regime. Isso cria um piso
  de erro para modelos que aprendem apenas a fórmula — e explica por que o RMSE geral é
  dominado por poucos casos.
- **Baselines:** o Dummy (média) teve RMSE = 46.617 e R² = -0.000;
  a árvore única teve RMSE = 11.294 e R² = 0.9413. A Regressão
  Linear foi puxada pelos outliers do treino e teve RMSE geral de
  14.454 (RMSE de
  9.586
  nas corridas regulares). Já o HuberRegressor, modelo linear robusto usado como base no
  Voting e no Stacking, ignora os desvios anômalos e erra praticamente zero nas corridas
  regulares — mas paga RMSE alto no regime de longa distância.
- **Bagging:** **Bagging (Arvore de Decisao)** atingiu RMSE =
  8.493 e R² = 0.9668. As
  árvores capturam o regime de longa distância e superam os baselines.
- **Boosting:** **AdaBoost Regressor** foi o melhor boosting, com RMSE =
  6.814 e R² = 0.9786.
- **Voting:** **Voting Regressor** obteve RMSE =
  8.753 e RMSE regular de
  0.272. A média com o HuberRegressor suaviza o
  prêmio de longa distância e piora o RMSE geral em relação às árvores, embora estabilize
  as corridas regulares.
- **Stacking:** **Stacking (passthrough=False)** alcançou RMSE =
  7.542, R² = 0.9738 e
  RMSE regular de 1.415. O meta-modelo Ridge
  aprendeu a dar peso quase nulo ao Huber e combinar Random Forest e Gradient Boosting,
  superando levemente os modelos de árvore usados como base no teste.
- **Conclusão da regressão:** o **AdaBoost Regressor** foi o melhor no teste. Porém, a
  validação cruzada mostrou que o ranking é sensível a poucos casos anômalos — o melhor
  modelo no teste não foi o mais estável na CV. Em produção, vale comparar AdaBoost,
  Stacking e Gradient Boosting em novas amostras e preferir o modelo mais simples que
  atenda ao requisito de erro. Todos os modelos têm erro muito baixo nas corridas
  regulares; a diferença de RMSE geral vem de apenas 5 corridas
  anômalas do teste.

## 5. Comparação entre as técnicas de ensemble

| Técnica | Como funciona | Força principal | Limitação observada |
| --- | --- | --- | --- |
| **Bagging** | Múltiplas amostras bootstrap + média/voto | Reduz variância de modelos instáveis | Base única pode ser insuficiente; custo cresce com nº de estimadores |
| **Boosting** | Modelos sequenciais que corrigem erros | Alta precisão; captura não linearidades | Sensível a overfitting e mais lento; hiperparâmetros importam |
| **Voting** | Combina modelos diversos por voto/média | Diversidade e robustez; simples | Ganho limitado se um base já domina; pesos fixos |
| **Stacking** | Meta-modelo aprende a combinar bases | Pode superar qualquer base individual | Custo computacional alto e risco de overfitting em bases pequenas |

## 6. Limitações e cuidados

- O dataset Taxi é pequeno (393 linhas de treino), o que torna as estimativas de erro
  sensíveis a poucos casos extremos. A validação cruzada reduz, mas não elimina, essa
  limitação.
- As corridas anômalas do Taxi foram mantidas de propósito para não viesar a avaliação.
  Se o objetivo de negócio fosse prever apenas corridas regulares, um tratamento específico
  do regime de longa distância deveria ser definido com os stakeholders.
- No Airline, os dados são de satisfação autorreportada e podem refletir padrões do período
  em que foram coletados; a validação temporal (treinar no passado e testar no futuro) não
  foi possível com o split fornecido.
- O teste do Taxi tem apenas 5 corridas anômalas; qualquer conclusão
  sobre esse regime deve ser interpretada com cautela.

## 7. Reprodutibilidade

Os notebooks foram executados na ordem `01` a `12`; os resultados ficam em
`reports/resultados/`, as figuras em `reports/figuras/` e este relatório em
`reports/relatorio.md`.

**Artefatos gerados:** 28 figuras, 18 resultados JSON
e 12 notebooks.
