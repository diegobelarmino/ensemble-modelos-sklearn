# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev,notebook]"
pytest
ruff check .
ruff format --check .
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda_classificacao_airline.ipynb
```

Os notebooks são executados em ordem numérica (`01` a `12`) pela kernel
`ensemble-modelos`. Os notebooks `04` a `12` dependem dos artefatos gerados pelo `03`
(`data/processed/`).

## Regras

- **Nenhum ajuste no teste.** Imputação, escala, encoding, seleção de hiperparâmetros e escolha
  de variantes usam apenas o treino (via validação cruzada). O teste é avaliado uma única vez
  no final de cada notebook.
- **Não remover outliers do Taxi antes do split.** As corridas anômalas existem no treino e no
  teste; removê-las esconderia o problema. Reporte métricas gerais e restritas às corridas
  regulares (`mascara_regulares`).
- **`Custo_Estimado` usa apenas variáveis de entrada** (`Base_Fare`, `Per_Km_Rate`,
  `Per_Minute_Rate`, distância e duração). Nunca usar `Trip_Price` para criá-lo.
- **`id` e `Unnamed: 0` do Airline são identificadores** e não entram no modelo.
- **Nenhum número à mão no relatório:** `reports/relatorio.md` é gerado pelo notebook `12` a
  partir dos JSONs em `reports/resultados/`.
- **Todo resultado de modelagem é salvo com `salvar_resultado`** para aparecer na comparação
  final.
- Mudança de comportamento em `src/` exige atualização de `tests/`.

## Estrutura

```text
src/ensemble_modelos/
  config.py           caminhos, semente, estilo visual, salvar_figura
  preprocessamento.py limpeza, Custo_Estimado, ColumnTransformers, executar_preprocessamento
  dados.py            leitura dos CSVs limpos e das matrizes transformadas
  avaliacao.py        métricas, validação cruzada, salvar/carregar resultados
  graficos.py         figuras padronizadas dos notebooks
data/raw/             arquivos originais do desafio
data/processed/       CSVs limpos, pré-processadores .joblib e resumo JSON
notebooks/            01–03 EDA/preprocessamento; 04–11 ensembles; 12 comparação final
reports/figuras/      figuras PNG geradas pelos notebooks
reports/resultados/   um JSON por modelo + comparacao_final.csv
reports/relatorio.md  relatório final gerado pelo notebook 12
```
