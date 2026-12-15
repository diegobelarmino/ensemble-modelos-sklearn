# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

### Adicionado

- Estrutura do projeto, pacote `ensemble_modelos` e testes unitários do pré-processamento e
  das métricas.
- EDA dos datasets Airline Passenger Satisfaction e Taxi Price Prediction.
- Pré-processamento com pipeline ajustado apenas no treino, artefatos em `data/processed/`
  e engenharia do atributo `Custo_Estimado`.
- Notebooks de modelagem com Bagging, Boosting, Voting e Stacking para classificação e
  regressão.
- Persistência padronizada dos resultados em JSON e comparação final com geração automática
  do relatório em `reports/relatorio.md`.
- Teste de independência (qui-quadrado) com V de Cramér na EDA de classificação.
- Testes de integridade dos artefatos versionados, do relatório e da execução dos notebooks
  (35 testes no total).
- Workflow de CI (lint, formatação e testes) e Dependabot; actions `checkout` v7 e
  `setup-python` v7.

## [0.1.0] - 2026-12-15

### Adicionado

- Versão inicial do desafio de Ensemble Learning da Rocketseat.
