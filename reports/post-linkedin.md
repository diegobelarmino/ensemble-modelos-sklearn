# Post para o LinkedIn (rascunho)

> Ajuste os números/links conforme o repositório for publicado. Os valores abaixo vieram da
> execução atual dos notebooks.

---

🚀 Concluí mais um desafio da jornada de IA da Rocketseat: **Ensemble de Modelos com
Scikit-learn**, comparando Bagging, Boosting, Voting e Stacking em classificação e regressão.

📊 **O que eu construí**

- **Classificação — Airline Passenger Satisfaction** (103.904 passageiros no treino):
  baseline de árvore única F1 0,9403 → Bagging 0,9565 → HistGradientBoosting 0,9592 →
  Stacking 0,9601 (acurácia 0,9655, ROC-AUC 0,9950).
- **Regressão — Taxi Price Prediction** (393 corridas no treino): Bagging, AdaBoost,
  Gradient Boosting, Voting e Stacking. No teste, o AdaBoost teve RMSE 6,81 (R² 0,979) e o
  Stacking 7,54 (R² 0,974).

💡 **O achado que mais mudou o projeto**

Na EDA do Taxi, descobri que ~97,7% das corridas seguem exatamente a fórmula
`Base_Fare + Per_Km_Rate × distância + Per_Minute_Rate × duração`. Criei o atributo
`Custo_Estimado` usando só variáveis de entrada e mantive as 9 corridas anômalas do treino
(5 no teste) — removê-las esconderia o problema e viesaria a avaliação. Resultado: os
modelos acertam com erro baixíssimo nas corridas regulares, e o RMSE geral é dominado por
poucos casos de tarifa atípica.

🧪 **Cuidado metodológico**

- Pipeline de pré-processamento com imputação, escala e encoding ajustados **apenas no
  treino** — zero vazamento.
- Hiperparâmetros e variantes escolhidos por validação cruzada; teste avaliado uma única
  vez no final.
- 35 testes (unitários + integridade dos artefatos e notebooks), lint/format e CI em GitHub
  Actions.
- Relatório final gerado automaticamente a partir dos JSONs de resultado, com figuras e
  tabelas reprodutíveis.

📦 Código, notebooks executados e relatório completo:
[github.com/diegobelarmino/ensemble-modelos-sklearn](https://github.com/diegobelarmino/ensemble-modelos-sklearn)

#MachineLearning #ScikitLearn #EnsembleLearning #DataScience #Python #IA #Rocketseat
