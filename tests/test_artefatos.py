"""Testes de integridade dos artefatos versionados e da execução dos notebooks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ensemble_modelos.avaliacao import carregar_resultados
from ensemble_modelos.config import RAIZ
from ensemble_modelos.dados import (
    carregar_airline_processado,
    carregar_matrizes,
    carregar_preprocessador,
    carregar_taxi_processado,
)
from ensemble_modelos.preprocessamento import ALVO_AIRLINE, ALVO_TAXI, COLUNA_CUSTO_ESTIMADO

NOTEBOOKS = RAIZ / "notebooks"
REPORTS = RAIZ / "reports"
DATA_PROCESSED = RAIZ / "data" / "processed"


def test_artefatos_airline_processados():
    treino, teste = carregar_airline_processado()
    assert treino.shape == (103904, 23)
    assert teste.shape == (25976, 23)
    assert treino.isna().sum().sum() == 0
    assert teste.isna().sum().sum() == 0
    assert set(treino[ALVO_AIRLINE].unique()) <= {0, 1}
    assert set(teste[ALVO_AIRLINE].unique()) <= {0, 1}
    assert "Unnamed: 0" not in treino.columns
    assert "id" not in treino.columns

    pre = carregar_preprocessador("airline")
    x_treino, x_teste, y_treino, y_teste, _, features = carregar_matrizes("airline")
    assert x_treino.shape == (103904, 27)
    assert x_teste.shape == (25976, 27)
    assert len(features) == 27
    assert len(np.unique(y_treino)) == 2
    assert len(np.unique(y_teste)) == 2
    assert np.isfinite(x_treino).all()
    assert np.isfinite(x_teste).all()
    assert pre.get_feature_names_out().shape == (27,)


def test_artefatos_taxi_processados():
    treino, teste = carregar_taxi_processado()
    assert treino.shape == (393, 12)
    assert teste.shape == (169, 12)
    assert treino.isna().sum().sum() == 0
    assert teste.isna().sum().sum() == 0
    assert COLUNA_CUSTO_ESTIMADO in treino.columns
    assert COLUNA_CUSTO_ESTIMADO in teste.columns

    for base in (treino, teste):
        esperado = (
            base["Base_Fare"]
            + base["Per_Km_Rate"] * base["Trip_Distance_km"]
            + base["Per_Minute_Rate"] * base["Trip_Duration_Minutes"]
        )
        np.testing.assert_allclose(base[COLUNA_CUSTO_ESTIMADO], esperado, rtol=1e-9)
        assert base[ALVO_TAXI].gt(0).all()

    x_treino, x_teste, y_treino, y_teste, _, features = carregar_matrizes("taxi")
    assert x_treino.shape == (393, 19)
    assert x_teste.shape == (169, 19)
    assert len(features) == 19
    assert y_treino.shape == (393,)
    assert y_teste.shape == (169,)
    assert np.isfinite(x_treino).all()
    assert np.isfinite(x_teste).all()


def test_resumo_preprocessamento_consistente():
    resumo = json.loads(
        (DATA_PROCESSED / "resumo_preprocessamento.json").read_text(encoding="utf-8")
    )
    assert resumo["airline"]["n_features"] == 27
    assert resumo["taxi"]["n_features"] == 19
    assert resumo["airline"]["linhas_treino"] == 103904
    assert resumo["taxi"]["linhas_teste"] == 169
    assert resumo["airline"]["ausentes_treino_antes"] == 310


def test_resultados_cobrem_todas_as_tecnicas():
    registros = carregar_resultados()
    assert len(registros) == 18

    problemas = {"classificacao_airline", "regressao_taxi"}
    tecnicas = {"baseline", "bagging", "boosting", "voting", "stacking"}
    for problema in problemas:
        do_problema = [r for r in registros if r["problema"] == problema]
        assert {r["tecnica"] for r in do_problema} == tecnicas
        for registro in do_problema:
            assert registro["cv"]
            assert registro["teste"]
            assert registro["tempo_treino_s"] >= 0
            assert all(
                np.isfinite(valor)
                for chave, valor in registro["teste"].items()
                if isinstance(valor, (int, float))
            )

    classificacao = [r for r in registros if r["problema"] == "classificacao_airline"]
    regressao = [r for r in registros if r["problema"] == "regressao_taxi"]
    assert all("f1" in r["teste"] and "acuracia" in r["teste"] for r in classificacao)
    assert all("rmse" in r["teste"] and "r2" in r["teste"] for r in regressao)
    assert all("rmse_regulares" in r["teste"] for r in regressao)
    assert (REPORTS / "resultados" / "comparacao_final.csv").exists()
    tabela = pd.read_csv(REPORTS / "resultados" / "comparacao_final.csv")
    assert len(tabela) == 18
    assert {"tecnica", "modelo", "f1", "rmse"} <= set(tabela.columns)


def test_relatorio_final_e_documentacao():
    relatorio = (REPORTS / "relatorio.md").read_text(encoding="utf-8")
    assert relatorio.startswith("# Relatório final")
    for secao in (
        "## 1. Resumo executivo",
        "## 3. Resultados — Classificação (Airline)",
        "## 4. Resultados — Regressão (Taxi)",
        "## 7. Reprodutibilidade",
    ):
        assert secao in relatorio
    assert "Stacking" in relatorio
    assert "AdaBoost" in relatorio
    assert "97.7%" in relatorio

    for arquivo in ("README.md", "LICENSE", "CHANGELOG.md", "AGENTS.md", "pyproject.toml"):
        assert (RAIZ / arquivo).exists()


@pytest.mark.parametrize("caminho", sorted(NOTEBOOKS.glob("*.ipynb")), ids=lambda p: p.name)
def test_notebook_executado_sem_erros(caminho: Path):
    notebook = json.loads(caminho.read_text(encoding="utf-8"))
    celulas_codigo = [celula for celula in notebook["cells"] if celula["cell_type"] == "code"]
    assert celulas_codigo, f"{caminho.name} não tem células de código"
    for celula in celulas_codigo:
        assert celula.get("execution_count") is not None, f"célula não executada em {caminho.name}"
        for saida in celula.get("outputs", []):
            assert saida.get("output_type") != "error", (
                f"erro em {caminho.name}: {saida.get('ename')} — {saida.get('evalue')}"
            )
