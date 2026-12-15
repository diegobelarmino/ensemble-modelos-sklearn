import json

import numpy as np
import pytest

from ensemble_modelos import avaliacao


def test_metricas_classificacao_perfeitas():
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = y_true.copy()
    y_proba = y_true.astype(float)
    m = avaliacao.metricas_classificacao(y_true, y_pred, y_proba)
    assert m["acuracia"] == pytest.approx(1.0)
    assert m["precisao"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["brier"] == pytest.approx(0.0)


def test_metricas_classificacao_sem_proba():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 0, 0, 1])
    m = avaliacao.metricas_classificacao(y_true, y_pred)
    assert m["acuracia"] == pytest.approx(0.75)
    assert "roc_auc" not in m


def test_metricas_regressao_perfeitas():
    y = np.array([10.0, 20.0, 30.0])
    m = avaliacao.metricas_regressao(y, y.copy())
    assert m["rmse"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(0.0)
    assert m["medae"] == pytest.approx(0.0)
    assert m["r2"] == pytest.approx(1.0)
    assert m["mape_pct"] == pytest.approx(0.0)


def test_metricas_regressao_erro_conhecido():
    y = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 30.0])
    m = avaliacao.metricas_regressao(y, y_pred)
    assert m["mae"] == pytest.approx(4.0 / 3.0)
    assert m["medae"] == pytest.approx(2.0)
    assert m["rmse"] == pytest.approx(np.sqrt(8.0 / 3.0))


def test_slug_remove_acentos_e_caracteres_especiais():
    esperado = "regressao-gradient-boosting-hgb"
    assert avaliacao.slug("Regressão — Gradient Boosting (HGB)") == esperado


def test_salvar_e_carregar_resultado(tmp_path):
    caminho = avaliacao.salvar_resultado(
        problema="classificacao_airline",
        tecnica="bagging",
        modelo="Bagging Classifier",
        parametros={"n_estimators": 10, "max_depth": None},
        cv={"cv_acuracia_media": 0.9},
        teste={"acuracia": 0.91},
        tempo_treino_s=1.23,
        diretorio=tmp_path,
        observacoes="teste",
        extras={"anotacao": np.int64(3)},
    )
    assert caminho.exists()
    conteudo = json.loads(caminho.read_text(encoding="utf-8"))
    assert conteudo["problema"] == "classificacao_airline"
    assert conteudo["tecnica"] == "bagging"
    assert conteudo["extras"]["anotacao"] == 3
    registros = avaliacao.carregar_resultados(tmp_path)
    assert len(registros) == 1
    assert registros[0]["modelo"] == "Bagging Classifier"


def test_carregar_resultados_diretorio_inexistente(tmp_path):
    assert avaliacao.carregar_resultados(tmp_path / "nao_existe") == []


def test_validacao_cruzada_com_splitter_objeto():
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import KFold, StratifiedKFold

    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    y_bin = rng.integers(0, 2, size=30)
    y_reg = rng.normal(size=30)

    cv_cls = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    m_cls = avaliacao.validar_classificacao_cv(LogisticRegression(), X, y_bin, cv=cv_cls)
    assert m_cls["cv_folds"] == 3
    assert 0 <= m_cls["cv_acuracia_media"] <= 1

    cv_reg = KFold(n_splits=4, shuffle=True, random_state=0)
    m_reg = avaliacao.validar_regressao_cv(Ridge(), X, y_reg, cv=cv_reg)
    assert m_reg["cv_folds"] == 4
    assert "cv_rmse_media" in m_reg
