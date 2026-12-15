"""Métricas, validação cruzada e persistência padronizada dos resultados."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import cross_validate

from .config import RESULTADOS


def _para_python(valor: Any) -> Any:
    """Converte tipos numpy e caminhos para estruturas serializáveis em JSON."""
    if isinstance(valor, dict):
        return {str(chave): _para_python(v) for chave, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_para_python(v) for v in valor]
    if isinstance(valor, np.generic):
        return valor.item()
    if isinstance(valor, np.ndarray):
        return valor.tolist()
    if isinstance(valor, Path):
        return str(valor)
    return valor


def slug(texto: str) -> str:
    """Gera um identificador seguro para nomes de arquivo."""
    sem_acentos = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", sem_acentos.lower()).strip("-")


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def metricas_classificacao(y_true, y_pred, y_proba=None) -> dict[str, float]:
    """Acurácia, precisão, recall, F1, ROC-AUC, PR-AUC e Brier para classificação binária."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    metricas = {
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "precisao": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        metricas["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        metricas["pr_auc"] = float(average_precision_score(y_true, y_proba))
        metricas["brier"] = float(brier_score_loss(y_true, y_proba))
    return metricas


def metricas_regressao(y_true, y_pred, mascara_regulares=None) -> dict[str, float]:
    """RMSE, MAE, MedAE, R² e MAPE (%).

    Se ``mascara_regulares`` for informada, acrescenta RMSE/MAE restritos às
    corridas regulares (útil no Taxi, onde uma fração pequena tem tarifa atípica).
    """
    from sklearn.metrics import (
        mean_absolute_error,
        mean_absolute_percentage_error,
        median_absolute_error,
        r2_score,
        root_mean_squared_error,
    )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metricas = {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
    }
    if mascara_regulares is not None:
        mascara = np.asarray(mascara_regulares, dtype=bool)
        metricas["rmse_regulares"] = float(
            root_mean_squared_error(y_true[mascara], y_pred[mascara])
        )
        metricas["mae_regulares"] = float(mean_absolute_error(y_true[mascara], y_pred[mascara]))
    return metricas


# ---------------------------------------------------------------------------
# Validação cruzada
# ---------------------------------------------------------------------------
def validar_classificacao_cv(modelo, X, y, cv=5) -> dict[str, float]:
    """Validação cruzada estratificada com acurácia, F1 e ROC-AUC."""
    resultado = cross_validate(
        modelo,
        X,
        y,
        cv=cv,
        scoring={"acuracia": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
        return_train_score=False,
        error_score="raise",
    )
    saida: dict[str, float] = {}
    for chave in ("acuracia", "f1", "roc_auc"):
        valores = resultado[f"test_{chave}"]
        saida[f"cv_{chave}_media"] = float(np.mean(valores))
        saida[f"cv_{chave}_dp"] = float(np.std(valores))
    saida["cv_folds"] = int(cv.get_n_splits()) if hasattr(cv, "get_n_splits") else int(cv)
    return saida


def validar_regressao_cv(modelo, X, y, cv=5) -> dict[str, float]:
    """Validação cruzada K-fold com RMSE, MAE e R²."""
    resultado = cross_validate(
        modelo,
        X,
        y,
        cv=cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        return_train_score=False,
        error_score="raise",
    )
    saida: dict[str, float] = {}
    for chave in ("rmse", "mae", "r2"):
        valores = resultado[f"test_{chave}"]
        if chave in ("rmse", "mae"):
            valores = -valores
        saida[f"cv_{chave}_media"] = float(np.mean(valores))
        saida[f"cv_{chave}_dp"] = float(np.std(valores))
    saida["cv_folds"] = int(cv.get_n_splits()) if hasattr(cv, "get_n_splits") else int(cv)
    return saida


# ---------------------------------------------------------------------------
# Persistência dos resultados
# ---------------------------------------------------------------------------
def salvar_resultado(
    problema: str,
    tecnica: str,
    modelo: str,
    parametros: dict[str, Any],
    cv: dict[str, Any],
    teste: dict[str, Any],
    tempo_treino_s: float,
    diretorio: Path | None = None,
    observacoes: str | None = None,
    extras: dict[str, Any] | None = None,
) -> Path:
    """Salva um resultado em JSON dentro de ``reports/resultados``."""
    diretorio = Path(diretorio) if diretorio else RESULTADOS
    diretorio.mkdir(parents=True, exist_ok=True)
    registro = {
        "problema": problema,
        "tecnica": tecnica,
        "modelo": modelo,
        "parametros": parametros,
        "cv": cv,
        "teste": teste,
        "tempo_treino_s": float(tempo_treino_s),
        "data_execucao": datetime.now().isoformat(timespec="seconds"),
        "observacoes": observacoes,
    }
    if extras:
        registro["extras"] = extras
    registro = _para_python(registro)
    caminho = diretorio / f"{slug(problema)}__{slug(tecnica)}__{slug(modelo)}.json"
    with open(caminho, "w", encoding="utf-8") as arquivo:
        json.dump(registro, arquivo, ensure_ascii=False, indent=2)
    return caminho


def carregar_resultados(diretorio: Path | None = None) -> list[dict[str, Any]]:
    """Lê todos os resultados JSON salvos pelos notebooks de treinamento."""
    diretorio = Path(diretorio) if diretorio else RESULTADOS
    if not diretorio.exists():
        return []
    registros = []
    for caminho in sorted(diretorio.glob("*.json")):
        if caminho.name == "comparacao_final.csv":
            continue
        with open(caminho, encoding="utf-8") as arquivo:
            registros.append(json.load(arquivo))
    return registros
