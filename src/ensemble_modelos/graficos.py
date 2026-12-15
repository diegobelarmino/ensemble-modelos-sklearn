"""Figuras padronizadas usadas pelos notebooks de modelagem."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from .config import PALETA, salvar_figura


def grafico_matriz_confusao(
    y_true,
    y_pred,
    titulo: str,
    nome_arquivo: str,
    rotulos: tuple[str, str] = ("Neutro/Insatisfeito", "Satisfeito"),
):
    """Matriz de confusão com contagens e proporção por linha."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=rotulos,
        yticklabels=rotulos,
        linewidths=1,
        linecolor="white",
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(titulo)
    ax.set_xlabel("Predição")
    ax.set_ylabel("Real")
    salvar_figura(fig, nome_arquivo)
    return fig


def grafico_curvas_classificacao(
    y_true,
    probabilidades: dict[str, np.ndarray],
    titulo: str,
    nome_arquivo: str,
):
    """Curvas ROC e Precision-Recall para um ou mais modelos."""
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5))
    for nome, proba in probabilidades.items():
        RocCurveDisplay.from_predictions(y_true, proba, name=nome, ax=eixos[0])
        PrecisionRecallDisplay.from_predictions(y_true, proba, name=nome, ax=eixos[1])
    eixos[0].plot([0, 1], [0, 1], linestyle="--", color=PALETA["cinza"], linewidth=1)
    eixos[0].set_title("Curva ROC")
    eixos[1].set_title("Curva Precision-Recall")
    fig.suptitle(titulo, fontsize=13, fontweight="bold")
    fig.tight_layout()
    salvar_figura(fig, nome_arquivo)
    return fig


def grafico_importancias(
    importancias,
    nomes,
    titulo: str,
    nome_arquivo: str,
    top: int = 15,
):
    """Ranking horizontal das features mais importantes."""
    serie = (
        pd.Series(np.asarray(importancias), index=list(nomes)).sort_values(ascending=True).tail(top)
    )
    fig, ax = plt.subplots(figsize=(9, max(4, 0.38 * len(serie) + 1.5)))
    cores = [PALETA["azul"]] * len(serie)
    ax.barh(serie.index, serie.values, color=cores)
    ax.set_title(titulo)
    ax.set_xlabel("Importância média")
    ax.set_ylabel("")
    for posicao, valor in enumerate(serie.values):
        ax.text(valor + max(serie.values) * 0.01, posicao, f"{valor:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, max(serie.values) * 1.16)
    salvar_figura(fig, nome_arquivo)
    return fig


def grafico_residuos_regressao(
    y_true,
    y_pred,
    mascara_regulares,
    titulo: str,
    nome_arquivo: str,
):
    """Previsto vs real e distribuição dos resíduos, separando corridas regulares."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mascara = np.asarray(mascara_regulares, dtype=bool)
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6))

    eixos[0].scatter(
        y_true[mascara],
        y_pred[mascara],
        s=18,
        alpha=0.55,
        color=PALETA["azul"],
        label="Regulares",
    )
    eixos[0].scatter(
        y_true[~mascara],
        y_pred[~mascara],
        s=55,
        color=PALETA["vermelho"],
        edgecolor="white",
        label="Anômalas",
        zorder=3,
    )
    limite = max(y_true.max(), y_pred.max()) * 1.05
    eixos[0].plot(
        [0, limite],
        [0, limite],
        linestyle="--",
        color=PALETA["cinza"],
        linewidth=1,
        label="Previsão perfeita",
    )
    eixos[0].set_title("Previsto vs real — teste")
    eixos[0].set_xlabel("Valor real")
    eixos[0].set_ylabel("Valor previsto")
    eixos[0].legend(loc="upper left")

    residuos = y_true - y_pred
    sns.histplot(
        residuos[mascara],
        bins=30,
        color=PALETA["azul"],
        alpha=0.65,
        label="Regulares",
        ax=eixos[1],
    )
    if (~mascara).any():
        eixos[1].axvline(
            residuos[~mascara].mean(),
            color=PALETA["vermelho"],
            linestyle="--",
            label="Média das anômalas",
        )
    eixos[1].set_title("Distribuição dos resíduos (real − previsto)")
    eixos[1].set_xlabel("Resíduo")
    eixos[1].set_ylabel("Contagem")
    eixos[1].legend()

    fig.suptitle(titulo, fontsize=13, fontweight="bold")
    fig.tight_layout()
    salvar_figura(fig, nome_arquivo)
    return fig


def rotulos_matriz_confusao(texto: str = "completo"):
    """Rótulos amigáveis para os relatórios de classificação."""
    if texto == "completo":
        return ("Neutro/Insatisfeito", "Satisfeito")
    return ("Classe 0", "Classe 1")


__all__ = [
    "grafico_curvas_classificacao",
    "grafico_importancias",
    "grafico_matriz_confusao",
    "grafico_residuos_regressao",
    "rotulos_matriz_confusao",
]
