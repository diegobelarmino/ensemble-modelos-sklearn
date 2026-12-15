"""Leitura dos dados processados e dos pré-processadores salvos."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import DATA_PROCESSED
from .preprocessamento import (
    ALVO_AIRLINE,
    ALVO_TAXI,
    NOMES_ARQUIVOS,
    criar_preprocessador_airline,
    criar_preprocessador_taxi,
)


def carregar_airline_processado(diretorio: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega os CSVs limpos de treino e teste do dataset Airline."""
    diretorio = Path(diretorio) if diretorio else DATA_PROCESSED
    treino = pd.read_csv(diretorio / NOMES_ARQUIVOS["airline_treino"])
    teste = pd.read_csv(diretorio / NOMES_ARQUIVOS["airline_teste"])
    return treino, teste


def carregar_taxi_processado(diretorio: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega os CSVs limpos de treino e teste do dataset Taxi."""
    diretorio = Path(diretorio) if diretorio else DATA_PROCESSED
    treino = pd.read_csv(diretorio / NOMES_ARQUIVOS["taxi_treino"])
    teste = pd.read_csv(diretorio / NOMES_ARQUIVOS["taxi_teste"])
    return treino, teste


def carregar_preprocessador(dataset: str, diretorio: Path | None = None):
    """Carrega o pré-processador salvo para ``airline`` ou ``taxi``."""
    diretorio = Path(diretorio) if diretorio else DATA_PROCESSED
    chave = {
        "airline": "preprocessador_airline",
        "taxi": "preprocessador_taxi",
    }[dataset]
    return joblib.load(diretorio / NOMES_ARQUIVOS[chave])


def carregar_matrizes(dataset: str, diretorio: Path | None = None):
    """Devolve matrizes já transformadas pelo pré-processador ajustado no treino.

    Retorno: ``(X_treino, X_teste, y_treino, y_teste, preprocessador, features)``.
    """
    if dataset == "airline":
        treino, teste = carregar_airline_processado(diretorio)
        alvo = ALVO_AIRLINE
        preprocessador = carregar_preprocessador("airline", diretorio)
    elif dataset == "taxi":
        treino, teste = carregar_taxi_processado(diretorio)
        alvo = ALVO_TAXI
        preprocessador = carregar_preprocessador("taxi", diretorio)
    else:
        raise ValueError("dataset deve ser 'airline' ou 'taxi'")

    x_treino = preprocessador.transform(treino.drop(columns=[alvo]))
    x_teste = preprocessador.transform(teste.drop(columns=[alvo]))
    y_treino = treino[alvo].to_numpy()
    y_teste = teste[alvo].to_numpy()
    features = np.asarray(preprocessador.get_feature_names_out(), dtype=object)
    return x_treino, x_teste, y_treino, y_teste, preprocessador, features


def preprocessador_padrao(dataset: str):
    """Reconstrói o pré-processador sem precisar de arquivo salvo (útil em testes)."""
    if dataset == "airline":
        return criar_preprocessador_airline()
    if dataset == "taxi":
        return criar_preprocessador_taxi()
    raise ValueError("dataset deve ser 'airline' ou 'taxi'")
