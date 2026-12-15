"""Limpeza, engenharia de atributos e construção dos pré-processadores.

O pré-processador é sempre ajustado apenas no conjunto de treino. O conjunto de
teste é somente transformado, evitando vazamento de informação.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import DATA_PROCESSED, DATA_RAW

# ---------------------------------------------------------------------------
# Esquema do dataset de classificação (Airline Passenger Satisfaction)
# ---------------------------------------------------------------------------
ALVO_AIRLINE = "satisfaction"
MAPA_ALVO_AIRLINE = {"satisfied": 1, "neutral or dissatisfied": 0}
COLUNAS_DESCARTADAS_AIRLINE = ["Unnamed: 0", "id"]
NUMERICAS_AIRLINE = [
    "Age",
    "Flight Distance",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
]
ORDINAIS_AIRLINE = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]
CATEGORICAS_AIRLINE = ["Gender", "Customer Type", "Type of Travel", "Class"]
COLUNA_COM_AUSENTES_AIRLINE = "Arrival Delay in Minutes"

# ---------------------------------------------------------------------------
# Esquema do dataset de regressão (Taxi Price Prediction)
# ---------------------------------------------------------------------------
ALVO_TAXI = "Trip_Price"
NUMERICAS_TAXI = [
    "Trip_Distance_km",
    "Passenger_Count",
    "Base_Fare",
    "Per_Km_Rate",
    "Per_Minute_Rate",
    "Trip_Duration_Minutes",
]
CATEGORICAS_TAXI = ["Time_of_Day", "Day_of_Week", "Traffic_Conditions", "Weather"]
COLUNA_CUSTO_ESTIMADO = "Custo_Estimado"
NUMERICAS_TAXI_FINAL = [*NUMERICAS_TAXI, COLUNA_CUSTO_ESTIMADO]

NOMES_ARQUIVOS = {
    "airline_treino": "airline_train_clean.csv",
    "airline_teste": "airline_test_clean.csv",
    "taxi_treino": "taxi_train_clean.csv",
    "taxi_teste": "taxi_test_clean.csv",
    "preprocessador_airline": "preprocessor_airline.joblib",
    "preprocessador_taxi": "preprocessor_taxi.joblib",
    "resumo": "resumo_preprocessamento.json",
}


def _validar_colunas(df: pd.DataFrame, exigidas: list[str], nome: str) -> None:
    faltantes = [coluna for coluna in exigidas if coluna not in df.columns]
    if faltantes:
        raise ValueError(f"{nome}: colunas ausentes {faltantes}")


def criar_preprocessador_airline() -> ColumnTransformer:
    """ColumnTransformer do dataset Airline, com etapas nomeadas."""
    categorias_ordinais = [[0, 1, 2, 3, 4, 5] for _ in ORDINAIS_AIRLINE]
    return ColumnTransformer(
        transformers=[
            (
                "numericas",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="median")),
                        ("padronizador", StandardScaler()),
                    ]
                ),
                NUMERICAS_AIRLINE,
            ),
            (
                "ordinais",
                OrdinalEncoder(categories=categorias_ordinais, dtype=np.float64),
                ORDINAIS_AIRLINE,
            ),
            (
                "nominais",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAS_AIRLINE,
            ),
        ],
        remainder="drop",
    )


def criar_preprocessador_taxi() -> ColumnTransformer:
    """ColumnTransformer do dataset Taxi, incluindo o custo estimado da tarifa."""
    return ColumnTransformer(
        transformers=[
            (
                "numericas",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="median")),
                        ("padronizador", StandardScaler()),
                    ]
                ),
                NUMERICAS_TAXI_FINAL,
            ),
            (
                "nominais",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAS_TAXI,
            ),
        ],
        remainder="drop",
    )


def engenheirar_taxi(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona ``Custo_Estimado`` a partir das tarifas e da viagem.

    A fórmula usa apenas atributos de entrada (nunca o alvo):
    ``Base_Fare + Per_Km_Rate * distância + Per_Minute_Rate * duração``.
    """
    df = df.copy()
    df[COLUNA_CUSTO_ESTIMADO] = (
        df["Base_Fare"]
        + df["Per_Km_Rate"] * df["Trip_Distance_km"]
        + df["Per_Minute_Rate"] * df["Trip_Duration_Minutes"]
    )
    return df


def limpar_airline(
    treino: pd.DataFrame, teste: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Padroniza o dataset Airline e imputa o atraso de chegada pela mediana do treino."""
    exigidas = [*NUMERICAS_AIRLINE, *ORDINAIS_AIRLINE, *CATEGORICAS_AIRLINE, ALVO_AIRLINE]
    _validar_colunas(treino, exigidas, "airline_treino")
    _validar_colunas(teste, exigidas, "airline_teste")

    treino = treino.copy()
    teste = teste.copy()

    valores_alvo = set(treino[ALVO_AIRLINE].dropna().unique()) | set(
        teste[ALVO_AIRLINE].dropna().unique()
    )
    desconhecidos = valores_alvo - set(MAPA_ALVO_AIRLINE)
    if desconhecidos:
        raise ValueError(f"Valores desconhecidos em {ALVO_AIRLINE}: {sorted(desconhecidos)}")

    treino[ALVO_AIRLINE] = treino[ALVO_AIRLINE].map(MAPA_ALVO_AIRLINE).astype("int8")
    teste[ALVO_AIRLINE] = teste[ALVO_AIRLINE].map(MAPA_ALVO_AIRLINE).astype("int8")

    ausentes_treino_antes = int(treino.isna().sum().sum())
    ausentes_teste_antes = int(teste.isna().sum().sum())

    mediana_atraso = float(treino[COLUNA_COM_AUSENTES_AIRLINE].median())
    for base in (treino, teste):
        base[COLUNA_COM_AUSENTES_AIRLINE] = base[COLUNA_COM_AUSENTES_AIRLINE].fillna(mediana_atraso)

    descartar = [coluna for coluna in COLUNAS_DESCARTADAS_AIRLINE if coluna in treino.columns]
    treino = treino.drop(columns=descartar)
    teste = teste.drop(columns=descartar)

    metadados = {
        "linhas_treino": int(len(treino)),
        "linhas_teste": int(len(teste)),
        "ausentes_treino_antes": ausentes_treino_antes,
        "ausentes_teste_antes": ausentes_teste_antes,
        "mediana_atraso_chegada": mediana_atraso,
        "colunas_descartadas": descartar,
    }
    return treino, teste, metadados


def limpar_taxi(
    treino: pd.DataFrame, teste: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Padroniza o Taxi, cria ``Custo_Estimado`` e imputa ausentes pelo treino."""
    exigidas = [*NUMERICAS_TAXI, *CATEGORICAS_TAXI, ALVO_TAXI]
    _validar_colunas(treino, exigidas, "taxi_treino")
    _validar_colunas(teste, exigidas, "taxi_teste")

    treino = engenheirar_taxi(treino)
    teste = engenheirar_taxi(teste)

    if treino[ALVO_TAXI].isna().any() or teste[ALVO_TAXI].isna().any():
        raise ValueError(f"{ALVO_TAXI} não pode conter valores ausentes nos conjuntos fornecidos")

    ausentes_treino_antes = int(treino.isna().sum().sum())
    ausentes_teste_antes = int(teste.isna().sum().sum())

    medianas: dict[str, float] = {}
    modas: dict[str, str] = {}
    for coluna in NUMERICAS_TAXI_FINAL:
        if coluna == COLUNA_CUSTO_ESTIMADO and coluna not in treino.columns:
            continue
        mediana = float(treino[coluna].median())
        medianas[coluna] = mediana
        treino[coluna] = treino[coluna].fillna(mediana)
        teste[coluna] = teste[coluna].fillna(mediana)
    for coluna in CATEGORICAS_TAXI:
        moda = treino[coluna].mode(dropna=True)
        if moda.empty:
            raise ValueError(f"Coluna categórica sem valores no treino: {coluna}")
        valor = str(moda.iloc[0])
        modas[coluna] = valor
        treino[coluna] = treino[coluna].fillna(valor)
        teste[coluna] = teste[coluna].fillna(valor)

    metadados = {
        "linhas_treino": int(len(treino)),
        "linhas_teste": int(len(teste)),
        "ausentes_treino_antes": ausentes_treino_antes,
        "ausentes_teste_antes": ausentes_teste_antes,
        "medianas_treino": medianas,
        "modas_treino": modas,
    }
    return treino, teste, metadados


def ajustar_preprocessadores(
    treino_airline: pd.DataFrame,
    teste_airline: pd.DataFrame,
    treino_taxi: pd.DataFrame,
    teste_taxi: pd.DataFrame,
) -> dict[str, Any]:
    """Ajusta os pré-processadores no treino e devolve estatísticas de saída."""
    pre_airline = criar_preprocessador_airline()
    x_treino_airline = treino_airline.drop(columns=[ALVO_AIRLINE])
    x_teste_airline = teste_airline.drop(columns=[ALVO_AIRLINE])
    pre_airline.fit(x_treino_airline)

    pre_taxi = criar_preprocessador_taxi()
    x_treino_taxi = treino_taxi.drop(columns=[ALVO_TAXI])
    x_teste_taxi = teste_taxi.drop(columns=[ALVO_TAXI])
    pre_taxi.fit(x_treino_taxi)

    shape_treino_airline = tuple(map(int, pre_airline.transform(x_treino_airline).shape))
    shape_teste_airline = tuple(map(int, pre_airline.transform(x_teste_airline).shape))
    shape_treino_taxi = tuple(map(int, pre_taxi.transform(x_treino_taxi).shape))
    shape_teste_taxi = tuple(map(int, pre_taxi.transform(x_teste_taxi).shape))
    return {
        "preprocessador_airline": pre_airline,
        "preprocessador_taxi": pre_taxi,
        "airline": {
            "n_features": int(len(pre_airline.get_feature_names_out())),
            "features": [str(nome) for nome in pre_airline.get_feature_names_out()],
            "shape_treino_transformado": shape_treino_airline,
            "shape_teste_transformado": shape_teste_airline,
        },
        "taxi": {
            "n_features": int(len(pre_taxi.get_feature_names_out())),
            "features": [str(nome) for nome in pre_taxi.get_feature_names_out()],
            "shape_treino_transformado": shape_treino_taxi,
            "shape_teste_transformado": shape_teste_taxi,
        },
    }


def executar_preprocessamento(
    diretorio_bruto: Path | None = None, diretorio_saida: Path | None = None
) -> dict[str, Any]:
    """Executa o fluxo completo de limpeza, engenharia e ajuste do pré-processador.

    Salva os CSVs limpos, os pré-processadores em ``.joblib`` e um JSON com o resumo.
    """
    diretorio_bruto = Path(diretorio_bruto) if diretorio_bruto else DATA_RAW
    diretorio_saida = Path(diretorio_saida) if diretorio_saida else DATA_PROCESSED
    diretorio_saida.mkdir(parents=True, exist_ok=True)

    airline_treino_bruto = pd.read_csv(diretorio_bruto / "airline_train.csv")
    airline_teste_bruto = pd.read_csv(diretorio_bruto / "airline_test.csv")
    taxi_treino_bruto = pd.read_csv(diretorio_bruto / "taxi_tripe_pricing_train.csv")
    taxi_teste_bruto = pd.read_csv(diretorio_bruto / "taxi_tripe_pricing_test.csv")

    airline_treino, airline_teste, meta_airline = limpar_airline(
        airline_treino_bruto, airline_teste_bruto
    )
    taxi_treino, taxi_teste, meta_taxi = limpar_taxi(taxi_treino_bruto, taxi_teste_bruto)

    airline_treino.to_csv(diretorio_saida / NOMES_ARQUIVOS["airline_treino"], index=False)
    airline_teste.to_csv(diretorio_saida / NOMES_ARQUIVOS["airline_teste"], index=False)
    taxi_treino.to_csv(diretorio_saida / NOMES_ARQUIVOS["taxi_treino"], index=False)
    taxi_teste.to_csv(diretorio_saida / NOMES_ARQUIVOS["taxi_teste"], index=False)

    ajuste = ajustar_preprocessadores(airline_treino, airline_teste, taxi_treino, taxi_teste)
    joblib.dump(
        ajuste["preprocessador_airline"],
        diretorio_saida / NOMES_ARQUIVOS["preprocessador_airline"],
    )
    joblib.dump(
        ajuste["preprocessador_taxi"],
        diretorio_saida / NOMES_ARQUIVOS["preprocessador_taxi"],
    )

    resumo: dict[str, Any] = {
        "airline": {**meta_airline, **ajuste["airline"]},
        "taxi": {**meta_taxi, **ajuste["taxi"]},
    }
    with open(diretorio_saida / NOMES_ARQUIVOS["resumo"], "w", encoding="utf-8") as arquivo:
        json.dump(resumo, arquivo, ensure_ascii=False, indent=2)
    return resumo
