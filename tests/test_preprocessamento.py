import numpy as np
import pandas as pd
import pytest

from ensemble_modelos.preprocessamento import (
    ALVO_AIRLINE,
    ALVO_TAXI,
    CATEGORICAS_AIRLINE,
    CATEGORICAS_TAXI,
    COLUNA_CUSTO_ESTIMADO,
    NUMERICAS_AIRLINE,
    NUMERICAS_TAXI,
    ORDINAIS_AIRLINE,
    ajustar_preprocessadores,
    criar_preprocessador_airline,
    criar_preprocessador_taxi,
    engenheirar_taxi,
    limpar_airline,
    limpar_taxi,
)


def _airline_sintetico(n: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Unnamed: 0": range(n),
            "id": range(100, 100 + n),
            "Gender": np.resize(["Male", "Female"], n),
            "Customer Type": np.resize(["Loyal Customer", "disloyal Customer"], n),
            "Age": rng.integers(20, 60, n),
            "Type of Travel": np.resize(["Business travel", "Personal Travel"], n),
            "Class": np.resize(["Eco", "Business", "Eco Plus"], n),
            "Flight Distance": rng.integers(100, 3000, n),
            "Inflight wifi service": rng.integers(0, 6, n),
            "Departure/Arrival time convenient": rng.integers(0, 6, n),
            "Ease of Online booking": rng.integers(0, 6, n),
            "Gate location": rng.integers(0, 6, n),
            "Food and drink": rng.integers(0, 6, n),
            "Online boarding": rng.integers(0, 6, n),
            "Seat comfort": rng.integers(0, 6, n),
            "Inflight entertainment": rng.integers(0, 6, n),
            "On-board service": rng.integers(0, 6, n),
            "Leg room service": rng.integers(0, 6, n),
            "Baggage handling": rng.integers(1, 6, n),
            "Checkin service": rng.integers(0, 6, n),
            "Inflight service": rng.integers(0, 6, n),
            "Cleanliness": rng.integers(0, 6, n),
            "Departure Delay in Minutes": rng.integers(0, 100, n),
            "Arrival Delay in Minutes": rng.integers(0, 100, n).astype(float),
            "satisfaction": rng.choice(["satisfied", "neutral or dissatisfied"], n),
        }
    )
    return df


def _taxi_sintetico(n: int = 12, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    distancia = rng.uniform(2, 80, n).round(2)
    duracao = rng.uniform(5, 100, n).round(2)
    base = rng.uniform(2, 5, n).round(2)
    por_km = rng.uniform(0.5, 2, n).round(2)
    por_min = rng.uniform(0.1, 0.5, n).round(2)
    preco = base + por_km * distancia + por_min * duracao
    return pd.DataFrame(
        {
            "Trip_Distance_km": distancia,
            "Time_of_Day": np.resize(["Morning", "Afternoon", "Evening", "Night"], n),
            "Day_of_Week": np.resize(["Weekday", "Weekend"], n),
            "Passenger_Count": rng.integers(1, 5, n).astype(float),
            "Traffic_Conditions": np.resize(["Low", "Medium", "High"], n),
            "Weather": np.resize(["Clear", "Rain", "Snow"], n),
            "Base_Fare": base,
            "Per_Km_Rate": por_km,
            "Per_Minute_Rate": por_min,
            "Trip_Duration_Minutes": duracao,
            "Trip_Price": preco,
        }
    )


def test_limpar_airline_mapeia_alvo_descarta_ids_e_usa_mediana_do_treino():
    treino = _airline_sintetico(6, seed=1)
    teste = _airline_sintetico(4, seed=2)
    treino["Arrival Delay in Minutes"] = [np.nan, 10.0, 20.0, 30.0, 40.0, 15.0]
    teste.loc[0, "Arrival Delay in Minutes"] = np.nan

    treino_limpo, teste_limpo, meta = limpar_airline(treino, teste)

    assert "Unnamed: 0" not in treino_limpo.columns
    assert "id" not in treino_limpo.columns
    assert set(treino_limpo[ALVO_AIRLINE].unique()) <= {0, 1}
    assert treino_limpo.isna().sum().sum() == 0
    assert teste_limpo.isna().sum().sum() == 0
    assert teste_limpo.loc[0, "Arrival Delay in Minutes"] == meta["mediana_atraso_chegada"]
    assert meta["mediana_atraso_chegada"] == 20.0
    assert meta["ausentes_treino_antes"] == 1
    assert meta["ausentes_teste_antes"] == 1


def test_limpar_airline_rejeita_alvo_desconhecido():
    treino = _airline_sintetico(4)
    teste = _airline_sintetico(4, seed=3)
    treino.loc[0, ALVO_AIRLINE] = "talvez"
    with pytest.raises(ValueError, match="desconhecidos"):
        limpar_airline(treino, teste)


def test_preprocessador_airline_fit_apenas_no_treino_e_ignora_categoria_nova():
    treino = _airline_sintetico(10, seed=4)
    teste = _airline_sintetico(5, seed=5)
    treino_limpo, teste_limpo, _ = limpar_airline(treino, teste)
    teste_limpo.loc[0, "Gender"] = "Outro"

    pre = criar_preprocessador_airline()
    x_treino = pre.fit_transform(treino_limpo.drop(columns=[ALVO_AIRLINE]))
    x_teste = pre.transform(teste_limpo.drop(columns=[ALVO_AIRLINE]))

    esperado = len(NUMERICAS_AIRLINE) + len(ORDINAIS_AIRLINE) + 2 + 2 + 2 + 3
    assert x_treino.shape == (10, esperado)
    assert x_teste.shape == (5, esperado)
    assert np.isfinite(x_treino).all()
    assert np.isfinite(x_teste).all()


def test_preprocessador_airline_imputa_ausente_no_transform():
    treino = _airline_sintetico(6, seed=6)
    teste = _airline_sintetico(3, seed=7)
    treino_limpo, teste_limpo, _ = limpar_airline(treino, teste)
    pre = criar_preprocessador_airline()
    x_treino = treino_limpo.drop(columns=[ALVO_AIRLINE])
    pre.fit(x_treino)
    x_novo = teste_limpo.drop(columns=[ALVO_AIRLINE]).copy()
    x_novo.loc[0, "Age"] = np.nan
    transformado = pre.transform(x_novo)
    assert np.isfinite(transformado).all()


def test_engenheirar_taxi_calcula_custo_estimado_sem_usar_o_alvo():
    df = _taxi_sintetico(4)
    esperado = (
        df["Base_Fare"]
        + df["Per_Km_Rate"] * df["Trip_Distance_km"]
        + df["Per_Minute_Rate"] * df["Trip_Duration_Minutes"]
    )
    resultado = engenheirar_taxi(df)
    assert COLUNA_CUSTO_ESTIMADO in resultado.columns
    np.testing.assert_allclose(resultado[COLUNA_CUSTO_ESTIMADO], esperado)


def test_limpar_taxi_imputa_com_estatisticas_do_treino():
    treino = _taxi_sintetico(8, seed=8)
    teste = _taxi_sintetico(4, seed=9)
    treino.loc[0, "Base_Fare"] = np.nan
    treino.loc[1, "Base_Fare"] = 4.0
    treino.loc[2, "Base_Fare"] = 6.0
    treino.loc[3, "Weather"] = np.nan
    teste.loc[0, "Weather"] = np.nan

    treino_limpo, teste_limpo, meta = limpar_taxi(treino, teste)

    assert COLUNA_CUSTO_ESTIMADO in treino_limpo.columns
    assert treino_limpo.isna().sum().sum() == 0
    assert teste_limpo.isna().sum().sum() == 0
    assert teste_limpo.loc[0, "Weather"] == meta["modas_treino"]["Weather"]
    assert meta["medianas_treino"]["Base_Fare"] >= 0


def test_limpar_taxi_rejeita_alvo_ausente():
    treino = _taxi_sintetico(4)
    teste = _taxi_sintetico(4, seed=10)
    treino.loc[0, ALVO_TAXI] = np.nan
    with pytest.raises(ValueError, match="Trip_Price"):
        limpar_taxi(treino, teste)


def test_preprocessador_taxi_transformacao_com_ausente_e_categoria_nova():
    treino = _taxi_sintetico(12, seed=11)
    teste = _taxi_sintetico(4, seed=12)
    treino_limpo, teste_limpo, _ = limpar_taxi(treino, teste)
    pre = criar_preprocessador_taxi()
    pre.fit(treino_limpo.drop(columns=[ALVO_TAXI]))
    x_novo = teste_limpo.drop(columns=[ALVO_TAXI]).copy()
    x_novo.loc[0, "Weather"] = "Fog"
    x_novo.loc[1, "Base_Fare"] = np.nan
    transformado = pre.transform(x_novo)
    esperado = len(NUMERICAS_TAXI) + 1 + 4 + 2 + 3 + 3
    assert transformado.shape == (4, esperado)
    assert np.isfinite(transformado).all()


def test_ajustar_preprocessadores_retorna_dimensoes_esperadas():
    treino_a, teste_a, _ = limpar_airline(_airline_sintetico(10), _airline_sintetico(5, seed=13))
    treino_t, teste_t, _ = limpar_taxi(_taxi_sintetico(12), _taxi_sintetico(4, seed=14))
    ajuste = ajustar_preprocessadores(treino_a, teste_a, treino_t, teste_t)
    assert ajuste["airline"]["n_features"] == 27
    assert ajuste["taxi"]["n_features"] == 19
    assert ajuste["airline"]["shape_treino_transformado"][0] == 10
    assert ajuste["taxi"]["shape_teste_transformado"][0] == 4


def test_colunas_categoricas_sao_as_esperadas():
    assert CATEGORICAS_AIRLINE == ["Gender", "Customer Type", "Type of Travel", "Class"]
    assert CATEGORICAS_TAXI == ["Time_of_Day", "Day_of_Week", "Traffic_Conditions", "Weather"]
