"""Configuração de caminhos, semente e estilo visual do projeto."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
RAIZ = Path(__file__).resolve().parents[2]
DATA_RAW = RAIZ / "data" / "raw"
DATA_PROCESSED = RAIZ / "data" / "processed"
REPORTS = RAIZ / "reports"
FIGURAS = REPORTS / "figuras"
RESULTADOS = REPORTS / "resultados"

PALETA = {
    "azul": "#2563EB",
    "verde": "#16A34A",
    "laranja": "#EA580C",
    "roxo": "#7C3AED",
    "vermelho": "#DC2626",
    "cinza": "#64748B",
}
CORES_CLASSE = [PALETA["vermelho"], PALETA["verde"]]


def garantir_diretorios() -> None:
    """Cria as pastas de saída usadas pelos notebooks."""
    for diretorio in (DATA_PROCESSED, REPORTS, FIGURAS, RESULTADOS):
        diretorio.mkdir(parents=True, exist_ok=True)


def configurar_estilo() -> None:
    """Aplica um estilo único a todas as figuras do projeto."""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def salvar_figura(fig, nome: str) -> None:
    """Salva uma figura em ``reports/figuras`` com nome padronizado."""
    garantir_diretorios()
    fig.savefig(FIGURAS / nome)
