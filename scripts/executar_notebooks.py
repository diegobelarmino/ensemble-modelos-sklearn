"""Executa todos os notebooks do projeto em ordem numérica, no próprio local.

Uso (com o ambiente virtual ativo e a kernel ``ensemble-modelos`` instalada):

    python scripts/executar_notebooks.py
    python scripts/executar_notebooks.py 01_eda_classificacao_airline.ipynb  # recorte
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

RAIZ = Path(__file__).resolve().parents[1]
NOTEBOOKS = RAIZ / "notebooks"


def executar(caminho: Path) -> None:
    inicio = time.perf_counter()
    print(f"Executando {caminho.name}...", flush=True)
    nb = nbformat.read(caminho, as_version=4)
    client = NotebookClient(
        nb,
        timeout=3600,
        kernel_name="ensemble-modelos",
        resources={"metadata": {"path": str(NOTEBOOKS)}},
    )
    try:
        client.execute()
    except CellExecutionError as exc:
        raise SystemExit(f"Erro em {caminho.name}:\n{exc}") from exc
    nbformat.write(nb, caminho)
    print(f"OK: {caminho.name} ({time.perf_counter() - inicio:.1f}s)", flush=True)


def main() -> None:
    if len(sys.argv) > 1:
        caminhos = [NOTEBOOKS / nome for nome in sys.argv[1:]]
    else:
        caminhos = sorted(NOTEBOOKS.glob("*.ipynb"))
    for caminho in caminhos:
        executar(caminho)


if __name__ == "__main__":
    main()
