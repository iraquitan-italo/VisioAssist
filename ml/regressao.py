"""Teste de regressao de desempenho: um novo treino nao pode piorar o anterior.
Sai com codigo 1 (falha no CI) se mAP50 ou recall cairem mais que a tolerancia.

Uso:
    python regressao.py --baseline resultados/v1/metricas.json --novo resultados/v2/metricas.json
"""
import argparse
import json
import sys
from pathlib import Path


def comparar(base, novo, tolerancia=0.02, metricas=("mAP50", "recall")):
    falhas = []
    for k in metricas:
        b, n = base["teste"][k], novo["teste"][k]
        if n < b - tolerancia:
            falhas.append(f"{k}: {b:.3f} -> {n:.3f} (queda maior que {tolerancia})")
    return falhas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--novo", required=True)
    ap.add_argument("--tolerancia", type=float, default=0.02)
    a = ap.parse_args()
    base = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
    novo = json.loads(Path(a.novo).read_text(encoding="utf-8"))
    falhas = comparar(base, novo, a.tolerancia)
    if falhas:
        print("REGRESSAO DETECTADA:\n  " + "\n  ".join(falhas))
        sys.exit(1)
    print("OK: o novo modelo nao degradou o desempenho.")


if __name__ == "__main__":
    main()
