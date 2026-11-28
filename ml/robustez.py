"""Teste de robustez: avalia o modelo no conjunto de TESTE com imagens degradadas
(ruido, desfoque, pouca/muita luz, compressao JPEG) e mede a queda do mAP50.

Uso:
    python robustez.py --pesos ../models/best.pt --teste ../dataset_split/test --classes ../dataset/classes.txt
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def ruido_gaussiano(img, sigma=25):
    r = np.random.default_rng(0).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + r, 0, 255).astype(np.uint8)


def desfoque(img):
    return cv2.GaussianBlur(img, (9, 9), 0)


def pouca_luz(img):
    return np.clip(img.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)


def muita_luz(img):
    return np.clip(img.astype(np.float32) * 1.6, 0, 255).astype(np.uint8)


def compressao_jpeg(img, qualidade=15):
    _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


PERTURBACOES = {"ruido_gaussiano": ruido_gaussiano, "desfoque": desfoque, "pouca_luz": pouca_luz,
                "muita_luz": muita_luz, "compressao_jpeg": compressao_jpeg}


def gerar_variante(pasta_teste, destino, funcao, classes):
    destino = Path(destino)
    (destino / "images").mkdir(parents=True, exist_ok=True)
    (destino / "labels").mkdir(parents=True, exist_ok=True)
    for img_path in sorted((Path(pasta_teste) / "images").iterdir()):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        cv2.imwrite(str(destino / "images" / img_path.name), funcao(img))
        lab = Path(pasta_teste) / "labels" / (img_path.stem + ".txt")
        if lab.exists():
            shutil.copy2(lab, destino / "labels" / lab.name)
    yaml = destino / "data.yaml"
    yaml.write_text(f"path: {destino.resolve()}\ntrain: images\nval: images\ntest: images\n"
                    f"names: {json.dumps(classes, ensure_ascii=False)}\n", encoding="utf-8")
    return yaml


def main():
    from treinar import avaliar
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--teste", required=True, help="pasta com images/ e labels/ do conjunto de teste")
    ap.add_argument("--classes", required=True)
    ap.add_argument("--saida", default="ml/resultados/robustez")
    a = ap.parse_args()
    classes = [c.strip() for c in Path(a.classes).read_text(encoding="utf-8").splitlines() if c.strip()]
    saida = Path(a.saida)

    original = gerar_variante(a.teste, saida / "original", lambda x: x, classes)
    base, _, _, _ = avaliar(a.pesos, original, "test", "original", saida)
    tabela = {"original": {"mAP50": base["mAP50"], "queda_relativa_%": 0.0}}
    for nome, fn in PERTURBACOES.items():
        yaml = gerar_variante(a.teste, saida / nome, fn, classes)
        r, _, _, _ = avaliar(a.pesos, yaml, "test", nome, saida)
        queda = 100 * (base["mAP50"] - r["mAP50"]) / base["mAP50"] if base["mAP50"] else 0.0
        tabela[nome] = {"mAP50": r["mAP50"], "queda_relativa_%": round(queda, 1)}
    (saida / "robustez.json").write_text(json.dumps(tabela, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in tabela.items():
        print(f"{k:18s} mAP50={v['mAP50']:.3f}  queda={v['queda_relativa_%']}%")


if __name__ == "__main__":
    main()
