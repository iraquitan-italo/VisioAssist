"""Divide um dataset no formato YOLO em treino/validacao/teste POR CENA.

Por que por cena? Fotos do mesmo corredor/sala sao quase iguais. Se uma cai no
treino e outra no teste, o modelo "ja viu" o local e a metrica fica inflada
(data leakage). Aqui a cena inteira vai para UM unico conjunto.

Convencao de nomes: <cena>_<numero>.jpg  (ex.: corredor01_003.jpg, sala02_010.jpg)
A cena e o texto antes do primeiro "_".

Uso:
    python dividir_dataset.py --origem ../dataset --destino ../dataset_split --classes ../dataset/classes.txt
Entrada:  origem/images/*.jpg  e  origem/labels/*.txt (formato YOLO)
Saida:    destino/{train,val,test}/{images,labels}, data.yaml, split_report.json
"""
import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png"}


def cena_de(nome_arquivo):
    return Path(nome_arquivo).stem.split("_")[0]


def agrupar_por_cena(pasta_imagens):
    grupos = defaultdict(list)
    for img in sorted(Path(pasta_imagens).iterdir()):
        if img.suffix.lower() in EXT:
            grupos[cena_de(img.name)].append(img)
    return grupos


def dividir_cenas(cenas, prop_treino=0.7, prop_val=0.15, seed=42):
    cenas = sorted(cenas)
    random.Random(seed).shuffle(cenas)
    n = len(cenas)
    n_val = max(1, round(n * prop_val))
    n_teste = max(1, round(n * (1 - prop_treino - prop_val)))
    n_treino = n - n_val - n_teste
    if n_treino < 1:
        raise ValueError(f"Poucas cenas ({n}). Sao necessarias pelo menos 3 cenas diferentes.")
    return {
        "train": cenas[:n_treino],
        "val": cenas[n_treino:n_treino + n_val],
        "test": cenas[n_treino + n_val:],
    }


def contar_instancias(arquivos_label, n_classes):
    contagem = [0] * n_classes
    for arq in arquivos_label:
        if arq.exists():
            for linha in arq.read_text().splitlines():
                if linha.strip():
                    contagem[int(linha.split()[0])] += 1
    return contagem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origem", default="dataset")
    ap.add_argument("--destino", default="dataset_split")
    ap.add_argument("--classes", default="dataset/classes.txt")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    origem, destino = Path(a.origem), Path(a.destino)
    classes = [c.strip() for c in Path(a.classes).read_text(encoding="utf-8").splitlines() if c.strip()]
    grupos = agrupar_por_cena(origem / "images")
    divisao = dividir_cenas(list(grupos), seed=a.seed)

    relatorio = {"seed": a.seed, "classes": classes, "conjuntos": {}}
    for conjunto, cenas in divisao.items():
        (destino / conjunto / "images").mkdir(parents=True, exist_ok=True)
        (destino / conjunto / "labels").mkdir(parents=True, exist_ok=True)
        labels = []
        n_imgs = 0
        for cena in cenas:
            for img in grupos[cena]:
                shutil.copy2(img, destino / conjunto / "images" / img.name)
                lab = origem / "labels" / (img.stem + ".txt")
                if lab.exists():
                    shutil.copy2(lab, destino / conjunto / "labels" / lab.name)
                labels.append(lab)
                n_imgs += 1
        inst = contar_instancias(labels, len(classes))
        relatorio["conjuntos"][conjunto] = {
            "cenas": cenas, "imagens": n_imgs,
            "instancias_por_classe": dict(zip(classes, inst)),
        }
        zeradas = [c for c, v in zip(classes, inst) if v == 0]
        if zeradas:
            print(f"AVISO [{conjunto}]: classes sem nenhuma instancia: {zeradas}")

    cj = relatorio["conjuntos"]
    relatorio["sem_sobreposicao_de_cenas"] = (
        not set(cj["train"]["cenas"]) & set(cj["val"]["cenas"])
        and not set(cj["train"]["cenas"]) & set(cj["test"]["cenas"])
        and not set(cj["val"]["cenas"]) & set(cj["test"]["cenas"])
    )
    (destino / "split_report.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    (destino / "data.yaml").write_text(
        f"path: {destino.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"names: {json.dumps(classes, ensure_ascii=False)}\n", encoding="utf-8")
    print(json.dumps({k: v["imagens"] for k, v in cj.items()}), "| sem sobreposicao:", relatorio["sem_sobreposicao_de_cenas"])


if __name__ == "__main__":
    main()
