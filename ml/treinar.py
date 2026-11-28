"""Fine-tuning (transfer learning) do YOLOv8 + avaliacao + registro de evidencias.

Roda tudo e deixa em ml/resultados/<nome>/ o que o professor precisa ver:
  best.pt, metricas.json, MODEL_CARD.md, results.png (curvas), results.csv,
  confusion_matrix.png. Tambem copia os pesos para models/best.pt (usado pela API).

Treinar (GPU/Colab):
    python treinar.py --data ../dataset_split/data.yaml --nome v1 --epochs 50
So avaliar pesos existentes no conjunto de TESTE:
    python treinar.py --data ../dataset_split/data.yaml --so-avaliar ../models/best.pt --nome avaliacao
"""
import argparse
import hashlib
import json
import platform
import shutil
from datetime import datetime
from pathlib import Path

ARQUIVOS_EVIDENCIA = ["results.png", "results.csv", "confusion_matrix.png",
                      "confusion_matrix_normalized.png", "BoxPR_curve.png", "args.yaml"]


def extrair_metricas(m, nomes_classes):
    resumo = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
              "precisao": float(m.box.mp), "recall": float(m.box.mr)}
    por_classe = {}
    try:
        for i, idx in enumerate(m.box.ap_class_index):
            por_classe[nomes_classes[int(idx)]] = {
                "precisao": float(m.box.p[i]), "recall": float(m.box.r[i]),
                "AP50": float(m.box.ap50[i]), "AP50-95": float(m.box.ap[i])}
    except Exception as erro:  # por classe e informativo; nao derruba o fluxo
        print("Aviso: metricas por classe indisponiveis:", erro)
    velocidade = {k: round(float(v), 1) for k, v in getattr(m, "speed", {}).items()}
    return resumo, por_classe, velocidade


def avaliar(pesos, data, split, nome, pasta_saida):
    from ultralytics import YOLO
    modelo = YOLO(str(pesos))
    m = modelo.val(data=str(data), split=split, plots=True, exist_ok=True, verbose=False,
                   project=str((Path(pasta_saida) / "_val").resolve()), name=f"{nome}_{split}")
    resumo, por_classe, vel = extrair_metricas(m, modelo.names)
    return resumo, por_classe, vel, Path(m.save_dir)


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def gerar_model_card(destino, info):
    linhas_classe = "\n".join(
        f"| {c} | {v['precisao']:.3f} | {v['recall']:.3f} | {v['AP50']:.3f} |"
        for c, v in info["por_classe_teste"].items()) or "| (indisponivel) | | | |"
    t = info["teste"]
    h = info["hiperparametros"]
    texto = f"""# Model Card - VisioAssist ({info['nome']})

- **Modelo base:** {info['modelo_base']} (pre-treinado no COCO) + fine-tuning
- **Arquivo de pesos:** `{info['pesos']}`  (SHA-256: `{info['sha256']}`)
- **Data do treino:** {info['data']}
- **Classes:** {', '.join(info['classes'])}

## Dados
Divisao por cena (sem sobreposicao de cenas entre conjuntos: {info['sem_sobreposicao']}).
{info['resumo_dados']}

## Treinamento
epochs={h['epochs']}, imgsz={h['imgsz']}, batch={h['batch']}, patience={h['patience']}, seed={h['seed']}.
Ambiente: Python {info['ambiente']['python']}, ultralytics {info['ambiente']['ultralytics']}, torch {info['ambiente']['torch']}.
Curvas de perda e metricas por epoca: `results.png` e `results.csv`.

## Resultados no conjunto de TESTE (avaliado uma unica vez)
| Metrica | Valor |
|---|---|
| mAP@50 | {t['mAP50']:.3f} |
| mAP@50-95 | {t['mAP50-95']:.3f} |
| Precisao | {t['precisao']:.3f} |
| Recall | {t['recall']:.3f} |

| Classe | Precisao | Recall | AP50 |
|---|---|---|---|
{linhas_classe}

Velocidade (ms/imagem): {info['velocidade']}

## Limitacoes e vieses (PREENCHER pelo grupo)
- Ambientes e iluminacao cobertos pelo dataset:
- Classes com poucos exemplos:
- Riscos de uso (falsos negativos em obstaculos):
"""
    (destino / "MODEL_CARD.md").write_text(texto, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--nome", default="v1")
    ap.add_argument("--modelo", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resultados", default="ml/resultados")
    ap.add_argument("--pesos-saida", default="models/best.pt")
    ap.add_argument("--so-avaliar", default=None, help="caminho de pesos para apenas avaliar")
    a = ap.parse_args()

    destino = Path(a.resultados) / a.nome
    destino.mkdir(parents=True, exist_ok=True)

    if a.so_avaliar:
        resumo, por_classe, vel, _ = avaliar(a.so_avaliar, a.data, "test", a.nome, destino)
        (destino / "metricas.json").write_text(json.dumps(
            {"pesos": a.so_avaliar, "teste": resumo, "por_classe_teste": por_classe, "velocidade_ms": vel},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(resumo, indent=2))
        return

    import torch
    import ultralytics
    from ultralytics import YOLO

    modelo = YOLO(a.modelo)
    modelo.train(data=str(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                 patience=a.patience, seed=a.seed, pretrained=True, exist_ok=True,
                 project=str((destino / "treino").resolve()), name="run")
    run = Path(modelo.trainer.save_dir)
    best = Path(modelo.trainer.best) if getattr(modelo.trainer, "best", None) else run / "weights" / "best.pt"

    shutil.copy2(best, destino / "best.pt")
    Path(a.pesos_saida).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, a.pesos_saida)
    for nome_arq in ARQUIVOS_EVIDENCIA:
        if (run / nome_arq).exists():
            shutil.copy2(run / nome_arq, destino / nome_arq)

    val, _, _, _ = avaliar(best, a.data, "val", a.nome, destino)
    teste, por_classe, vel, _ = avaliar(best, a.data, "test", a.nome, destino)

    relatorio_split = Path(a.data).parent / "split_report.json"
    classes, resumo_dados, sem_sobrep = [], "(split_report.json nao encontrado)", "nao verificado"
    if relatorio_split.exists():
        rel = json.loads(relatorio_split.read_text(encoding="utf-8"))
        classes = rel["classes"]
        sem_sobrep = rel["sem_sobreposicao_de_cenas"]
        resumo_dados = "; ".join(f"{k}: {v['imagens']} imagens, {len(v['cenas'])} cenas" for k, v in rel["conjuntos"].items())

    info = {
        "nome": a.nome, "modelo_base": a.modelo, "pesos": a.pesos_saida, "sha256": sha256(best),
        "data": datetime.now().strftime("%d/%m/%Y %H:%M"), "classes": classes,
        "sem_sobreposicao": sem_sobrep, "resumo_dados": resumo_dados,
        "hiperparametros": {"epochs": a.epochs, "imgsz": a.imgsz, "batch": a.batch, "patience": a.patience, "seed": a.seed},
        "ambiente": {"python": platform.python_version(), "ultralytics": ultralytics.__version__, "torch": torch.__version__},
        "validacao": val, "teste": teste, "por_classe_teste": por_classe, "velocidade": vel,
    }
    (destino / "metricas.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    gerar_model_card(destino, info)
    print("\nPronto. Evidencias em:", destino)
    print("Pesos para a API em:", a.pesos_saida)
    print("Teste:", json.dumps(teste, indent=2))


if __name__ == "__main__":
    main()
