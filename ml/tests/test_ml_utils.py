import json

import numpy as np

import regressao
import robustez
from dividir_dataset import cena_de, dividir_cenas, main as dividir_main


def test_cena_de():
    assert cena_de("corredor01_003.jpg") == "corredor01"


def test_divisao_sem_sobreposicao_de_cenas():
    cenas = [f"cena{i:02d}" for i in range(10)]
    d = dividir_cenas(cenas, seed=1)
    todas = d["train"] + d["val"] + d["test"]
    assert len(todas) == len(set(todas)) == 10
    assert d["val"] and d["test"]


def test_divisao_e_reprodutivel():
    cenas = [f"c{i}" for i in range(8)]
    assert dividir_cenas(cenas, seed=7) == dividir_cenas(cenas, seed=7)


def test_pipeline_dividir(tmp_path, monkeypatch):
    origem = tmp_path / "ds"
    (origem / "images").mkdir(parents=True)
    (origem / "labels").mkdir()
    for cena in ["a", "b", "c", "d", "e"]:
        for i in range(2):
            (origem / "images" / f"{cena}_{i}.jpg").write_bytes(b"x")
            (origem / "labels" / f"{cena}_{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (origem / "classes.txt").write_text("pessoa\nporta\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["x", "--origem", str(origem), "--destino", str(tmp_path / "out"),
                                      "--classes", str(origem / "classes.txt")])
    dividir_main()
    rel = json.loads((tmp_path / "out" / "split_report.json").read_text(encoding="utf-8"))
    assert rel["sem_sobreposicao_de_cenas"] is True
    assert sum(v["imagens"] for v in rel["conjuntos"].values()) == 10
    assert "names:" in (tmp_path / "out" / "data.yaml").read_text(encoding="utf-8")


def test_perturbacoes_alteram_imagem_e_mantem_formato():
    img = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    for nome, fn in robustez.PERTURBACOES.items():
        out = fn(img)
        assert out.shape == img.shape and out.dtype == np.uint8, nome
        assert np.abs(out.astype(int) - img.astype(int)).mean() > 0, nome


def test_regressao_detecta_queda():
    base = {"teste": {"mAP50": 0.70, "recall": 0.80}}
    pior = {"teste": {"mAP50": 0.60, "recall": 0.80}}
    ok = {"teste": {"mAP50": 0.69, "recall": 0.81}}
    assert regressao.comparar(base, pior)
    assert regressao.comparar(base, ok) == []
