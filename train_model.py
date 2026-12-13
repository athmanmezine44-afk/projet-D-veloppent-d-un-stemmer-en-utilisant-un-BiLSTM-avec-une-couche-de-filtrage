"""Entraînement sur les vraies données : train -> validation -> évaluation finale sur test.

Usage : python train_model.py [epochs]
Sorties : checkpoints/best.pt (meilleur modèle sur la validation), results/training_history.json
"""
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.model import build_model
from models.predict import load_vocab, predict_stems
from models.train import fit, pad_batch, run_epoch

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "dataset" / "splits"
CKPT = ROOT / "checkpoints" / "best.pt"
HISTORY = ROOT / "results" / "training_history.json"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 15  # maximum ; l'arrêt anticipé s'arrête avant
EMB_DIM, HIDDEN_DIM, BATCH, LR, SEED, PATIENCE = 64, 128, 64, 1e-3, 42, 3


def load_split(name, char2id):
    """TSV (mot, ..., labels) -> liste de (ids, labels)."""
    with open(SPLITS / f"{name}.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    data = [([char2id.get(ch, 1) for ch in r["mot"]], json.loads(r["labels"])) for r in rows]
    assert all(len(ids) == len(lab) for ids, lab in data), name
    return data, rows


def main():
    torch.manual_seed(SEED)
    char2id = load_vocab(ROOT / "dataset" / "processed" / "vocab.csv")
    (train, _), (val, _), (test, test_rows) = (load_split(n, char2id) for n in ("train", "validation", "test"))
    print(f"train {len(train)} | validation {len(val)} | test {len(test)} | vocab {len(char2id)}")

    loader = lambda d, shuffle: DataLoader(d, batch_size=BATCH, shuffle=shuffle, collate_fn=pad_batch,
                                           generator=torch.Generator().manual_seed(SEED))
    model = build_model(len(char2id), EMB_DIM, HIDDEN_DIM)
    CKPT.parent.mkdir(exist_ok=True)
    history = fit(model, loader(train, True), loader(val, False), epochs=EPOCHS, lr=LR, checkpoint=CKPT, seed=SEED,
                  patience=PATIENCE)

    test_metrics = run_epoch(model, loader(test, False))  # meilleur modèle (rechargé par fit)
    print("TEST |", " | ".join(f"{k} {v:.4f}" for k, v in test_metrics.items()))
    examples = test_rows[:10]
    for r, pred in zip(examples, predict_stems([r["mot"] for r in examples], model, char2id)):
        print(f"{r['mot']:>14} -> {pred:<12} (attendu : {r['stem']})")

    HISTORY.parent.mkdir(exist_ok=True)
    HISTORY.write_text(json.dumps({"config": {"emb_dim": EMB_DIM, "hidden_dim": HIDDEN_DIM, "batch": BATCH,
                                              "lr": LR, "epochs": EPOCHS, "seed": SEED, "patience": PATIENCE},
                                   "history": history, "test": test_metrics}, ensure_ascii=False, indent=2),
                       encoding="utf-8")


if __name__ == "__main__":
    main()
