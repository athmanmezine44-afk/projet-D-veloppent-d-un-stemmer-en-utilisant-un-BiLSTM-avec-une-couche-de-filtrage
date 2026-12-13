"""Tâche 12 (Athmane) : prédire le stem de mots arabes avec un modèle entraîné."""
import csv
import unicodedata

import torch

from models.train import pad_batch

UNK_IDX = 1
# diacritiques (ً..ْ, ٰ) et tatweel : absents du dataset, donc retirés des mots reçus
STRIP = {c: None for c in [*range(0x064B, 0x0653), 0x0670, 0x0640]}


def load_vocab(path="dataset/processed/vocab.csv"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {row["caractere"]: int(row["id"]) for row in csv.DictReader(f)}


def normalize(word):
    return unicodedata.normalize("NFC", word).translate(STRIP).strip()


@torch.no_grad()
def predict_stems(words, model, char2id, threshold=0.5):
    """Renvoie le stem de chaque mot.

    Le stem est un seul bloc : on garde du premier au dernier caractère prédit 1.
    Si aucun caractère n'est prédit 1, on renvoie le mot entier (rien n'est retiré).
    """
    model.eval()
    words = [normalize(w) for w in words]
    batch = [([char2id.get(ch, UNK_IDX) for ch in w], [0] * len(w)) for w in words]
    X, _, mask, lengths = pad_batch(batch)
    is_stem = (torch.sigmoid(model(X, lengths)) >= threshold) & mask
    stems = []
    for w, row in zip(words, is_stem):
        idx = row.nonzero().flatten().tolist()
        stems.append(w[idx[0]:idx[-1] + 1] if idx else w)
    return stems
