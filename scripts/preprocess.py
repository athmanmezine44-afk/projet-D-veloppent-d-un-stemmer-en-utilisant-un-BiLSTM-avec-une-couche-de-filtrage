"""Étape 2 : prétraitement — mots arabes -> séquences de caractères encodées (sans split, sans modèle).

Sorties :
- dataset/processed/encoded.npz : X (ids, padding 0), y (1 = stem, 0 = affixe ou padding), mask (True = vrai
  caractère), lengths, mots, stems. Dans PyTorch : torch.from_numpy(data["X"]).
- dataset/processed/vocab.json : caractère -> id (0 = <PAD>, 1 = <UNK>), max_len.
- results/preprocessing_report.json

Usage : python scripts/preprocess.py
"""
import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from verify_dataset import SRC, labels

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dataset" / "processed" / "encoded.npz"
VOCAB = ROOT / "dataset" / "processed" / "vocab.json"
CSV_OUT = ROOT / "dataset" / "processed" / "final_dataset.csv"
REPORT = ROOT / "results" / "preprocessing_report.json"
PAD, UNK = "<PAD>", "<UNK>"
# diacritiques (ً..ْ, ٰ) et tatweel : supprimés ; les lettres (أ إ آ ء ى ة) sont conservées
STRIP = {c: None for c in [*range(0x064B, 0x0653), 0x0670, 0x0640]}


def normalize(word):
    """Normalisation Unicode, à appliquer aussi aux mots reçus à l'inférence."""
    return unicodedata.normalize("NFC", word).translate(STRIP).strip()


def encode(word, vocab, max_len):
    """Mot -> liste d'ids de longueur max_len (tronqué ou complété par <PAD>)."""
    ids = [vocab.get(ch, vocab[UNK]) for ch in normalize(word)][:max_len]
    return ids + [vocab[PAD]] * (max_len - len(ids))


def main():
    with open(SRC, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    # le dataset doit déjà être normalisé, sinon les labels ne seraient plus alignés sur les caractères
    assert all(normalize(r["mot"]) == r["mot"] for r in rows)

    chars = sorted({ch for r in rows for ch in r["mot"]})
    vocab = {PAD: 0, UNK: 1, **{ch: i + 2 for i, ch in enumerate(chars)}}
    max_len = max(len(r["mot"]) for r in rows)
    n = len(rows)

    X = np.array([encode(r["mot"], vocab, max_len) for r in rows], dtype=np.int64)
    lengths = np.array([len(r["mot"]) for r in rows], dtype=np.int64)
    mask = np.arange(max_len)[None, :] < lengths[:, None]
    y = np.zeros((n, max_len), dtype=np.int8)
    for i, r in enumerate(rows):
        y[i, :lengths[i]] = labels(r)
    mots = np.array([r["mot"] for r in rows])
    stems = np.array([r["stem"] for r in rows])  # gardé pour le futur split par stem

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, X=X, y=y, mask=mask, lengths=lengths, mots=mots, stems=stems)
    VOCAB.write_text(json.dumps({"char2id": vocab, "max_len": int(max_len)}, ensure_ascii=False, indent=2),
                     encoding="utf-8")
    # version lisible ; utf-8-sig pour Excel, labels séparés par des espaces pour garder les 0 de tête
    with open(CSV_OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mot", "prefixe", "stem", "suffixe", "caracteres", "labels"])
        w.writerows([r["mot"], r["prefixe"], r["stem"], r["suffixe"], " ".join(r["mot"]), " ".join(map(str, labels(r)))]
                    for r in rows)
    with open(VOCAB.with_suffix(".csv"), "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([("id", "caractere"), *((i, ch) for ch, i in vocab.items())])

    # --- validations sur le fichier relu : décodage = mot d'origine, labels = stem d'origine
    with np.load(OUT) as f:
        d = dict(f)  # chaque accès à un NpzFile re-décompresse le tableau : on charge une seule fois
    id2char = {i: ch for ch, i in vocab.items()}
    assert d["X"].shape == d["y"].shape == d["mask"].shape == (n, max_len)
    assert (d["mask"].sum(1) == d["lengths"]).all()
    assert (d["X"][~d["mask"]] == 0).all() and (d["y"][~d["mask"]] == 0).all()
    assert (d["X"][d["mask"]] >= 2).all()  # aucun <PAD>/<UNK> dans les vrais caractères
    for i, r in enumerate(rows):
        L = d["lengths"][i]
        assert "".join(id2char[t] for t in d["X"][i, :L]) == r["mot"], r
        assert "".join(ch for ch, lab in zip(r["mot"], d["y"][i, :L]) if lab) == r["stem"], r
    assert encode("والكتاب", vocab, max_len)[:7] == [vocab[c] for c in "والكتاب"]
    assert normalize("كِتَـــاب") == "كتاب"

    real = d["y"][d["mask"]]
    report = {
        "source": SRC.relative_to(ROOT).as_posix(),
        "sorties": [p.relative_to(ROOT).as_posix() for p in (OUT, VOCAB, VOCAB.with_suffix(".csv"), CSV_OUT)],
        "normalisation": "NFC + suppression diacritiques et tatweel ; lettres arabes conservées telles quelles",
        "vocabulaire": {"taille": len(vocab), "speciaux": {PAD: 0, UNK: 1}, "caracteres": "".join(chars)},
        "max_len": int(max_len),
        "formes": {"X": list(X.shape), "y": list(y.shape), "mask": list(mask.shape), "lengths": [n]},
        "dtypes": {"X": "int64", "y": "int8", "mask": "bool", "lengths": "int64"},
        "padding_pct": round(100 * (1 - mask.mean()), 2),
        "labels_vrais_caracteres": {"0": int((real == 0).sum()), "1": int((real == 1).sum())},
        "distribution_longueurs": {int(k): v for k, v in sorted(Counter(lengths.tolist()).items())},
        "exemple": {"mot": rows[0]["mot"], "X": X[0].tolist(), "y": y[0].tolist(), "mask": mask[0].astype(int).tolist()},
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "distribution_longueurs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
