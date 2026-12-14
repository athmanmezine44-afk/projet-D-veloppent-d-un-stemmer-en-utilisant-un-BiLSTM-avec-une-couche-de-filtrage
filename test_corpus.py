"""Teste un ou plusieurs modèles sur un corpus externe (CSV : mot, prefixe, stem, suffixe).

Usage : python test_corpus.py dataset/external/corpus_stemming_5168.csv [checkpoints/best.pt ...]
Sorties : results/corpus_report.json, results/corpus_errors_<modèle>.csv
Les diacritiques sont retirés du mot ET du stem attendu (le modèle ne les connaît pas).
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.model import build_model
from models.predict import UNK_IDX, load_vocab, normalize, predict_stems
from models.train import pad_batch, run_epoch
from train_model import BATCH, EMB_DIM, HIDDEN_DIM

ROOT = Path(__file__).resolve().parent
# suffixes que l'étape 03b sépare toujours du stem ; le corpus externe les laisse souvent dans le stem
HARMONIZED = ("ة", "ات", "ون", "ين", "ان")


def load_corpus(path):
    rows, skipped = [], Counter()
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            mot, pre, stem, suf = (normalize(r[c] or "") for c in ("mot", "prefixe", "stem", "suffixe"))
            if not mot:
                skipped["ligne_vide"] += 1
            elif pre + stem + suf != mot:
                skipped["reconstruction_fausse"] += 1
            else:
                rows.append({"mot": mot, "prefixe": pre, "stem": stem, "suffixe": suf})
    return rows, skipped


def same_up_to_convention(pred, gold):
    """Vrai si la seule différence est un suffixe que notre dataset sépare et le corpus non (ex. صلاة / صلا+ة)."""
    return any(gold == pred + x for x in HARMONIZED)


def evaluate(ckpt, rows, char2id):
    state = torch.load(ckpt, map_location="cpu")
    model = build_model(len(char2id), EMB_DIM, HIDDEN_DIM, gate=any(k.startswith("gate.") for k in state))
    model.load_state_dict(state)
    # labels par caractère : 1 = stem, 0 = affixe (même calcul que l'étape 03)
    data = [([char2id.get(c, UNK_IDX) for c in r["mot"]],
             [0] * len(r["prefixe"]) + [1] * len(r["stem"]) + [0] * len(r["suffixe"])) for r in rows]
    chars = run_epoch(model, DataLoader(data, batch_size=BATCH, collate_fn=pad_batch))
    preds =[p for i in range(0, len(rows), 1024)
             for p in predict_stems([r["mot"] for r in rows[i:i + 1024]], model, char2id)]
    ok = [p == r["stem"] for p, r in zip(preds, rows)]
    conv = [o or same_up_to_convention(p, r["stem"]) for o, p, r in zip(ok, preds, rows)]
    by_struct = Counter(), Counter()
    for o, r in zip(ok, rows):
        s = " + ".join(c for c in ("prefixe", "suffixe") if r[c]) or "sans_affixe"
        by_struct[0][s] += 1
        by_struct[1][s] += o
    errors = [{**r, "stem_predit": p} for o, p, r in zip(ok, preds, rows) if not o]
    with open(ROOT / "results" / f"corpus_errors_{ckpt.stem}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mot", "prefixe", "stem", "suffixe", "stem_predit"])
        w.writeheader()
        w.writerows(errors)
    n = len(rows)
    return {"par_caractere": {k: round(v, 4) for k, v in chars.items()},
            "exact_stem_accuracy": round(sum(ok) / n, 4),
            "exact_hors_convention_suffixes": round(sum(conv) / n, 4),
            "reference_sans_stemming": round(sum(r["stem"] == r["mot"] for r in rows) / n, 4),
            "par_structure": {s: round(by_struct[1][s] / by_struct[0][s], 4) for s in sorted(by_struct[0])},
            "erreurs": len(errors),
            "exemples_erreurs": [f"{e['mot']} -> {e['stem_predit']} (attendu {e['stem']})" for e in errors[:15]]}


def main():
    corpus = Path(sys.argv[1])
    ckpts = [Path(p) for p in sys.argv[2:]] or sorted((ROOT / "checkpoints").glob("*.pt"))
    char2id = load_vocab(ROOT / "dataset" / "processed" / "vocab.csv")
    rows, skipped = load_corpus(corpus)
    assert rows, "aucune ligne valide dans le corpus"
    unk = Counter(c for r in rows for c in r["mot"] if c not in char2id)
    report = {"corpus": corpus.name, "lignes_valides": len(rows), "lignes_ignorees": dict(skipped),
              "caracteres_inconnus": dict(unk), "modeles": {p.name: evaluate(p, rows, char2id) for p in ckpts}}
    (ROOT / "results" / "corpus_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    assert same_up_to_convention("صلا", "صلاة") and not same_up_to_convention("صلا", "صلات")
    main()
