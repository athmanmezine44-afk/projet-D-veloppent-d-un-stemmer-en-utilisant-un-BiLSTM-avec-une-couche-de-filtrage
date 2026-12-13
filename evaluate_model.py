"""Évaluation complète du modèle sauvegardé sur le jeu de test.

Usage : python evaluate_model.py [checkpoints/best.pt]
Sorties : results/evaluation_report.json, results/test_errors.csv
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.model import build_model
from models.predict import load_vocab, predict_stems
from models.train import pad_batch, run_epoch
from train_model import BATCH, EMB_DIM, HIDDEN_DIM, load_split

ROOT = Path(__file__).resolve().parent
CKPT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "checkpoints" / "best.pt"
REPORT = ROOT / "results" / "evaluation_report.json"
ERRORS = ROOT / "results" / "test_errors.csv"


def structure(r):
    return " + ".join(c for c in ("prefixe", "suffixe") if r[c]) or "sans_affixe"


def error_type(mot, gold, pred):
    if len(pred) > len(gold) and gold in pred:
        return "stem_trop_long (affixe gardé)"
    if len(pred) < len(gold) and pred in gold:
        return "stem_trop_court (stem coupé)"
    return "stem_decale"


def main():
    char2id = load_vocab(ROOT / "dataset" / "processed" / "vocab.csv")
    model = build_model(len(char2id), EMB_DIM, HIDDEN_DIM)
    model.load_state_dict(torch.load(CKPT))
    test, rows = load_split("test", char2id)

    # 1. métriques par caractère + exact (tous les labels justes)
    chars = run_epoch(model, DataLoader(test, batch_size=BATCH, collate_fn=pad_batch))

    # 2. stem prédit en usage réel (bloc continu), par lots pour limiter la mémoire
    words = [r["mot"] for r in rows]
    preds = [p for i in range(0, len(words), 1024) for p in predict_stems(words[i:i + 1024], model, char2id)]
    ok = [p == r["stem"] for p, r in zip(preds, rows)]

    by_struct, by_len, err_types, errors = Counter(), Counter(), Counter(), []
    totals_struct, totals_len = Counter(), Counter()
    for r, p, good in zip(rows, preds, ok):
        s, L = structure(r), min(len(r["mot"]), 12)
        totals_struct[s] += 1
        totals_len[L] += 1
        by_struct[s] += good
        by_len[L] += good
        if not good:
            t = error_type(r["mot"], r["stem"], p)
            err_types[t] += 1
            errors.append({"mot": r["mot"], "attendu": r["stem"], "predit": p, "type": t, "structure": s})

    n, n_err = len(rows), len(errors)
    ta_only = sum(1 for e in errors if e["predit"] + "ة" == e["attendu"] or e["attendu"] + "ة" == e["predit"])
    report = {
        "checkpoint": CKPT.name,
        "test_mots": n,
        "par_caractere": {k: round(v, 4) for k, v in chars.items()},
        "exact_stem_accuracy": round(sum(ok) / n, 4),
        "reference_sans_stemming": {
            "regle": "stem = mot entier",
            "exact_stem_accuracy": round(sum(r["stem"] == r["mot"] for r in rows) / n, 4),
        },
        "exact_par_structure": {s: round(by_struct[s] / totals_struct[s], 4) for s in sorted(totals_struct)},
        "exact_par_longueur": {(f"{L}+" if L == 12 else str(L)): round(by_len[L] / totals_len[L], 4)
                               for L in sorted(totals_len)},
        "erreurs": {
            "total": n_err,
            "par_type": dict(err_types.most_common()),
            "seulement_ta_marbuta": {"n": ta_only, "pct_des_erreurs": round(100 * ta_only / max(n_err, 1), 2)},
            "fichier": ERRORS.relative_to(ROOT).as_posix(),
        },
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(ERRORS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mot", "attendu", "predit", "type", "structure"])
        w.writeheader()
        w.writerows(errors)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
