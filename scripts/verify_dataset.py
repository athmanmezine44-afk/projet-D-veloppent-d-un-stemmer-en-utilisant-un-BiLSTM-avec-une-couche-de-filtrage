"""Étape 1 : vérification finale du dataset nettoyé avant le Machine Learning.

Label par caractère : 1 = appartient au stem, 0 = préfixe ou suffixe.
Ex. والكتاب (و+ال | كتاب) -> 0 0 0 1 1 1 1

Usage : python scripts/verify_dataset.py
Sortie : results/verification_report.json
"""
import csv
import json
from collections import Counter
from pathlib import Path

from audit_dataset import fem_stems
from clean_dataset import COLS, SRC as RAW, stats, toks

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dataset" / "processed" / "cleaned_dataset.tsv"
REPORT = ROOT / "results" / "verification_report.json"


def labels(r):
    p, s = len(r["prefixe"].replace("+", "")), len(r["suffixe"].replace("+", ""))
    return [0] * p + [1] * len(r["stem"]) + [0] * s


def main():
    with open(SRC, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        assert reader.fieldnames == COLS, reader.fieldnames
        rows = list(reader)

    # même référence que le nettoyage : stems féminins de l'original (sinon هدفت, verbe, devient un faux positif)
    with open(RAW, encoding="utf-8-sig", newline="") as f:
        fem = fem_stems(csv.DictReader(f, delimiter="\t"))
    st = stats(rows, fem)
    assert not st["violations"], st["violations"]

    lab = Counter()
    for r in rows:
        y = labels(r)
        assert len(y) == len(r["mot"]), r
        assert 1 in y, r  # chaque mot a un stem non vide, d'un seul bloc (0* 1+ 0*) par construction
        lab.update(y)
    total = lab[0] + lab[1]

    prefixes = Counter(r["prefixe"] for r in rows if r["prefixe"])
    suffixes = Counter(r["suffixe"] for r in rows if r["suffixe"])
    report = {
        "fichier": SRC.relative_to(ROOT).as_posix(),
        "colonnes": COLS,
        "statistiques": st,
        "labels": {
            "regle": "1 = caractère du stem, 0 = caractère de préfixe/suffixe",
            "caracteres_total": total,
            "label_0": lab[0], "label_1": lab[1],
            "pct_label_1": round(100 * lab[1] / total, 2),
            "poids_pos_weight_suggere": round(lab[0] / lab[1], 4),  # pour BCEWithLogitsLoss si besoin
        },
        "prefixes": {
            "distincts": len(prefixes),
            "top_20": dict(prefixes.most_common(20)),
            "morphemes": dict(Counter(m for r in rows for m in toks(r["prefixe"])).most_common()),
        },
        "suffixes": {
            "distincts": len(suffixes),
            "top_20": dict(suffixes.most_common(20)),
            "morphemes": dict(Counter(m for r in rows for m in toks(r["suffixe"])).most_common()),
        },
        "annotations_a_decider": {
            "ta_marbuta_dans_stem": sum(1 for r in rows if r["stem"].endswith("ة")),
            "ta_marbuta_en_suffixe": sum(1 for r in rows if toks(r["suffixe"])[:1] == ["ة"]),
            "note": "convention incohérente dans les données sources : ة tantôt dans le stem, tantôt en suffixe",
        },
        "valide_pour_ml": True,
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("labels", "annotations_a_decider")}, ensure_ascii=False, indent=2))
    print("lignes:", st["lignes"], "| violations:", st["violations"], "| structure:", st["structure"])


if __name__ == "__main__":
    main()
