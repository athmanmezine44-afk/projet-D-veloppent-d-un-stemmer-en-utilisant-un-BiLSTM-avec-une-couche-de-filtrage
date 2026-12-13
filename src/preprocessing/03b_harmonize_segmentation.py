"""Étape 03b : harmoniser la segmentation des suffixes flexionnels, puis recalculer les labels.

Le dataset range la même terminaison tantôt dans le stem, tantôt en suffixe (ex. للسنة -> سنة mais
للأندية -> أندي + ة). Le modèle apprend alors deux règles contradictoires. Règles appliquées :
- ة : toujours en suffixe (marque du féminin ; convention majoritaire, 70 % des cas) ;
- ات, ون, ين, ان : en suffixe seulement si le même stem apparaît ailleurs avec ce suffixe
  (وزارات -> وزار + ات), pour ne pas couper les pluriels brisés (أوقات, أصوات).
ي, ت, ا, ن ne sont pas touchés : ils appartiennent souvent à la racine (فلكي, بيت).

Entrée : dataset/processed/dataset_with_labels.tsv (étape 03)
Sortie : dataset/processed/dataset_harmonized.tsv (lue par l'étape 04)
Lancer depuis la racine : python src/preprocessing/03b_harmonize_segmentation.py
"""
import csv
import json
from collections import Counter

INPUT_FILE = "dataset/processed/dataset_with_labels.tsv"
OUTPUT_FILE = "dataset/processed/dataset_harmonized.tsv"
REPORT_FILE = "results/harmonization_report.json"
PLURAL_SUFFIXES = ("ات", "ون", "ين", "ان")


def toks(s):
    return [t for t in s.split("+") if t]


def harmonize(row, seen):
    """Renvoie (stem, suffixe, règle appliquée ou None)."""
    stem, suf = row["stem"], toks(row["suffixe"])
    if stem.endswith("ة") and len(stem) >= 3:
        assert not suf, row  # ة est toujours la dernière lettre du mot
        return stem[:-1], "ة", "ة"
    for x in PLURAL_SUFFIXES:
        base = stem[:-len(x)]
        if stem.endswith(x) and len(base) >= 2 and base in seen[x]:
            return base, "+".join([x] + suf), x
    return stem, row["suffixe"], None


def labels(prefixe, stem, suffixe):
    return [0] * len(prefixe.replace("+", "")) + [1] * len(stem) + [0] * len(suffixe.replace("+", ""))


def main():
    with open(INPUT_FILE, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fields, rows = reader.fieldnames, list(reader)
    # stems déjà vus avec chaque suffixe de pluriel, calculés sur les données d'origine (une seule passe)
    seen = {x: {r["stem"] for r in rows if toks(r["suffixe"])[:1] == [x]} for x in PLURAL_SUFFIXES}

    changes, examples = Counter(), {}
    for r in rows:
        stem, suf, rule = harmonize(r, seen)
        if rule:
            changes[rule] += 1
            examples.setdefault(rule, []).append(f"{r['mot']} : {r['stem']}|{r['suffixe']} -> {stem}|{suf}")
            r["stem"], r["suffixe"] = stem, suf
            r["labels"] = json.dumps(labels(r["prefixe"], stem, suf))
        # validation : le mot se reconstruit et il y a un label par caractère
        assert r["prefixe"].replace("+", "") + r["stem"] + r["suffixe"].replace("+", "") == r["mot"], r
        assert len(json.loads(r["labels"])) == len(r["mot"]), r

    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    report = {"lignes": len(rows), "lignes_modifiees": sum(changes.values()), "par_regle": dict(changes),
              "exemples": {k: v[:5] for k, v in examples.items()}}
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
