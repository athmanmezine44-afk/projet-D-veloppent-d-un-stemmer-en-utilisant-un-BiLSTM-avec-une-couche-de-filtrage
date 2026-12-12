"""Phase 2 : nettoyage et validation du dataset (sans split, sans modèle).

Principes :
- l'original n'est jamais modifié (empreinte SHA-256 vérifiée avant/après) ;
- on corrige plutôt que supprimer ; seules les lignes impossibles à corriger ou en double sont retirées ;
- prefixe/suffixe vides = absence d'affixe (valeur valide, conservée) ; mot/stem vides = ligne invalide.

Usage : python scripts/clean_dataset.py
Sorties : dataset/processed/cleaned_dataset.tsv, results/cleaning_report.json
"""
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from audit_dataset import ARABIC_LETTERS, KNOWN_PREFIXES, KNOWN_SUFFIXES, PRONOUNS, fem_stems, ta_in_stem

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dataset_200k_mots.tsv"
DST = ROOT / "dataset" / "processed" / "cleaned_dataset.tsv"
REPORT = ROOT / "results" / "cleaning_report.json"
SEP = "+"
COLS = ["mot", "prefixe", "stem", "suffixe"]


def toks(s):
    return [t for t in s.split(SEP) if t]


def make(p, stem, s):
    return {"mot": "".join(p) + stem + "".join(s), "prefixe": SEP.join(p), "stem": stem, "suffixe": SEP.join(s)}


def bad_ortho(mot):
    return "ة" in mot[:-1] or "ى" in mot[:-1]


def correct(r, fem):
    """Retourne (ligne, corrections) ou (None, raison) si la ligne n'est pas corrigeable.
    fem : stems connus au féminin (voir audit_dataset.fem_stems)."""
    if not r["mot"] or not r["stem"]:
        return None, "valeur_manquante"
    p, stem, s = toks(r["prefixe"]), r["stem"], toks(r["suffixe"])
    fixes = []
    # 1. contraction ل + ال : une seule notation, لل
    out, i = [], 0
    while i < len(p):
        if p[i] == "ل" and i + 1 < len(p) and p[i + 1] in ("ل", "ال"):
            out.append("لل")
            fixes.append("notation_lil")
            i += 2
        else:
            out.append(p[i])
            i += 1
    p = out
    # 2. morphèmes lexicaux rangés dans le préfixe -> stem (ex. يمكن | هما -> stem يمكن + suffixe هما)
    k = next((i for i, t in enumerate(p) if t not in KNOWN_PREFIXES), len(p))
    if k < len(p):
        lex, p = "".join(p[k:]), p[:k]
        if stem in PRONOUNS:
            s, stem = [stem] + s, lex
        else:
            stem = lex + stem
        fixes.append("prefixe_lexical_vers_stem")
    if any(t not in KNOWN_SUFFIXES for t in s):
        return None, "suffixe_non_clitique"
    # 3. orthographe devant un suffixe, selon la convention du dataset (مدين + ت+ها ; محتوا + ها)
    if "ى" in stem[:-1]:
        stem = stem[:-1].replace("ى", "ي") + stem[-1]
        fixes.append("alif_maqsura_interne")
    if s and stem.endswith("ة"):
        stem = stem[:-1]
        if not (s[0][0] in "تة" or s[0] == "ات"):  # sinon ة déjà doublé dans l'original : الفصاحةة, هنديةتهما
            s = ["ت"] + s
        fixes.append("ta_marbuta_vers_ta")
    elif ta_in_stem(make(p, stem, s), fem):
        stem, s = stem[:-1], ["ت"] + s  # حالت|ه -> حال|ت+ه
        fixes.append("ta_sorti_du_stem")
    if s and stem.endswith("ى"):
        stem = stem[:-1] + "ا"
        fixes.append("alif_maqsura_vers_alif")
    new = make(p, stem, s)
    if "للل" in new["mot"]:
        return None, "lam_triple"  # لللعب : orthographe et segmentation de للعب ambiguës
    if not stem or bad_ortho(new["mot"]):
        return None, "orthographe_non_corrigeable"
    return new, fixes


def self_test():
    """Cas connus de l'audit : (prefixe, stem, suffixe) -> attendu, ou None si la ligne est retirée."""
    fem = {"حال"}
    cases = [
        (("ف", "محكمة", "ها"), ("ف", "محكم", "ت+ها")),
        (("ال", "فصاحة", "ة"), ("ال", "فصاح", "ة")),
        (("ك", "هندية", "ت+هما"), ("ك", "هندي", "ت+هما")),
        (("", "أتى", "ها"), ("", "أتا", "ها")),
        (("ل+ال", "ثور", "ة"), ("لل", "ثور", "ة")),
        (("و+ل+ل", "جبين", ""), ("و+لل", "جبين", "")),
        (("و", "حالت", "ه"), ("و", "حال", "ت+ه")),
        (("ب+يمكن", "هما", ""), ("ب", "يمكن", "هما")),
        (("", "كتاب", ""), ("", "كتاب", "")),  # ligne valide : inchangée
        (("ل+ال", "لعب", ""), None),
        (("و", "ب", "ذلك"), None),
    ]
    for (p, st, s), want in cases:
        row = make(toks(p), st, toks(s))
        got, _ = correct(row, fem)
        got = got and (got["prefixe"], got["stem"], got["suffixe"])
        assert got == want, f"{row['mot']}: {got} != {want}"


def validate(rows, fem):
    """Compte les violations des règles du dataset. Après nettoyage, tout doit être à 0."""
    v = Counter()
    mots = Counter(r["mot"] for r in rows)
    for r in rows:
        p, s = toks(r["prefixe"]), toks(r["suffixe"])
        checks = {
            "valeur_manquante": not r["mot"] or not r["stem"],
            "reconstruction_echouee": "".join(p) + r["stem"] + "".join(s) != r["mot"],
            "caractere_non_arabe": any(ch not in ARABIC_LETTERS for ch in r["mot"]),
            "doublon_mot": mots[r["mot"]] > 1,
            "orthographe_ta_ou_alif": bad_ortho(r["mot"]),
            "lam_triple": "للل" in r["mot"],
            "notation_lil": any(a == "ل" and b in ("ل", "ال") for a, b in zip(p, p[1:])),
            "prefixe_non_clitique": any(t not in KNOWN_PREFIXES for t in p),
            "suffixe_non_clitique": any(t not in KNOWN_SUFFIXES for t in s),
            "ta_double": r["suffixe"].startswith(("ت+ت", "ت+ة", "ت+ات")),
            "ta_marbuta_dans_stem": ta_in_stem(r, fem),
        }
        v.update(k for k, bad in checks.items() if bad)
    return v


def stats(rows, fem):
    struct = Counter(" + ".join(c for c in ("prefixe", "suffixe") if r[c]) or "sans_affixe" for r in rows)
    return {
        "lignes": len(rows),
        "mots_uniques": len({r["mot"] for r in rows}),
        "stems_uniques": len({r["stem"] for r in rows}),
        "vides_par_colonne": {c: sum(1 for r in rows if not r[c]) for c in COLS},
        "structure": dict(struct.most_common()),
        "longueur_moyenne_mot": round(statistics.fmean(len(r["mot"]) for r in rows), 3),
        "longueur_moyenne_stem": round(statistics.fmean(len(r["stem"]) for r in rows), 3),
        "violations": dict(validate(rows, fem).most_common()),
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    self_test()
    hash_before = sha256(SRC)
    with open(SRC, encoding="utf-8-sig", newline="") as f:  # utf-8-sig : retire le BOM
        original = list(csv.DictReader(f, delimiter="\t"))
    fem = fem_stems(original)

    # --- 1. corrections ligne par ligne
    fixes, examples, removed, corrected = Counter(), {}, [], []
    for n, r in enumerate(original, start=2):  # n = numéro de ligne dans le fichier (en-tête = 1)
        new, info = correct(r, fem)
        if new is None:
            removed.append({"ligne": n, "raison": info, **r})
            continue
        fixes.update(info)
        for fx in info:
            examples.setdefault(fx, []).append(f"{r['mot']} ({r['prefixe']}|{r['stem']}|{r['suffixe']}) -> "
                                               f"{new['mot']} ({new['prefixe']}|{new['stem']}|{new['suffixe']})")
        corrected.append((n, r, new, bool(info)))

    # --- 2. doublons créés par la correction (l'original n'en a aucun)
    by_mot = {}
    for item in corrected:
        by_mot.setdefault(item[2]["mot"], []).append(item)
    keep, dupes = set(), Counter()
    for items in by_mot.values():
        # garder de préférence la ligne qui était déjà valide sans correction
        best = min(items, key=lambda it: (it[3], it[0]))
        keep.add(best[0])
        for n, r, new, _ in items:
            if n == best[0]:
                continue
            same = (new["prefixe"], new["stem"], new["suffixe"]) == (best[2]["prefixe"], best[2]["stem"], best[2]["suffixe"])
            reason = "doublon_identique" if same else "doublon_segmentation_differente"
            dupes[reason] += 1
            removed.append({"ligne": n, "raison": reason, **r})
    cleaned = [new for n, _, new, _ in corrected if n in keep]

    # --- 3. validations automatiques
    after = stats(cleaned, fem)
    assert not after["violations"], f"violations restantes : {after['violations']}"
    assert len(cleaned) + len(removed) == len(original)
    DST.parent.mkdir(parents=True, exist_ok=True)
    with open(DST, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(cleaned)
    with open(DST, encoding="utf-8", newline="") as f:  # relecture : ce qui est écrit est ce qui a été validé
        assert list(csv.DictReader(f, delimiter="\t")) == cleaned
    assert sha256(SRC) == hash_before, "le dataset original a été modifié"

    report = {
        "source": SRC.name,
        "sortie": DST.relative_to(ROOT).as_posix(),
        "original_intact": {"sha256": hash_before, "verifie_apres_nettoyage": True},
        "valeurs_manquantes": "prefixe/suffixe vides conservés (= pas d'affixe) ; mot/stem vides = ligne retirée",
        "avant": stats(original, fem),
        "apres": after,
        "corrections": {
            "lignes_corrigees": sum(1 for n, _, _, changed in corrected if changed and n in keep),
            "par_type": dict(fixes.most_common()),
            "exemples": {k: v[:5] for k, v in examples.items()},
        },
        "suppressions": {
            "total": len(removed),
            "pct": round(100 * len(removed) / len(original), 3),
            "par_raison": dict(Counter(x["raison"] for x in removed).most_common()),
            "lignes": sorted(removed, key=lambda x: x["ligne"]),
        },
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("avant", "apres")} | {
        "corrections": {k: report["corrections"][k] for k in ("lignes_corrigees", "par_type")},
        "suppressions": {k: report["suppressions"][k] for k in ("total", "pct", "par_raison")},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
