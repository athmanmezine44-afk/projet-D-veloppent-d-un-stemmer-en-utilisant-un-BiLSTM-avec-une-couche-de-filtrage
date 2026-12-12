"""Corrige et équilibre le dataset en exactement 200 000 lignes, sans modifier l'original.

Équilibre visé : ~25 % par structure (sans affixe / préfixe seul / suffixe seul / préfixe+suffixe).
Les mots ajoutés sont de vrais mots obtenus en retirant des clitiques à des mots existants
(ex. وبكتابهم -> كتابهم, كتابه -> كتاب).

Usage : python scripts/balance_dataset.py
Sorties : dataset/dataset_200k_equilibre.tsv, dataset/dataset_200k_equilibre.csv, results/balance_report.json
"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dataset_200k_mots.tsv"
DST = ROOT / "dataset" / "dataset_200k_equilibre.tsv"
REPORT = ROOT / "results" / "balance_report.json"
TOTAL = 200_000
SEED = 42
SEP = "+"
COLS = ["mot", "prefixe", "stem", "suffixe"]

# mêmes règles que l'audit et le nettoyage
from audit_dataset import KNOWN_PREFIXES as CLITIC_PREFIXES, fem_stems
from clean_dataset import bad_ortho, correct, make, self_test, toks
# Pronoms dont le retrait laisse un mot valide (ي/ني exclus : le stem est souvent tronqué)
STRIPPABLE = {"ه", "ها", "هم", "هن", "هما", "ك", "كم", "كن", "كما", "نا"}
CAT_NAMES = {(False, False): "sans_affixe", (True, False): "prefixe_seul",
             (False, True): "suffixe_seul", (True, True): "prefixe_et_suffixe"}


def cat(r):
    return (bool(r["prefixe"]), bool(r["suffixe"]))


def candidates(rows):
    """Mots dérivés par retrait de clitiques : suffixe seul et sans affixe."""
    s_only, bare = {}, {}
    for r in rows:
        stem, s = r["stem"], toks(r["suffixe"])
        if r["prefixe"] and s:
            g = make([], stem, s)
            s_only.setdefault(g["mot"], g)
        # stem nu : pas de stem en ا/ئ/ؤ (forme isolée différente : محتوا -> محتوى, شيئ -> شيء)
        if len(s) == 1 and s[0] in STRIPPABLE and len(stem) >= 2 and stem[-1] not in "ائؤ":
            g = make([], stem, [])
            bare.setdefault(g["mot"], g)
    return {(False, True): s_only, (False, False): bare}


def main():
    self_test()
    rnd = random.Random(SEED)
    with open(SRC, encoding="utf-8-sig", newline="") as f:
        original = list(csv.DictReader(f, delimiter="\t"))
    assert len(original) == TOTAL, len(original)

    # --- 1. corrections
    fem = fem_stems(original)
    fixes, rejected, rows, seen = Counter(), Counter(), [], {r["mot"] for r in original}
    corrected_dupes = 0
    for r in original:
        new, info = correct(r, fem)
        if new is None:
            rejected[info] += 1
            continue
        fixes.update(info)
        if new["mot"] != r["mot"] and new["mot"] in seen:  # la forme corrigée existe déjà
            corrected_dupes += 1
            continue
        seen.add(new["mot"])
        rows.append(new)
    before = Counter(cat(r) for r in original)

    # --- 2. cibles par catégorie
    words = {r["mot"] for r in rows}
    cands = {c: [g for m, g in d.items() if m not in words] for c, d in candidates(rows).items()}
    bare_words = {g["mot"] for g in cands[(False, False)]}  # un mot peut être candidat dans 2 catégories
    cands[(False, True)] = [g for g in cands[(False, True)] if g["mot"] not in bare_words]
    have = Counter(cat(r) for r in rows)
    quarter = TOTAL // 4
    target = {c: min(quarter, have[c] + len(cands.get(c, []))) for c in CAT_NAMES}
    rest = TOTAL - target[(False, False)] - target[(False, True)]
    target[(True, False)], target[(True, True)] = rest // 2, rest - rest // 2

    # --- 3. ajouts : stems les plus rares d'abord, pour élargir la couverture
    stem_count = Counter(r["stem"] for r in rows)
    added, gen_words = Counter(), set()
    for c, pool in cands.items():
        need = target[c] - have[c]
        if need <= 0:
            continue
        rnd.shuffle(pool)
        pool.sort(key=lambda g: stem_count[g["stem"]])
        for g in pool[:need]:
            rows.append(g)
            gen_words.add(g["mot"])
            stem_count[g["stem"]] += 1
        added[c] = min(need, len(pool))

    # --- 4. retraits : stems les plus répétés d'abord, sans faire disparaître un stem
    have = Counter(cat(r) for r in rows)
    combo = Counter((r["prefixe"], r["suffixe"]) for r in rows)
    order = list(range(len(rows)))
    rnd.shuffle(order)
    order.sort(key=lambda i: (-stem_count[rows[i]["stem"]], -combo[(rows[i]["prefixe"], rows[i]["suffixe"])]))
    drop, removed = set(), Counter()
    for keep_stems in (True, False):  # 2e passe seulement si la 1re ne suffit pas
        for i in order:
            c = cat(rows[i])
            if i in drop or have[c] <= target[c] or (keep_stems and stem_count[rows[i]["stem"]] <= 1):
                continue
            drop.add(i)
            have[c] -= 1
            removed[c] += 1
            stem_count[rows[i]["stem"]] -= 1
    final = [r for i, r in enumerate(rows) if i not in drop]
    rnd.shuffle(final)

    # --- 5. vérifications
    assert len(final) == TOTAL, len(final)
    assert len({r["mot"] for r in final}) == TOTAL, "mots dupliqués"
    for r in final:
        assert r["prefixe"].replace(SEP, "") + r["stem"] + r["suffixe"].replace(SEP, "") == r["mot"], r
        assert not bad_ortho(r["mot"]) and "للل" not in r["mot"], r
        assert all(t in CLITIC_PREFIXES for t in toks(r["prefixe"])), r
        assert not r["suffixe"].startswith(("ت+ت", "ت+ة", "ت+ات")), r

    DST.parent.mkdir(exist_ok=True)
    # TSV pour l'entraînement ; CSV en utf-8-sig pour que Excel affiche l'arabe correctement
    for path, delim, enc in ((DST, "\t", "utf-8"), (DST.with_suffix(".csv"), ",", "utf-8-sig")):
        with open(path, "w", encoding=enc, newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, delimiter=delim, lineterminator="\n")
            w.writeheader()
            w.writerows(final)

    after = Counter(cat(r) for r in final)
    pct = lambda n: round(100 * n / TOTAL, 2)
    orig = {r["mot"]: r for r in original}
    report = {
        "source": SRC.name, "sortie": str(DST.relative_to(ROOT)).replace("\\", "/"), "graine": SEED,
        "nb_lignes": len(final),
        "repartition_avant": {CAT_NAMES[c]: {"n": before[c], "pct": pct(before[c])} for c in CAT_NAMES},
        "repartition_apres": {CAT_NAMES[c]: {"n": after[c], "pct": pct(after[c])} for c in CAT_NAMES},
        "corrections_appliquees": dict(fixes),
        "lignes_non_corrigeables_retirees": dict(rejected),
        "lignes_corrigees_doublons_retirees": corrected_dupes,
        "mots_generes_ajoutes": {CAT_NAMES[c]: n for c, n in added.items()},
        "lignes_retirees_pour_equilibrer": {CAT_NAMES[c]: n for c, n in removed.items()},
        "origine_des_lignes_finales": dict(Counter(
            "generee" if r["mot"] in gen_words else
            "originale" if orig.get(r["mot"]) == r else "corrigee" for r in final)),
        "stems_uniques": {"avant": len({r["stem"] for r in original}), "apres": len({r["stem"] for r in final})},
        "exemples_generes": [r for r in final if r["mot"] in gen_words][:15],
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "exemples_generes"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
