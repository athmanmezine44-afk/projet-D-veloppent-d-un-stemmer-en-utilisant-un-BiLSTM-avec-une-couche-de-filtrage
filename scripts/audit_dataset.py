"""Audit (lecture seule) du dataset de segmentation arabe : mot / prefixe / stem / suffixe.

Usage : python scripts/audit_dataset.py [chemin_dataset]
Sorties : results/dataset_report.json, results/dataset_anomalies.csv
"""
import csv
import json
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dataset_200k_mots.tsv"
OUT = ROOT / "results"
NAME = "dataset" if len(sys.argv) == 1 else DATA.stem  # ne pas écraser le rapport du dataset original
COLS = ["mot", "prefixe", "stem", "suffixe"]

ARABIC_LETTERS = {chr(c) for c in range(0x0621, 0x064B)} - {"ـ"}  # ء..ي sans tatweel
DIACRITICS = {chr(c) for c in range(0x064B, 0x0653)} | {"ٰ"}
SEP = "+"
# Inventaires de clitiques attendus (dérivés des morphèmes fréquents du dataset)
KNOWN_PREFIXES = {"و", "ف", "ب", "ك", "ل", "لل", "ال", "س", "أ"}
KNOWN_SUFFIXES = {"ه", "ها", "هم", "هن", "هما", "ك", "كم", "كن", "كما", "ي", "ني", "نى", "نا", "ة", "ت", "ات",
                  "ون", "ين", "ان", "وا", "ا", "ن", "و", "ى", "تم", "تن", "تما", "تمو", "كمو", "تا", "يه"}
PRONOUNS = {"ه", "ها", "هم", "هن", "هما", "ما"}


def fem_stems(rows):
    """Stems vus au féminin, avec le suffixe ة (ex. حال pour حالة)."""
    stems = set()
    for r in rows:
        if r["suffixe"].split(SEP)[0] == "ة":
            stems.add(r["stem"])
        if r["stem"].endswith("ة"):
            stems.add(r["stem"][:-1])
    return stems


def ta_in_stem(r, fem):
    """ة écrit ت mais laissé dans le stem : حالت|ه au lieu de la convention حال|ت+ه."""
    stem, s0 = r["stem"], r["suffixe"].split(SEP)[0]
    return (bool(r["suffixe"]) and s0[0] not in "تة" and s0 != "ات" and stem.endswith("ت")
            and not stem.endswith("ات") and stem[:-1] in fem)


def char_class(ch):
    if ch in ARABIC_LETTERS:
        return "lettre_arabe"
    if ch in DIACRITICS:
        return "diacritique"
    if ch == "ـ":
        return "tatweel"
    if ch == SEP:
        return "separateur_plus"
    if "٠" <= ch <= "٩" or "۰" <= ch <= "۹":
        return "chiffre_arabe"
    if ch.isdigit():
        return "chiffre_latin"
    if ch.isascii() and ch.isalpha():
        return "lettre_latine"
    if ch.isspace():
        return "espace"
    if unicodedata.category(ch) in ("Cf", "Cc"):
        return "invisible_controle"
    if "ﭐ" <= ch <= "﷿" or "ﹰ" <= ch <= "﻿":
        return "forme_presentation_arabe"
    if "؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ":
        return "arabe_etendu_non_standard"  # ex. ی ک (persan/ourdou)
    return "autre"


def length_stats(values):
    lens = sorted(len(v) for v in values)
    if not lens:
        return {}
    q = lambda p: lens[min(len(lens) - 1, int(p * len(lens)))]
    return {
        "min": lens[0], "max": lens[-1], "moyenne": round(statistics.fmean(lens), 3),
        "mediane": statistics.median(lens), "ecart_type": round(statistics.pstdev(lens), 3),
        "p05": q(0.05), "p95": q(0.95), "p99": q(0.99),
        "distribution": dict(sorted(Counter(lens).items())),
    }


def length_stats_counts(counter):
    v = sorted(counter.values())
    return {"moyenne": round(statistics.fmean(v), 3), "mediane": statistics.median(v), "max": v[-1],
            "stems_1_seul_mot": sum(1 for x in v if x == 1), "top_10": dict(counter.most_common(10))}


def main():
    raw = DATA.read_bytes()
    encoding = {
        "taille_octets": len(raw),
        "bom_utf8": raw.startswith(b"\xef\xbb\xbf"),
        "fins_de_ligne_crlf": raw.count(b"\r\n"),
        "fins_de_ligne_lf": raw.count(b"\n") - raw.count(b"\r\n"),
    }
    try:
        text = raw.decode("utf-8")
        encoding["utf8_valide"] = True
    except UnicodeDecodeError as e:
        encoding["utf8_valide"] = False
        encoding["erreur_utf8"] = str(e)
        text = raw.decode("utf-8", errors="replace")
    encoding["caracteres_remplacement_U+FFFD"] = text.count("�")

    lines = text.lstrip("﻿").splitlines()
    header = lines[0].split("\t")
    anomalies = []  # (ligne, mot, type, detail)

    def flag(n, row, kind, detail=""):
        anomalies.append({"ligne": n, "mot": row.get("mot", ""), "prefixe": row.get("prefixe", ""),
                          "stem": row.get("stem", ""), "suffixe": row.get("suffixe", ""),
                          "type": kind, "detail": detail})

    rows = []  # (num_ligne_fichier, dict)
    bad_field_count = Counter()
    empty_lines = 0
    for n, line in enumerate(lines[1:], start=2):
        if not line.strip():
            empty_lines += 1
            continue
        parts = line.split("\t")
        if len(parts) != len(COLS):
            bad_field_count[len(parts)] += 1
            flag(n, {"mot": line}, "nombre_colonnes_invalide", f"{len(parts)} champs")
            continue
        rows.append((n, dict(zip(COLS, parts))))

    # --- valeurs manquantes / espaces parasites
    missing = {c: sum(1 for _, r in rows if r[c] == "") for c in COLS}
    whitespace = Counter()
    for n, r in rows:
        for c in COLS:
            if r[c] != r[c].strip():
                whitespace[c] += 1
                flag(n, r, "espaces_parasites", c)
            if " " in r[c].strip():
                flag(n, r, "espace_interne", c)
        if r["mot"] == "":
            flag(n, r, "mot_vide")
        if r["stem"] == "":
            flag(n, r, "stem_vide")

    # --- doublons
    full = Counter(tuple(r[c] for c in COLS) for _, r in rows)
    by_word = {}
    for _, r in rows:
        by_word.setdefault(r["mot"], set()).add((r["prefixe"], r["stem"], r["suffixe"]))
    ambiguous = {w: s for w, s in by_word.items() if len(s) > 1}
    seen = set()
    for n, r in rows:
        key = tuple(r[c] for c in COLS)
        if key in seen:
            flag(n, r, "doublon_exact")
        seen.add(key)
        if r["mot"] in ambiguous:
            flag(n, r, "mot_segmentations_multiples", f"{len(ambiguous[r['mot']])} segmentations")

    # --- caractères
    chars_by_col = {c: Counter() for c in COLS}
    for n, r in rows:
        for c in COLS:
            chars_by_col[c].update(r[c])
            bad = sorted({char_class(ch) for ch in r[c]} - {"lettre_arabe"} - ({"separateur_plus"} if c in ("prefixe", "suffixe") else set()))
            for b in bad:
                flag(n, r, f"caractere_{b}", f"{c}: " + " ".join(f"U+{ord(ch):04X}" for ch in sorted(set(r[c])) if char_class(ch) == b))
    all_chars = Counter()
    for cnt in chars_by_col.values():
        all_chars.update(cnt)
    char_report = {
        "nb_caracteres_distincts": len(all_chars),
        "occurrences_par_classe": dict(Counter(char_class(ch) for ch in all_chars.elements())),
        "caracteres_non_lettres_arabes": {
            f"U+{ord(ch):04X} {unicodedata.name(ch, '?')}": n
            for ch, n in all_chars.most_common() if char_class(ch) != "lettre_arabe"
        },
        "inventaire_lettres": {ch: n for ch, n in all_chars.most_common() if char_class(ch) == "lettre_arabe"},
        "normalisation_NFC_differente": sum(1 for _, r in rows if any(unicodedata.normalize("NFC", r[c]) != r[c] for c in COLS)),
    }

    # --- reconstruction
    recon_ok, recon_fail, recon_ll = 0, 0, 0
    for n, r in rows:
        p = r["prefixe"].replace(SEP, "")
        s = r["suffixe"].replace(SEP, "")
        if p + r["stem"] + s == r["mot"]:
            recon_ok += 1
            if r["prefixe"].endswith("لل") or r["prefixe"] == "لل":
                recon_ll += 1
        else:
            recon_fail += 1
            flag(n, r, "reconstruction_echouee", f"{p}|{r['stem']}|{s} -> {p + r['stem'] + s}")

    # --- incohérences morphologiques
    fem = fem_stems(r for _, r in rows)
    for n, r in rows:
        if r["stem"] and len(r["stem"]) == 1:
            flag(n, r, "stem_1_caractere")
        if r["stem"] and r["stem"] == r["prefixe"].replace(SEP, ""):
            flag(n, r, "stem_egal_prefixe")
        for c in ("prefixe", "suffixe"):
            v = r[c]
            if v.startswith(SEP) or v.endswith(SEP) or SEP * 2 in v:
                flag(n, r, "separateur_mal_forme", c)
        if r["prefixe"] == "" and r["suffixe"] == "" and r["stem"] != r["mot"]:
            flag(n, r, "sans_affixe_mais_stem_different")
        # orthographe : ة et ى ne peuvent apparaître qu'en fin de mot
        if "ة" in r["mot"][:-1]:
            flag(n, r, "ta_marbuta_non_finale", "ة suivie d'un suffixe (attendu ت)" if r["stem"].endswith("ة") and r["suffixe"] else "ة à l'intérieur du stem (mots collés ?)")
        if "ى" in r["mot"][:-1]:
            flag(n, r, "alif_maqsura_non_finale")
        bad_p = [m for m in r["prefixe"].split(SEP) if m and m not in KNOWN_PREFIXES]
        if bad_p:
            flag(n, r, "prefixe_non_clitique", "+".join(bad_p))
        bad_s = [m for m in r["suffixe"].split(SEP) if m and m not in KNOWN_SUFFIXES]
        if bad_s:
            flag(n, r, "suffixe_non_clitique", "+".join(bad_s))
        if r["stem"] in PRONOUNS and r["prefixe"] and not r["suffixe"]:
            flag(n, r, "stem_pronom_decalage", "le vrai stem est probablement dans prefixe")
        if r["stem"].startswith("ال") and ("ال" in r["prefixe"].split(SEP) or r["prefixe"].endswith("لل")):
            flag(n, r, "article_double")
        pairs = list(zip(r["prefixe"].split(SEP), r["prefixe"].split(SEP)[1:]))
        if ("ل", "ل") in pairs:
            flag(n, r, "notation_lil_incoherente", "ل+ل au lieu de لل")
        elif ("ل", "ال") in pairs:
            flag(n, r, "notation_lil_incoherente", "ل+ال non contracté (mot en لال...)")
        elif any(a == b for a, b in pairs):  # ex. و+و, ب+ب
            flag(n, r, "clitique_double", "+".join(a for a, b in pairs if a == b))
        st = r["suffixe"].split(SEP)
        if len(st) > 1 and st[0] == "ت" and st[1] in ("ت", "ة", "ات"):
            flag(n, r, "ta_double", r["suffixe"])
        if "للل" in r["mot"]:
            flag(n, r, "lam_triple")
        if ta_in_stem(r, fem):
            flag(n, r, "ta_marbuta_dans_stem", f"attendu : {r['stem'][:-1]} | ت+{r['suffixe']}")

    prefixes = Counter(r["prefixe"] for _, r in rows)
    suffixes = Counter(r["suffixe"] for _, r in rows)
    prefix_morphemes = Counter(m for _, r in rows for m in r["prefixe"].split(SEP) if m)
    suffix_morphemes = Counter(m for _, r in rows for m in r["suffixe"].split(SEP) if m)
    rare_threshold = 3
    for n, r in rows:
        if r["prefixe"] and prefixes[r["prefixe"]] <= rare_threshold:
            flag(n, r, "prefixe_rare", f"freq={prefixes[r['prefixe']]}")
        if r["suffixe"] and suffixes[r["suffixe"]] <= rare_threshold:
            flag(n, r, "suffixe_rare", f"freq={suffixes[r['suffixe']]}")
        if len(r["mot"]) > 20:
            flag(n, r, "mot_tres_long", f"{len(r['mot'])} caracteres")

    nb = len(rows)
    anomaly_counts = Counter(a["type"] for a in anomalies)
    report = {
        "fichier": DATA.name,
        "encodage": encoding,
        "structure": {
            "entete": header,
            "entete_conforme": header == COLS,
            "nb_lignes_donnees": len(lines) - 1,
            "nb_lignes_valides": nb,
            "lignes_vides": empty_lines,
            "lignes_nb_colonnes_invalide": dict(bad_field_count),
        },
        "valeurs_manquantes": {
            "vides_par_colonne": missing,
            "note": "prefixe/suffixe vides = absence d'affixe (attendu) ; mot/stem vides = anomalie",
            "espaces_parasites_par_colonne": dict(whitespace),
        },
        "doublons": {
            "lignes_doublons_exacts": sum(v - 1 for v in full.values() if v > 1),
            "mots_uniques": len(by_word),
            "mots_repetes": sum(1 for _, r in rows) - len(by_word),
            "mots_avec_segmentations_contradictoires": len(ambiguous),
            "exemples_contradictions": {w: sorted(map(list, s)) for w, s in list(ambiguous.items())[:20]},
        },
        "caracteres": char_report,
        "reconstruction": {
            "regle": "prefixe.replace('+','') + stem + suffixe.replace('+','') == mot",
            "reussies": recon_ok, "echouees": recon_fail,
            "taux_reussite": round(recon_ok / nb, 6) if nb else None,
            "dont_prefixe_contracte_lil": recon_ll,  # ل + ال écrit "لل"
        },
        "statistiques": {
            "longueur_mot": length_stats([r["mot"] for _, r in rows]),
            "longueur_stem": length_stats([r["stem"] for _, r in rows if r["stem"]]),
            "ratio_stem_sur_mot_moyen": round(statistics.fmean(len(r["stem"]) / len(r["mot"]) for _, r in rows if r["mot"]), 4),
            "stems_uniques": len({r["stem"] for _, r in rows}),
            "mots_par_stem": length_stats_counts(Counter(r["stem"] for _, r in rows)),
            "mots_avec_prefixe": sum(1 for _, r in rows if r["prefixe"]),
            "mots_avec_suffixe": sum(1 for _, r in rows if r["suffixe"]),
            "mots_avec_prefixe_et_suffixe": sum(1 for _, r in rows if r["prefixe"] and r["suffixe"]),
            "mots_sans_affixe": sum(1 for _, r in rows if not r["prefixe"] and not r["suffixe"]),
            "mots_stem_egal_mot": sum(1 for _, r in rows if r["stem"] == r["mot"]),
            "nb_prefixes_distincts": len(prefixes) - ("" in prefixes),
            "nb_suffixes_distincts": len(suffixes) - ("" in suffixes),
            "top_prefixes": dict(prefixes.most_common(40)),
            "top_suffixes": dict(suffixes.most_common(40)),
            "morphemes_prefixes": dict(prefix_morphemes.most_common()),
            "morphemes_suffixes": dict(suffix_morphemes.most_common()),
            "prefixes_rares_freq_le_3": sorted(k for k, v in prefixes.items() if k and v <= rare_threshold),
            "suffixes_rares_freq_le_3": sorted(k for k, v in suffixes.items() if k and v <= rare_threshold),
        },
        "anomalies": {
            "total_signalements": len(anomalies),
            "lignes_concernees": len({a["ligne"] for a in anomalies}),
            "par_type": dict(anomaly_counts.most_common()),
            "fichier_csv": f"results/{NAME}_anomalies.csv" if anomalies else None,
        },
    }

    OUT.mkdir(exist_ok=True)
    (OUT / f"{NAME}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if anomalies:
        with open(OUT / f"{NAME}_anomalies.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["ligne", "type", "detail", "mot", "prefixe", "stem", "suffixe"])
            w.writeheader()
            w.writerows(sorted(anomalies, key=lambda a: (a["ligne"], a["type"])))

    # self-check minimal
    assert recon_ok + recon_fail == nb
    assert sum(1 for _, r in rows if r["mot"] == "") == missing["mot"]
    print(json.dumps({k: report[k] for k in ("encodage", "structure", "valeurs_manquantes", "reconstruction", "anomalies")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
