import pandas as pd
import json
import os

# Chemins
INPUT_FILE = "dataset/processed/cleaned_dataset.tsv"
OUTPUT_FILE = "dataset/processed/dataset_with_labels.tsv"

# Charger le dataset
df = pd.read_csv(INPUT_FILE, sep="\t", dtype=str).fillna("")

labels_list = []
errors = []

for index, row in df.iterrows():

    mot = row["mot"]
    prefixe = row["prefixe"].replace("+", "")
    stem = row["stem"]
    suffixe = row["suffixe"].replace("+", "")

    # Vérifier la reconstruction du mot
    reconstructed = prefixe + stem + suffixe

    if reconstructed != mot:
        errors.append(index)
        labels_list.append([])
        continue

    # Créer les labels
    labels = (
        [0] * len(prefixe)
        + [1] * len(stem)
        + [0] * len(suffixe)
    )

    # Vérifier la longueur
    if len(labels) != len(mot):
        errors.append(index)
        labels_list.append([])
        continue

    labels_list.append(labels)

# Ajouter les labels
df["labels"] = [
    json.dumps(labels, ensure_ascii=False)
    for labels in labels_list
]

# Supprimer les lignes incorrectes
if errors:
    df = df.drop(index=errors)

# Créer le dossier de sortie
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

# Sauvegarder
df.to_csv(OUTPUT_FILE, sep="\t", index=False)

print("========== RESULTATS ==========")
print("Nombre de lignes initiales :", len(labels_list))
print("Nombre de lignes incorrectes :", len(errors))
print("Nombre de lignes valides :", len(df))
print("Fichier sauvegardé :", OUTPUT_FILE)

print("\n========== EXEMPLES ==========")
print(df[["mot", "prefixe", "stem", "suffixe", "labels"]].head(10))
