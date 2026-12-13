import pandas as pd
import os

from sklearn.model_selection import GroupShuffleSplit

# Chemins
INPUT_FILE = "dataset/processed/dataset_harmonized.tsv"  # sortie de l'étape 03b
OUTPUT_DIR = "dataset/splits"

# Charger les données
df = pd.read_csv(INPUT_FILE, sep="\t", dtype=str)

# Vérification
print("Nombre total de lignes :", len(df))

# Groupes : chaque stem appartient à un seul ensemble
groups = df["stem"]

# Première séparation : 80% train/validation et 20% test
splitter1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_val_idx, test_idx = next(
    splitter1.split(df, groups=groups)
)

train_val = df.iloc[train_val_idx].copy()
test = df.iloc[test_idx].copy()

# Deuxième séparation : 90% train et 10% validation
# 12.5% de 80% = 10% du dataset total
splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.125,
    random_state=42
)

train_idx, val_idx = next(
    splitter2.split(
        train_val,
        groups=train_val["stem"]
    )
)

train = train_val.iloc[train_idx].copy()
validation = train_val.iloc[val_idx].copy()

# Créer le dossier
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Sauvegarder
train.to_csv(
    f"{OUTPUT_DIR}/train.tsv",
    sep="\t",
    index=False
)

validation.to_csv(
    f"{OUTPUT_DIR}/validation.tsv",
    sep="\t",
    index=False
)

test.to_csv(
    f"{OUTPUT_DIR}/test.tsv",
    sep="\t",
    index=False
)

# Vérifier les groupes
train_stems = set(train["stem"])
val_stems = set(validation["stem"])
test_stems = set(test["stem"])

print("\n========== RESULTATS ==========")

print("Train :", len(train))
print("Validation :", len(validation))
print("Test :", len(test))

print("\n========== VERIFICATION DES FUITES ==========")

print("Train / Validation :", len(train_stems & val_stems))
print("Train / Test :", len(train_stems & test_stems))
print("Validation / Test :", len(val_stems & test_stems))

print("\nFichiers sauvegardés dans :", OUTPUT_DIR)
