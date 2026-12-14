# Développement d'un stemmer arabe avec un BiLSTM et une couche de filtrage

Projet réalisé par **Mansouri Taoufik** et **Mezine Athman**.

Le modèle lit un mot arabe caractère par caractère. Pour chaque caractère, il dit s'il appartient au **stem** (1) ou à un **affixe** (0). Le stem est le bloc continu des caractères prédits 1.

```
والكتاب   →  وال + كتاب
فسيكتبونها →  فس + يكتبون + ها
بالمدرسة  →  بال + مدرس + ة
```

## Architecture

```
mot (ids de caractères, B × L)
  → Embedding de caractères   (Taoufik)  B × L × 64
  → BiLSTM bidirectionnel     (Athmane)  B × L × 256   contexte gauche→droite et droite→gauche
  → Feature Gate (filtrage)   (Taoufik)  G = σ(H·Wg + bg),  H' = H ⊙ G
  → Dense + Sigmoïde          (Athmane)  B × L         P(caractère ∈ stem)
```

| Fichier | Rôle |
|---|---|
| [models/embedding.py](models/embedding.py) | `CharacterEmbedding` (padding_idx = 0) |
| [models/bilstm.py](models/bilstm.py) | `BiLSTMEncoder` (séquences paquetées, padding ignoré), `StemHead`, `Stemmer` |
| [models/feature_gate.py](models/feature_gate.py) | `FeatureGate` : la couche de filtrage |
| [models/model.py](models/model.py) | `build_model(...)` assemble le tout ; `gate=False` pour la comparaison |
| [models/train.py](models/train.py) | padding dynamique, perte BCE masquée, boucle d'entraînement, early stopping |
| [models/predict.py](models/predict.py) | normalisation des mots, `segment()` et `predict_stems()` |

Entraînement : Adam (lr 1e-3), lots de 64, `BCEWithLogitsLoss` masquée (le padding ne compte pas), gradient clipping 1.0, dropout 0.3, early stopping (patience 3) sur la perte de validation, graine 42.

## Données

Source : [dataset_200k_mots.tsv](dataset_200k_mots.tsv), 200 000 mots annotés (`mot`, `prefixe`, `stem`, `suffixe`). Ce fichier n'est jamais modifié.

| Étape | Script | Résultat |
|---|---|---|
| 1. Nettoyage | [scripts/clean_dataset.py](scripts/clean_dataset.py) | 199 528 lignes ; 8 158 corrigées (ى/ة en milieu de mot, notation لل…), 472 supprimées (doublons, segmentations invalides) → [results/cleaning_report.json](results/cleaning_report.json) |
| 2. Vocabulaire + encodage | [scripts/preprocess.py](scripts/preprocess.py) | 38 symboles (`<PAD>`, `<UNK>`, 36 lettres) → [dataset/processed/vocab.csv](dataset/processed/vocab.csv), [final_dataset.csv](dataset/processed/final_dataset.csv) |
| 3. Labels | [src/preprocessing/03_create_labels.py](src/preprocessing/03_create_labels.py) | un label 0/1 par caractère |
| 3b. Harmonisation | [src/preprocessing/03b_harmonize_segmentation.py](src/preprocessing/03b_harmonize_segmentation.py) | 5 434 lignes : ة et les pluriels ات/ون/ين/ان toujours segmentés comme suffixes → [results/harmonization_report.json](results/harmonization_report.json) |
| 4. Découpage | [src/preprocessing/04_split_dataset.py](src/preprocessing/04_split_dataset.py) | train 139 435 / validation 20 199 / test 39 894, groupé par stem (aucun stem partagé entre les jeux) |

## Résultats (jeu de test, 39 894 mots jamais vus)

| Métrique | Valeur |
|---|---|
| Précision par caractère | **97,6 %** |
| Precision / Recall / F1 (caractères du stem) | 98,5 % / 98,0 % / **98,2 %** |
| Exact Stem Accuracy (stem entier correct) | **88,3 %** |
| Référence sans stemming (stem = mot entier) | 14,8 % |

Exact Stem Accuracy par structure : préfixe 91,6 %, préfixe + suffixe 91,0 %, sans affixe 85,1 %, suffixe 78,4 %.
Erreurs (4 683) : stem trop court 2 575, stem trop long 1 919, stem décalé 189. Détail : [results/evaluation_report.json](results/evaluation_report.json), liste des erreurs : [results/test_errors.csv](results/test_errors.csv).

### Apport de la couche de filtrage

Même données, même graine, mêmes hyperparamètres ; seule la Feature Gate est remplacée par l'identité (`python train_model.py --sans-gate`).

| Jeu de test (39 894 mots) | Avec Feature Gate | Sans Feature Gate |
|---|---|---|
| Exact Stem Accuracy | **88,1 %** | 86,7 % |
| F1 (stem) | **98,2 %** | 98,0 % |
| Recall | **98,0 %** | 97,7 % |
| Perte de test | **0,064** | 0,070 |

La couche de filtrage apporte +1,4 point d'Exact Stem Accuracy. Sur le corpus externe (ci-dessous), l'écart est de +1,0 point (81,7 % contre 80,7 %).

### Corpus externe (texte coranique, 5 166 mots)

`python test_corpus.py dataset/external/corpus_stemming_5168.csv` → [results/corpus_report.json](results/corpus_report.json). Les diacritiques sont retirés avant la comparaison.

| Modèle | Précision car. | Precision | Recall | F1 | Exact Stem | Exact hors convention ة/ات/ون/ين/ان |
|---|---|---|---|---|---|---|
| v2 avec gate (`best.pt`) | **95,9 %** | **97,0 %** | 96,9 % | **96,9 %** | 81,7 % | **87,2 %** |
| v2 sans gate | 95,7 % | 96,7 % | 96,9 % | 96,8 % | 80,7 % | 86,0 % |
| v1 | 95,8 % | 96,2 % | **97,7 %** | **96,9 %** | **82,1 %** | 85,4 % |
| référence sans stemming | | | | | 16,5 % | |

Precision / Recall / F1 sont calculés par caractère, sur la classe « stem ».

Ce corpus laisse souvent ة et les pluriels dans le stem (صلاة), alors que notre dataset les sépare (صلا + ة) : la deuxième colonne ne compte pas cette différence de convention. Le corpus a aussi ses propres choix (ex. عليهم → stem هم), donc une partie des « erreurs » sont des désaccords d'annotation.

### Historique

| Version | Changement | Exact Stem (test) |
|---|---|---|
| v1 | modèle de base | 87,2 % ([rapport](results/evaluation_report_v1.json)) |
| v2 | harmonisation de ة et des pluriels, dropout 0.3, early stopping | 88,3 % |

Les jeux de test de v1 et v2 ne sont pas identiques (l'harmonisation change les stems), la comparaison est donc indicative.

## Utilisation

```bash
pip install -r requirements.txt

# interface de test (ouvre http://localhost:8501)
streamlit run app.py

# évaluation complète du modèle sauvegardé
python evaluate_model.py

# tests
python -m pytest
```

Depuis Python :

```python
import torch
from models.model import build_model
from models.predict import load_vocab, predict_stems

char2id = load_vocab()
model = build_model(len(char2id))
model.load_state_dict(torch.load("checkpoints/best.pt", map_location="cpu"))
print(predict_stems(["والكتاب", "فسيكتبونها"], model, char2id))  # ['كتاب', 'يكتبون']
```

## Tout reproduire depuis le fichier original

```bash
python scripts/clean_dataset.py
python scripts/preprocess.py
python src/preprocessing/03_create_labels.py
python src/preprocessing/03b_harmonize_segmentation.py
python src/preprocessing/04_split_dataset.py
python train_model.py                # → checkpoints/best.pt
python train_model.py --sans-gate    # → checkpoints/best_sans_gate.pt (comparaison)
python evaluate_model.py
```

Le pipeline de données redonne exactement les fichiers de `dataset/` (vérifié). L'entraînement avec la graine 42 redonne les mêmes métriques sur CPU et sur Colab ; les poids peuvent différer au dernier chiffre.

## Limites

- **Suffixes** : c'est le point faible (78 % exact). Le modèle garde souvent وا ou ت dans le stem (ex. وجعلوا → جعلوا au lieu de جعل).
- **Bruit dans les annotations** : la même terminaison est parfois segmentée de façons différentes dans le dataset. On estime le plafond réaliste à 90–92 % d'Exact Stem.
- Le modèle ne connaît que les 36 lettres du vocabulaire. Les diacritiques et le tatweel sont retirés avant la prédiction ; les autres caractères deviennent `<UNK>`.
