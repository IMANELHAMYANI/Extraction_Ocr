# Extraction d'informations par OCR (SROIE)

Extraction de la date, du total et d'autres champs à partir de reçus scannés.

## Pipeline
Image → prétraitement → Tesseract OCR → Regex / Machine Learning → résultat structuré

## Notebooks
1. `explorationDataset.ipynb` : exploration des données
2. `ocr_tesseract.ipynb` : OCR
3. `extraction_regex.ipynb` : extraction par règles

## Données
[SROIE v2 (Kaggle)](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2), à placer dans `archive (3)/`.

## Résultats des Regex (test, 340 reçus)
| Champ | Exactitude |
|---|---|
| Date | 68,5 % |
| Total | 64,1 % |
## Machine Learning (test, 340 reçus)
| Méthode | Total | Société |
|---|---|---|
| Regex | 64,1 % | - |
| Random Forest | 69,9 % | 53,9 % |
| **Extra Trees** | **73,5 %** | **54,2 %** |

## Lancer l'API
1. Exécuter les notebooks pour créer `modele_final.joblib`
2. `pip install fastapi uvicorn python-multipart pypdfium2`
3. `python -m uvicorn api:app --reload`
4. Ouvrir http://127.0.0.1:8000/docs
## Lancer l'interface
1. `pip install "streamlit==1.50.0" "protobuf>=4.25.8,<5"`
2. `python -m streamlit run app.py`

## Résultats sur le jeu de test (340 reçus)

| Champ | Avant | Version finale |
|---|---|---|
| Total | 73,5 % | 76,8 % |
| Société | 54,2 % | 71,8 % |
| Date | 68,5 % | 70,2 % |

3 reçus dont l'OCR ne renvoie aucun texte sont comptés comme des échecs.
## Résultats sur le jeu de test (340 reçus)

| Champ | Méthode | Précision |
|---|---|---|
| Total | Extra Trees + vote par montant | 77,4 % |
| Adresse | Extra Trees + bloc de lignes + adresses connues | 75,3 % |
| Société | Extra Trees + sociétés connues | 71,8 % |
| Date | Regex | 70,2 % |
| Numéro de facture | Regex | 60,7 % (mesure manuelle, voir plus bas) |

### Amélioration du total et de l'adresse

Réglages choisis par validation croisée sur le train (GroupKFold, 5 plis), puis une seule évaluation sur le test.

| Champ | Changement | Validation croisée (train) | Test |
|---|---|---|---|
| Total | 6 nouvelles variables (multiple de 0,05 RM, paiement juste après, sous-total + taxe + arrondi, ...) + somme des probabilités par montant | 78,5 % → 80,1 % | 76,8 % → 77,4 % |
| Adresse | 8 nouvelles variables (code postal, mots JALAN / TAMAN / LOT, ...) + meilleur bloc de lignes consécutives | 71,7 % → 74,3 % | 68,5 % → 75,3 % |

Les réglages retenus sont dans `config_extraction.json`, lu par `extraction.py`. L'ancien modèle est gardé dans `modele_final_v2.joblib`.


## Interface
`streamlit run app.py` : dépôt d'une image ou d'un PDF, cadres sur les champs trouvés,
correction manuelle, export CSV et JSON.
### Numéro de facture : mesure à la main

SROIE ne fournit pas le numéro de facture. Pour le mesurer, nous avons relevé
à la main le numéro de 30 reçus tirés au hasard dans le jeu de test (dossier
`verification_numero/`, hors dépôt), puis comparé avec ce que l'application extrait.

| Version du Regex | Exact | Faux numéros (reçus sans numéro) |
|---|---|---|
| Avant (6 étiquettes, séparateurs stricts) | 25,0 % (7/28) | 0/2 |
| Après (étiquettes ajoutées, séparateurs souples, correction O/0) | **60,7 % (17/28)** | 0/2 |

Améliorations : étiquettes `Chk`, `CB#`, `TRN`, `Invoice` sans `#` ; séparateurs
comme `;` ; caractères parasites retirés (`$`) ; numéro coupé par un espace
recollé ; lignes `GST`, `Tel`, `Reg` ignorées ; O et Q lus à la place d'un zéro corrigés.

\* **Limite** :  Les erreurs restantes viennent surtout de l'OCR : caractère mal lu,
numéro masqué ou tronqué, numéro absent du texte lu.