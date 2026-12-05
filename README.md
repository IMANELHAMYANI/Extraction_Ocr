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
## Résultats sur le jeu de test (337 reçus)

| Champ | Avant | Version finale |
|---|---|---|
| Total | 73,5 % | 77,4 % |
| Société | 54,2 % | 72,4 % |
| Date | 68,5 % | 70,8 % |

Version finale : Tesseract (`--psm 6`), classifieur Extra Trees et correction du nom
avec les sociétés connues (seuil 0,7).

Limites : la correction ne vaut que pour les sociétés vues à l'entraînement ;
les reçus tamponnés ou peu lisibles restent difficiles.
Le modèle n'est pas versionné : exécuter `modele_ml.ipynb` pour le générer.