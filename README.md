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