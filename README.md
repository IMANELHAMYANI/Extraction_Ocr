# ReçuScan — Extraction d'informations à partir de reçus par OCR

*OCR-Based Information Extraction from Images and PDFs*

Projet réalisé par **Imane Lhamyani** et **Aya Lhamyani** (EMSI Rabat, 5IASDRG-3, 2026–2027),
encadré par **Pr. Houda Orchi** et **Pr. Mounia Aarich**.

ReçuScan lit un reçu (image ou PDF) avec Tesseract OCR sur CPU, puis en extrait quatre champs :
la **société**, l'**adresse**, la **date** et le **total**.

## Résultats (jeu de test SROIE, 340 reçus)

| Champ | Méthode | Exactitude |
|---|---|---|
| Adresse | Classifieur Extra Trees + adresses connues | **79,7 %** (271 / 340) |
| Total | Classifieur Extra Trees + vote par montant | **77,4 %** (263 / 340) |
| Société | Classifieur Extra Trees + noms connus + relecture de l'en-tête | **74,7 %** (254 / 340) |
| Date | Expression régulière | **70,5 %** (239 / 339) |

Tous les réglages ont été choisis par validation croisée sur l'entraînement (GroupKFold, 5 plis
groupés par reçu) ; le test n'a servi qu'à l'évaluation finale. Les 3 reçus dont l'OCR ne lit aucun
texte sont comptés comme des échecs.

## Méthode

```
Reçu (image / PDF) → prétraitement → Tesseract OCR → Regex (date)
                                                   → Extra Trees (société, adresse, total) → correction par valeurs connues
```

- **Prétraitement** : PDF converti à 150 DPI, niveaux de gris, largeur ramenée à 1 500 px si besoin.
- **OCR** : Tesseract 5, mode `psm 6` ; seconde lecture d'une image agrandie si la date manque.
- **Date** : 3 formats reconnus, priorité à la date écrite à côté d'une heure, résultat au format AAAA-MM-JJ.
- **Classifieur de lignes** : chaque ligne est classée en *total*, *société*, *adresse* ou *autre* par un
  Extra Trees de 300 arbres (TF-IDF de groupes de 2 à 4 caractères + variables construites).
- **Correction** : un nom ou une adresse mal lus sont remplacés par la valeur connue la plus proche.

## Données

Jeu de données **SROIE 2019** : [SROIE v2 (Kaggle)](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2),
à placer dans le dossier `archive (3)/`. 626 reçus d'entraînement, 340 reçus de test (7 images
communes aux deux parties ont été retirées du test).

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `explorationDataset.ipynb` | Exploration des données |
| `ocr_tesseract.ipynb` | Prétraitement et lecture OCR |
| `extraction_regex.ipynb` | Extraction par expressions régulières |
| `modele_ml.ipynb` | Classifieur Extra Trees, validation croisée, évaluation finale ; crée `modele_final.joblib` |
| `extraction.py` | Chaîne d'extraction utilisée par l'API |
| `config_extraction.json` | Réglages retenus par validation croisée (écrits par le notebook) |
| `societes_connues.json`, `adresses_connues.json` | Valeurs connues, tirées de l'entraînement |
| `api.py` | API REST FastAPI (extraction, sécurité, historique) |
| `app.py` | Interface web Streamlit |
| `.streamlit/config.toml` | Thème de l'interface et taille maximale des fichiers |
| `requirements.txt`, `packages.txt` | Bibliothèques Python et paquets système (Tesseract) pour le déploiement |

Le modèle `modele_final.joblib` (environ 90 Mo, scikit-learn 1.8.0) est produit par `modele_ml.ipynb`.

## Architecture

```
Navigateur ──► Interface Streamlit (app.py) ──HTTP + X-API-Key──► API FastAPI (api.py) ──► extraction.py
Autre logiciel ─────────────────────────────HTTP + X-API-Key──┘                      └──► recus.db (SQLite)
```

L'interface est un **client** de l'API : toute l'extraction se fait côté serveur. Les reçus validés
par l'utilisateur sont enregistrés dans une base SQLite (`recus.db`, créée automatiquement).

### Routes de l'API

| Route | Méthode | Clé | Rôle |
|---|---|---|---|
| `/sante` | GET | non | Vérifie que le serveur répond |
| `/extraire` | POST | oui | Reçu (JPG, PNG, PDF) → 4 champs + texte OCR |
| `/localiser` | POST | oui | Reçu + champs → cadre de chaque champ sur l'image |
| `/recus` | GET | oui | Liste des reçus enregistrés |
| `/recus` | POST | oui | Enregistre un reçu vérifié (409 si déjà enregistré) |
| `/recus/{id}` | DELETE | oui | Supprime un reçu de l'historique |

### Sécurité

- **Clé d'API** dans l'en-tête `X-API-Key`, comparée à temps constant → sinon **401**
- **Limite de débit** : 30 lectures OCR par minute et par adresse IP → **429**
- **Format** JPG, PNG ou PDF, et **signature** du fichier vérifiée (premiers octets) → **415**
- **Taille** : 10 Mo et 5 pages au plus → **413**
- **Données validées** avant l'enregistrement (date, total, longueurs) → **422**
- **Requêtes SQL paramétrées** (pas d'injection SQL)
- **Erreurs internes masquées** : le détail reste dans le journal du serveur → **500**

## Interface

| Page | Rôle |
|---|---|
| Accueil | Présentation, fonctionnement, précision mesurée |
| Analyser un reçu | Champs extraits, cadres sur l'image, correction, enregistrement, export CSV / JSON |
| Traitement par lot | Jusqu'à 20 reçus, tableau récapitulatif (champs à vérifier en orange), export et enregistrement |
| Historique | Reçus enregistrés, suppression, export CSV |

**Doublons** : un fichier déjà enregistré (même empreinte SHA-256) est refusé ; un reçu de la même
société, à la même date et du même montant est signalé comme « doublon probable ».

## Installation et lancement

1. Installer [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) (sous Windows, dans
   `C:\Program Files\Tesseract-OCR\`, ou indiquer son chemin dans la variable `TESSERACT_CMD`).
2. Installer les bibliothèques : `pip install -r requirements.txt`
3. (Optionnel) Réexécuter `modele_ml.ipynb` pour recréer `modele_final.joblib`.
4. (Optionnel) Choisir une clé d'API, la même dans les deux terminaux. Sans clé, la clé de
   développement `dev-recuscan` est utilisée.
   - PowerShell : `$env:RECUSCAN_API_KEY="ma-cle-secrete"`
   - Linux / macOS : `export RECUSCAN_API_KEY="ma-cle-secrete"`
5. Terminal 1 : `python -m uvicorn api:app` — documentation interactive sur http://127.0.0.1:8000/docs
6. Terminal 2 : `python -m streamlit run app.py`

Pour repartir d'un historique vide, arrêter l'API et supprimer `recus.db`.

## Déploiement (Streamlit Community Cloud)

L'application est déployée sur Streamlit Community Cloud à partir de ce dépôt (fichier principal :
`app.py`). Une seule commande y est lancée : l'interface démarre donc l'API dans un processus séparé,
sur la même machine, quand la variable `RECUSCAN_LANCER_API` vaut `1`. Tesseract est installé grâce à
`packages.txt`. Secrets à définir dans les réglages de l'application :

```toml
RECUSCAN_API_KEY = "une-cle-secrete"
RECUSCAN_LANCER_API = "1"
```

Sur cette plateforme, l'historique (`recus.db`) repart de zéro à chaque redémarrage de l'application.

