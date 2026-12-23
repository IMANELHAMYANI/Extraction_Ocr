"""API REST de ReçuScan : extraction d'informations à partir de reçus.

Lancement :
    python -m uvicorn api:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
Les reçus validés sont enregistrés dans une base SQLite (recus.db).
"""
import json
import logging
import os
import secrets
import sqlite3
import time
from collections import defaultdict, deque
from contextlib import closing
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Optional

import pypdfium2 as pdfium
import pytesseract
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

import extraction
from extraction import analyser, charger_pages, extraire_date, montants, norm, pretraiter

# ----------------------------------------------------------------- réglages
# La clé se définit dans la variable d'environnement RECUSCAN_API_KEY.
# Sans elle, une clé de développement est utilisée (à ne jamais garder en production).
CLE_DEV = "dev-recuscan"
CLE_API = os.environ.get("RECUSCAN_API_KEY", CLE_DEV)
TAILLE_MAX = 10 * 1024 * 1024      # 10 Mo par fichier
PAGES_MAX = 5                      # pages lues au plus dans un PDF
REQUETES_PAR_MINUTE = 30           # lectures OCR par minute et par adresse IP
BASE = Path(os.environ.get("RECUSCAN_DB", Path(__file__).resolve().parent / "recus.db"))

# Premiers octets de chaque format accepté (« signature » du fichier)
SIGNATURES = {
    "pdf": [b"%PDF"],
    "png": [b"\x89PNG\r\n\x1a\n"],
    "jpg": [b"\xff\xd8\xff"],
}
EXTENSIONS = {".jpg": "jpg", ".jpeg": "jpg", ".png": "png", ".pdf": "pdf"}
CHAMPS = ["societe", "adresse", "date", "total"]

journal = logging.getLogger("recuscan")
if CLE_API == CLE_DEV:
    journal.warning("RECUSCAN_API_KEY n'est pas définie : clé de développement utilisée.")

app = FastAPI(
    title="ReçuScan — API d'extraction",
    description="Extrait la société, l'adresse, la date et le total d'un reçu "
                "(JPG, PNG ou PDF). Chaque requête doit envoyer la clé dans l'en-tête X-API-Key.",
    version="1.0",
)


# ----------------------------------------------------------------- modèles de réponse
class Resultat(BaseModel):
    societe: Optional[str]
    adresse: Optional[str]
    date: Optional[str]
    total: Optional[float]
    societe_connue: bool
    adresse_connue: bool
    texte: str


class Cadre(BaseModel):
    page: int
    champ: str
    x1: int
    y1: int
    x2: int
    y2: int


class Sante(BaseModel):
    statut: str


class RecuValide(BaseModel):
    """Reçu vérifié par l'utilisateur, à enregistrer dans l'historique."""
    empreinte: str = Field(pattern=r"^[0-9a-f]{64}$", description="SHA-256 du fichier du reçu")
    fichier: str = Field(max_length=255)
    societe: Optional[str] = Field(None, max_length=300)
    adresse: Optional[str] = Field(None, max_length=500)
    date: Optional[str] = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="AAAA-MM-JJ")
    total: Optional[float] = Field(None, ge=0, le=1_000_000)


class RecuEnregistre(RecuValide):
    id: int
    ajoute_le: str


class Identifiant(BaseModel):
    id: int


# ----------------------------------------------------------------- sécurité
schema_cle = APIKeyHeader(name="X-API-Key", auto_error=False)
historique = defaultdict(deque)   # adresse IP -> heures des dernières requêtes


def verifier_cle(cle: Optional[str] = Depends(schema_cle)):
    """Refuse la requête si la clé est absente ou fausse (comparaison à temps constant)."""
    if not cle or not secrets.compare_digest(cle, CLE_API):
        raise HTTPException(401, "Clé d'API absente ou invalide", headers={"WWW-Authenticate": "API-Key"})


def limiter_debit(requete: Request):
    """Au plus REQUETES_PAR_MINUTE lectures OCR par minute et par adresse IP."""
    ip = requete.client.host if requete.client else "inconnue"
    maintenant = time.monotonic()
    heures = historique[ip]
    while heures and maintenant - heures[0] > 60:
        heures.popleft()
    if len(heures) >= REQUETES_PAR_MINUTE:
        raise HTTPException(429, "Trop de requêtes : réessayez dans une minute")
    heures.append(maintenant)


def lire_fichier(fichier: UploadFile) -> bytes:
    """Contrôle l'extension, la taille, la signature et le nombre de pages du fichier."""
    nom = (fichier.filename or "").lower()
    extension = os.path.splitext(nom)[1]
    if extension not in EXTENSIONS:
        raise HTTPException(415, "Formats acceptés : jpg, png, pdf")
    contenu = fichier.file.read(TAILLE_MAX + 1)
    if len(contenu) > TAILLE_MAX:
        raise HTTPException(413, f"Fichier trop volumineux (maximum {TAILLE_MAX // (1024 * 1024)} Mo)")
    if not contenu:
        raise HTTPException(400, "Fichier vide")
    # le contenu doit correspondre à l'extension : un .exe renommé en .jpg est refusé
    if not any(contenu.startswith(s) for s in SIGNATURES[EXTENSIONS[extension]]):
        raise HTTPException(415, "Le contenu du fichier ne correspond pas à son extension")
    if extension == ".pdf":
        try:
            nb_pages = len(pdfium.PdfDocument(contenu))
        except Exception:
            raise HTTPException(400, "PDF illisible")
        if nb_pages > PAGES_MAX:
            raise HTTPException(413, f"PDF trop long (maximum {PAGES_MAX} pages)")
    return contenu


# ----------------------------------------------------------------- base de données
COLONNES = ["empreinte", "fichier", "societe", "adresse", "date", "total"]


def connexion():
    con = sqlite3.connect(BASE)
    con.row_factory = sqlite3.Row
    return con


def creer_base():
    with closing(connexion()) as con, con:
        con.execute("""CREATE TABLE IF NOT EXISTS recus (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            empreinte TEXT NOT NULL UNIQUE,
            fichier TEXT NOT NULL,
            societe TEXT, adresse TEXT, date TEXT, total REAL,
            ajoute_le TEXT NOT NULL DEFAULT (datetime('now', 'localtime')))""")


creer_base()


# ----------------------------------------------------------------- localisation des champs
def ligne_du_champ(cle, valeur, lignes):
    """Indices des lignes OCR qui contiennent la valeur extraite."""
    textes = [t for t, _ in lignes]
    if cle == "adresse":
        # l'adresse occupe plusieurs lignes : on garde celles dont l'essentiel s'y retrouve
        cible = norm(valeur)
        trouvees = []
        for i, t in enumerate(textes[:12]):
            court = norm(t)
            commun = SequenceMatcher(None, court, cible, autojunk=False).find_longest_match(
                0, len(court), 0, len(cible)).size
            if len(court) >= 6 and commun >= 0.7 * len(court):
                trouvees.append(i)
        return trouvees
    if cle == "societe":
        scores = [SequenceMatcher(None, norm(t), norm(valeur)).ratio() for t in textes[:10]]
        if scores and max(scores) >= 0.6:
            return [scores.index(max(scores))]
        return []
    if cle == "date":
        trouvees = [i for i, t in enumerate(textes) if extraire_date(t) == valeur]
    elif cle == "total":
        trouvees = [i for i, t in enumerate(textes)
                    if any(abs(m - valeur) < 0.005 for m in montants(t))]
        trouvees = [i for i in trouvees if "TOTAL" in textes[i].upper()] or trouvees
    else:
        trouvees = [i for i, t in enumerate(textes) if norm(valeur) in norm(t)]
    return trouvees[:1]


def localiser(pages, champs):
    """Cadre (en pixels de la page d'origine) de la ligne où chaque champ a été trouvé."""
    restants = {c: v for c, v in champs.items() if v is not None}
    cadres = []
    for numero, page in enumerate(pages):
        gris = pretraiter(page)
        d = pytesseract.image_to_data(gris, lang="eng", config="--psm 6",
                                      output_type=pytesseract.Output.DICT)
        groupes = {}
        for i, mot in enumerate(d["text"]):
            if mot.strip():
                cle_ligne = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
                x, y, l, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
                groupes.setdefault(cle_ligne, []).append((mot, (x, y, x + l, y + h)))
        lignes = [(" ".join(m for m, _ in g),
                   (min(b[0] for _, b in g), min(b[1] for _, b in g),
                    max(b[2] for _, b in g), max(b[3] for _, b in g)))
                  for g in groupes.values()]
        echelle = page.shape[1] / gris.shape[1]
        for cle in list(restants):
            indices = ligne_du_champ(cle, restants[cle], lignes)
            if indices:
                boites = [lignes[i][1] for i in indices]
                x1, y1, x2, y2 = (min(b[0] for b in boites), min(b[1] for b in boites),
                                  max(b[2] for b in boites), max(b[3] for b in boites))
                cadres.append(Cadre(page=numero, champ=cle, x1=int(x1 * echelle), y1=int(y1 * echelle),
                                    x2=int(x2 * echelle), y2=int(y2 * echelle)))
                del restants[cle]
    return cadres


# ----------------------------------------------------------------- points d'accès
@app.get("/sante", response_model=Sante, tags=["Supervision"])
def sante():
    """Vérifie que le serveur répond (sans clé)."""
    return {"statut": "ok"}


@app.post("/extraire", response_model=Resultat, tags=["Extraction"],
          dependencies=[Depends(verifier_cle), Depends(limiter_debit)])
def extraire(fichier: UploadFile = File(..., description="Reçu au format JPG, PNG ou PDF")):
    """Lit le reçu par OCR et renvoie les quatre champs extraits."""
    contenu = lire_fichier(fichier)
    try:
        resultat = analyser(contenu, fichier.filename)
    except ValueError as erreur:
        raise HTTPException(400, str(erreur))
    except Exception:
        # le détail reste dans le journal du serveur, jamais dans la réponse
        journal.exception("Erreur pendant l'extraction")
        raise HTTPException(500, "Erreur interne pendant l'extraction")
    resultat["societe_connue"] = resultat["societe"] in extraction.societes_connues
    resultat["adresse_connue"] = resultat["adresse"] in extraction.adresses_connues
    return resultat


@app.post("/localiser", response_model=List[Cadre], tags=["Extraction"],
          dependencies=[Depends(verifier_cle), Depends(limiter_debit)])
def localiser_champs(fichier: UploadFile = File(..., description="Le même reçu"),
                     champs: str = Form(..., description="Valeurs à situer, en JSON (réponse de /extraire)")):
    """Renvoie le cadre de la ligne où chaque champ apparaît sur le reçu."""
    contenu = lire_fichier(fichier)
    try:
        valeurs = json.loads(champs)
        valeurs = {c: valeurs.get(c) for c in CHAMPS}
        if valeurs["total"] is not None:
            valeurs["total"] = float(valeurs["total"])
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(400, "Le champ « champs » doit être un objet JSON valide")
    try:
        return localiser(charger_pages(contenu, fichier.filename), valeurs)
    except ValueError as erreur:
        raise HTTPException(400, str(erreur))
    except Exception:
        journal.exception("Erreur pendant la localisation")
        raise HTTPException(500, "Erreur interne pendant la localisation")


@app.get("/recus", response_model=List[RecuEnregistre], tags=["Historique"],
         dependencies=[Depends(verifier_cle)])
def lister_recus():
    """Tous les reçus enregistrés, du plus récent au plus ancien."""
    with closing(connexion()) as con:
        lignes = con.execute("SELECT * FROM recus ORDER BY id DESC").fetchall()
    return [dict(l) for l in lignes]


@app.post("/recus", response_model=Identifiant, status_code=201, tags=["Historique"],
          dependencies=[Depends(verifier_cle)])
def enregistrer_recu(recu: RecuValide):
    """Enregistre un reçu vérifié. Refusé (409) si ce fichier a déjà été enregistré."""
    valeurs = recu.model_dump()
    # requête paramétrée : les valeurs ne sont jamais collées dans le texte SQL (pas d'injection)
    try:
        with closing(connexion()) as con, con:
            curseur = con.execute(
                f"INSERT INTO recus ({', '.join(COLONNES)}) VALUES ({', '.join('?' * len(COLONNES))})",
                [valeurs[c] for c in COLONNES])
            return {"id": curseur.lastrowid}
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Ce reçu a déjà été enregistré")


@app.delete("/recus/{identifiant}", status_code=204, tags=["Historique"],
            dependencies=[Depends(verifier_cle)])
def supprimer_recu(identifiant: int):
    """Supprime un reçu de l'historique."""
    with closing(connexion()) as con, con:
        if con.execute("DELETE FROM recus WHERE id = ?", (identifiant,)).rowcount == 0:
            raise HTTPException(404, "Reçu introuvable")
    return Response(status_code=204)