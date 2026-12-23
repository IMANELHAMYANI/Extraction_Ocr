import json
import os
import re
from datetime import date
from difflib import SequenceMatcher, get_close_matches
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import pytesseract

DOSSIER = Path(__file__).resolve().parent
# chemin de Tesseract : variable TESSERACT_CMD, sinon l'installation Windows habituelle,
# sinon la commande « tesseract » du système (Linux, déploiement)
_WINDOWS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = (os.environ.get("TESSERACT_CMD")
                                         or (_WINDOWS if Path(_WINDOWS).exists() else "tesseract"))
modele = joblib.load(DOSSIER / "modele_final.joblib")
societes_connues = json.loads((DOSSIER / "societes_connues.json").read_text(encoding="utf-8"))
adresses_connues = json.loads((DOSSIER / "adresses_connues.json").read_text(encoding="utf-8"))

# Réglages choisis par validation croisée sur le train (écrits par le notebook)
CONFIG = {"total": "ligne", "methode_adresse": "seuil", "seuil_adresse": 0.1, "seuil_connue": 0.8,
          "date": "premiere", "total_especes": "non", "entete_societe": False}
if (DOSSIER / "config_extraction.json").exists():
    CONFIG.update(json.loads((DOSSIER / "config_extraction.json").read_text(encoding="utf-8")))

MONTANT = r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)\s?[.,]\s?(\d{2})(?![\d%])"
MOIS = {m: i for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)}
M = "|".join(MOIS)
MOTIFS_DATE = [
    (r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)", "amj"),
    (r"(?<!\d)(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{4}|\d{2})(?!\d)", "jma"),
    (r"(?<!\d)(\d{1,2})[\s\-/]*(" + M + r")[A-Z]*[\s\-/,]*(\d{4}|\d{2})(?!\d)", "jma"),
]

# Mots-clés des nouvelles variables
MOTS_ADRESSE = (r"\b(?:JALAN|JLN|TAMAN|TMN|LOT|LORONG|LRG|PERSIARAN|BANDAR|BDR|SEKSYEN|SECTION|"
                r"KAWASAN|PERINDUSTRIAN|KAMPUNG|KG|BATU|FLOOR|FLR|LEVEL|BLOCK|BLK|PLAZA|MALL|"
                r"SELANGOR|KUALA|LUMPUR|JOHOR|BAHRU|PAHANG|PENANG|KELANTAN|SARAWAK|MALAYSIA|"
                r"DARUL|EHSAN|SHAH|ALAM|PETALING|PUCHONG|KLANG|CHERAS|KEPONG|SUBANG|SKUDAI|"
                r"MASAI|JAYA|UTAMA|KL|PJ)\b")
MOTS_SOCIETE = r"\bSDN\b|\bBHD\b|S/B|ENTERPRISE|TRADING|RESTAURANT|RESTORAN|HARDWARE|MART\b|STATIONERY"
MOTS_CONTACT = r"\bTEL\b|\bFAX\b|GST|\bROC\b|\bREG\b|@|WWW|\bH/?P\b"
MOTS_PAIEMENT = r"CASH|TENDER|PAID|VISA|MASTER|CARD|CREDIT|DEBIT"

NUM_ANCIEN = ["position", "part_chiffres", "longueur", "a_montant", "montant_max",
              "repetitions", "mot_total", "total_avant", "mot_paiement",
              "rang_montant", "mot_arrondi", "mot_final", "mot_exclu", "especes_moins_rendu",
              "voisin_total_-2", "voisin_total_-1", "voisin_total_1"]
NOUVELLES = ["rang_ligne", "code_postal", "mots_adresse", "mot_societe", "mot_contact",
             "part_virgules", "adresse_avant", "adresse_apres",
             "multiple_5_sen", "paiement_apres", "max_hors_paiement", "egal_paiement",
             "somme_coherente", "rang_depuis_fin"]
NUM_V3 = NUM_ANCIEN + NOUVELLES


def montants(ligne):
    return [float(e.replace(",", "") + "." + d) for e, d in re.findall(MONTANT, ligne)]


HEURE = re.compile(r"(?<!\d)\d{1,2}\s?:\s?\d{2}(?!\d)")


def extraire_date(texte, mode=None):
    """premiere : première date du texte ;
    heure : d'abord une date sur une ligne avec une heure, puis sur une ligne DATE."""
    mode = mode or CONFIG["date"]
    if mode == "heure":
        lignes = texte.splitlines()
        for garder in (lambda l: HEURE.search(l), lambda l: "DATE" in l.upper()):
            for l in lignes:
                if garder(l):
                    d = date_brute(l)
                    if d:
                        return d
    return date_brute(texte)


def date_brute(texte):
    t = texte.upper()
    for motif, ordre in MOTIFS_DATE:
        for g in re.findall(motif, t):
            a, m, j = g if ordre == "amj" else g[::-1]
            a = int(a) + (2000 if len(a) == 2 else 0)
            m = MOIS[m] if m in MOIS else int(m)
            try:
                if 2000 <= a <= 2030:
                    return date(a, m, int(j)).isoformat()
            except ValueError:
                pass
    return None


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def societe_connue(lignes, seuil=0.7, connues=None):
    """Société connue qui ressemble le plus à l'une des 8 premières lignes."""
    connues = societes_connues if connues is None else connues
    score, nom = max(((SequenceMatcher(None, norm(l), norm(s)).ratio(), s)
                      for l in lignes[:8] for s in connues), default=(0, None))
    return nom if score >= seuil else None


# ---------------------------------------------------------------- adresse
INDEX_ADRESSES = {norm(a): a for a in adresses_connues}


def bloc_adresse(lignes, p, seuil, debut=15, longueur=6):
    """Bloc de lignes consécutives (début dans les 15 premières lignes, 6 lignes au plus)
    qui maximise la somme de (probabilité adresse - seuil)."""
    meilleur, zone = 0.0, None
    for i in range(min(len(lignes), debut)):
        s = 0.0
        for j in range(i, min(i + longueur, len(lignes))):
            s += p[j] - seuil
            if s > meilleur:
                meilleur, zone = s, (i, j)
    return " ".join(lignes[zone[0]:zone[1] + 1]) if zone else None


def trouver_adresse(lignes, p, methode, seuil):
    """Adresse brute lue sur le reçu, avant correction."""
    if methode == "bloc":
        return bloc_adresse(lignes, p, seuil)
    return " ".join(l for l, q in zip(lignes, p) if q >= seuil) or None


def corriger_adresse(trouvee, index=None):
    """Remplace par l'adresse connue la plus proche (cutoff 0,7), sinon garde la lecture."""
    if not trouvee:
        return None
    index = INDEX_ADRESSES if index is None else index
    proche = get_close_matches(norm(trouvee), list(index), n=1, cutoff=0.7)
    return index[proche[0]] if proche else trouvee


def adresse_connue_dans_blocs(lignes, index=None, debut=12, longueur=5, plancher=0.6):
    """Compare chaque bloc de 1 à 5 lignes consécutives (début dans les 12 premières lignes)
    aux adresses connues. Renvoie (adresse connue la plus ressemblante, ressemblance)."""
    index = INDEX_ADRESSES if index is None else index
    cles = list(index)
    meilleur, choix = 0.0, None
    for i in range(min(len(lignes), debut)):
        for j in range(i, min(i + longueur, len(lignes))):
            bloc = norm(" ".join(lignes[i:j + 1]))
            if len(bloc) < 10:
                continue
            for c in get_close_matches(bloc, cles, n=1, cutoff=max(plancher, meilleur)):
                r = SequenceMatcher(None, bloc, c).ratio()
                if r > meilleur:
                    meilleur, choix = r, index[c]
    return choix, meilleur


def adresse_complete(lignes, p, methode, seuil, seuil_connue=0.8, index=None):
    """connue : adresse connue retrouvée dans un bloc si ressemblance >= seuil_connue,
    sinon méthode bloc ; bloc / seuil : lecture du modèle puis correction."""
    index = INDEX_ADRESSES if index is None else index
    if methode == "connue":
        choix, r = adresse_connue_dans_blocs(lignes, index)
        if choix is not None and r >= seuil_connue:
            return choix
        methode = "bloc"
    return corriger_adresse(trouver_adresse(lignes, p, methode, seuil), index)


def extraire_adresse(data):
    return adresse_complete(list(data["ligne"]), list(data["p_address"]), CONFIG["methode_adresse"],
                            CONFIG["seuil_adresse"], CONFIG["seuil_connue"])


# ---------------------------------------------------------------- total
def choisir_total(data, strategie):
    """ligne : montant de la ligne la plus probable ;
    somme : montant dont la somme des probabilités sur toutes ses lignes est la plus forte ;
    mixte : probabilité maximale + moitié des autres apparitions du montant."""
    c = data[data["a_montant"] == 1]
    if not len(c):
        return None
    if strategie == "ligne":
        return float(c.loc[c["p_total"].idxmax(), "montant"])
    groupes = c.groupby(c["montant"].round(2))["p_total"]
    scores = groupes.sum() if strategie == "somme" else groupes.max() + 0.5 * (groupes.sum() - groupes.max())
    return float(scores.idxmax())


def total_par_especes(data):
    """Espèces données moins monnaie rendue, si les deux sont lisibles."""
    U = data["ligne"]
    m = data["montant"].where(data["a_montant"] == 1)
    especes = m[U.str.contains(r"CASH|TENDER")].dropna()
    rendu = m[U.str.contains("CHANGE")].dropna()
    if len(especes) and len(rendu):
        v = round(especes.max() - rendu.iloc[-1], 2)
        if v > 0:
            return v
    return None


def total_final(data, strategie, especes="non"):
    """Total du modèle, éventuellement remplacé par espèces - rendu :
    toujours : dès qu'ils diffèrent ; absent : seulement si ce montant n'est lu nulle part
    (ligne du total mal lue) ; present : seulement s'il est lu ailleurs sur le reçu."""
    t = choisir_total(data, strategie)
    if especes == "non":
        return t
    v = total_par_especes(data)
    if v is None or (t is not None and abs(t - v) < 0.005):
        return t
    lu = bool(((data["montant"] - v).abs() < 0.005).any())
    if especes == "toujours" or (especes == "absent" and not lu) or (especes == "present" and lu):
        return v
    return t

# ---------------------------------------------------------------- image
def lire_entete(pages, part=0.3, largeur=2000):
    """Relit le haut de la première page (30 %), agrandi, pour retrouver le nom de la société."""
    gris = cv2.cvtColor(pages[0], cv2.COLOR_BGR2GRAY)
    haut = gris[:max(1, int(gris.shape[0] * part))]
    f = largeur / haut.shape[1]
    haut = cv2.resize(haut, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    return pytesseract.image_to_string(haut, lang="eng", config="--psm 6")


def pretraiter(img):
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    largeur = gris.shape[1]
    if largeur < 1000 or largeur > 2000:
        f = 1500 / largeur
        gris = cv2.resize(gris, None, fx=f, fy=f,
                          interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    return gris


def charger_pages(contenu, nom):
    if nom.lower().endswith(".pdf"):
        pdf = pdfium.PdfDocument(contenu)
        return [cv2.cvtColor(np.array(p.render(scale=150 / 72).to_pil().convert("RGB")),
                             cv2.COLOR_RGB2BGR) for p in pdf]
    img = cv2.imdecode(np.frombuffer(contenu, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Fichier image illisible")
    return [img]


# ---------------------------------------------------------------- variables
def variables(lignes):
    tous = [x for l in lignes for x in montants(l)]
    rows = []
    for i, l in enumerate(lignes):
        m = montants(l)
        U = l.upper()
        montant = m[-1] if m else 0.0
        rows.append({
            "ligne": U,
            "position": i / max(len(lignes) - 1, 1),
            "part_chiffres": sum(c.isdigit() for c in l) / len(l),
            "longueur": len(l),
            "a_montant": int(bool(m)),
            "montant_max": int(bool(m) and montant == max(tous)),
            "repetitions": tous.count(montant) if m else 0,
            "mot_total": int("TOTAL" in U),
            "total_avant": int(i > 0 and "TOTAL" in lignes[i - 1].upper()),
            "mot_paiement": int(bool(re.search(r"CASH|CHANGE|TENDER", U))),
            "montant": montant,
        })
    return pd.DataFrame(rows)


def ajouter_variables(g):
    g = g.copy()
    U = g["ligne"]
    m = g["montant"].where(g["a_montant"] == 1)
    g["rang_montant"] = m.rank(pct=True).fillna(0)
    g["mot_arrondi"] = U.str.contains("ROUND").astype(int)
    g["mot_final"] = U.str.contains(r"GRAND|PAYABLE|DUE|NETT|INCL|TOTAL\s*PAY").astype(int)
    g["mot_exclu"] = U.str.contains(r"SUB|QTY|ITEM|DISC|TAX|GST|EXCL|SUPPL").astype(int)
    especes = m[U.str.contains(r"CASH|TENDER")].dropna()
    rendu = m[U.str.contains("CHANGE")].dropna()
    g["especes_moins_rendu"] = 0
    if len(especes) and len(rendu):
        attendu = especes.max() - rendu.iloc[-1]
        g["especes_moins_rendu"] = ((m - attendu).abs() < 0.005).astype(int)
    for k in [-2, -1, 1]:
        g[f"voisin_total_{k}"] = U.shift(-k, fill_value="").str.contains("TOTAL").astype(int)
    return g


def ajouter_variables_v3(g):
    """Variables de ajouter_variables + variables pour l'adresse et le total (un reçu à la fois)."""
    g = ajouter_variables(g)
    U = g["ligne"]
    m = g["montant"].where(g["a_montant"] == 1)
    n = len(g)

    # adresse
    g["rang_ligne"] = np.minimum(np.arange(n), 30)
    g["code_postal"] = U.str.contains(r"(?<!\d)\d{5}(?!\d)").astype(int)
    g["mots_adresse"] = U.str.count(MOTS_ADRESSE).clip(upper=5)
    g["mot_societe"] = U.str.contains(MOTS_SOCIETE).astype(int)
    g["mot_contact"] = U.str.contains(MOTS_CONTACT).astype(int)
    g["part_virgules"] = U.str.count(",") / U.str.len().clip(lower=1)
    indice = ((g["code_postal"] + g["mots_adresse"]) > 0).astype(int)
    g["adresse_avant"] = indice.shift(1, fill_value=0).astype(int)
    g["adresse_apres"] = indice.shift(-1, fill_value=0).astype(int)

    # total
    cents = (m * 100).round()
    g["multiple_5_sen"] = (cents.notna() & (cents % 5 == 0)).astype(int)  # arrondi à 0,05 RM
    g["paiement_apres"] = U.shift(-1, fill_value="").str.contains(MOTS_PAIEMENT).astype(int)
    hors_paiement = m[~U.str.contains(MOTS_PAIEMENT + r"|CHANGE|BALANCE")].dropna()
    g["max_hors_paiement"] = (((m - hors_paiement.max()).abs() < 0.005).astype(int)
                              if len(hors_paiement) else 0)
    paye = m[U.str.contains(MOTS_PAIEMENT)].dropna().round(2)
    g["egal_paiement"] = m.round(2).isin(set(paye)).astype(int)
    sous_totaux = m[U.str.contains("SUB")].dropna().tolist()
    taxes = [0.0] + m[U.str.contains(r"GST|TAX|SST|SERVICE|SVC")].dropna().tolist()
    arrondis = m[U.str.contains("ROUND")].dropna().tolist()
    arrondis = [0.0] + arrondis + [-a for a in arrondis]
    sommes = {round(s + t + r, 2) for s in sous_totaux for t in taxes for r in arrondis}
    g["somme_coherente"] = m.round(2).isin(sommes).astype(int)
    a_montant = m.notna().to_numpy().astype(int)
    depuis_fin = a_montant[::-1].cumsum()[::-1]
    g["rang_depuis_fin"] = np.where(a_montant == 1, np.minimum(depuis_fin, 10), 0)
    return g


# ---------------------------------------------------------------- extraction
def extraire_champs(texte):
    resultat = {"societe": None, "adresse": None, "date": extraire_date(texte), "total": None}
    lignes = [l.strip() for l in texte.splitlines() if l.strip()]
    if not lignes:
        return resultat
    data = ajouter_variables_v3(variables(lignes))
    proba = modele.predict_proba(data)
    classes = list(modele.classes_)
    data["p_total"] = proba[:, classes.index("total")]
    data["p_company"] = proba[:, classes.index("company")]
    data["p_address"] = proba[:, classes.index("address")]
    resultat["adresse"] = extraire_adresse(data)
    # un titre comme CASH ou TAX INVOICE n'est pas un nom de société
    generique = r"^\W*(CASH( BILL| SALES?)?|(SIMPLIFIED )?TAX INVOICE|INVOICE|RECEIPT|THANK YOU)\W*$"
    noms = data[~data["ligne"].str.match(generique)]
    if len(noms):
        resultat["societe"] = lignes[noms["p_company"].idxmax()]
    # un nom connu et proche remplace la lecture OCR (seuil choisi sur le train)
    resultat["societe"] = societe_connue(lignes) or resultat["societe"]
    resultat["total"] = total_final(data, CONFIG["total"], CONFIG["total_especes"])
    return resultat


def analyser(contenu, nom):
    pages = charger_pages(contenu, nom)
    texte = "\n".join(pytesseract.image_to_string(pretraiter(p), lang="eng", config="--psm 6")
                      for p in pages)
    resultat = extraire_champs(texte)

    # seconde lecture, seulement si la date manque
    for psm in (6, 11):
        if resultat["date"]:
            break
        agrandies = []
        for p in pages:
            gris = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
            f = 2000 / gris.shape[1]
            agrandies.append(cv2.resize(gris, None, fx=f, fy=f,
                                        interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA))
        autre = "\n".join(pytesseract.image_to_string(g, lang="eng", config=f"--psm {psm}")
                          for g in agrandies)
        resultat["date"] = resultat["date"] or extraire_date(autre)

    # société : relecture de l'en-tête si aucun nom connu n'a été trouvé
    if CONFIG["entete_societe"] and resultat["societe"] not in societes_connues:
        entete = [l.strip() for l in lire_entete(pages).splitlines() if l.strip()]
        resultat["societe"] = societe_connue(entete) or resultat["societe"]

    return {**resultat, "texte": texte}
