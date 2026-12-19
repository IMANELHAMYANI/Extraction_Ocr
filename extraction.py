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
pytesseract.pytesseract.tesseract_cmd = os.environ.get(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
modele = joblib.load(DOSSIER / "modele_final.joblib")
societes_connues = json.loads((DOSSIER / "societes_connues.json").read_text(encoding="utf-8"))
adresses_connues = json.loads((DOSSIER / "adresses_connues.json").read_text(encoding="utf-8"))

# Réglages choisis par validation croisée sur le train (écrits par le notebook)
CONFIG = {"total": "ligne", "methode_adresse": "seuil", "seuil_adresse": 0.1}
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
ETIQ = r"(?:INVOICE|INV|DOCUMENT|DOC|BILL|RECEIPT|RCPT|CHK|CB|TRN)"
MARQ = r"(?:NUMBER|NO|N0|HO|#)?"
SEP = r"[ \t.:;#\-_|!]*"
VAL = r"((?=[A-Z0-9$/\-]*\d{3})[A-Z0-9][A-Z0-9$/\-]{2,}(?:[ \t]\d{3,}(?![\d/:]))?)"
NUMERO = rf"\b{ETIQ}[ \t.]*{MARQ}{SEP}{VAL}"
A_IGNORER = re.compile(r"GST|ROC|\bREG\b|\bTEL\b|\bFAX\b|CO\.? ?NO|\bID\b")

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


def extraire_date(texte):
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


def corriger_ocr(v):
    """Confusions O/Q lus à la place d'un zéro dans un numéro."""
    v = re.sub(r"(?<=\d)[OQ](?=\d)", "0", v)
    return re.sub(r"(?<=[A-Z])O(?=\d{3})", "0", v)


def extraire_numero(texte):
    lignes = texte.upper().splitlines()
    for l in lignes:
        if A_IGNORER.search(l):
            continue
        m = re.search(NUMERO, l)
        if m and sum(c.isdigit() for c in m.group(1)) >= 3:
            return corriger_ocr(re.sub(r"[ \t$]", "", m.group(1)).strip("-/"))
    # repli : "NO. : 142507" ou "No. : ABC-123456"
    for l in lignes:
        if A_IGNORER.search(l):
            continue
        m = re.search(r"\bNO\b[ \t.]*:[ \t]*([A-Z]{0,5}[-/]?\d{4,}[A-Z0-9/\-]*)", l)
        if m:
            return m.group(1)
    return None


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def societe_connue(lignes, seuil=0.7):
    """Société du train qui ressemble le plus à l'une des 8 premières lignes."""
    score, nom = max(((SequenceMatcher(None, norm(l), norm(s)).ratio(), s)
                      for l in lignes[:8] for s in societes_connues), default=(0, None))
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


def extraire_adresse(data):
    trouvee = trouver_adresse(list(data["ligne"]), list(data["p_address"]),
                              CONFIG["methode_adresse"], CONFIG["seuil_adresse"])
    return corriger_adresse(trouvee)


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


# ---------------------------------------------------------------- image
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
    resultat = {"societe": None, "adresse": None, "date": extraire_date(texte), "total": None,
                "numero_facture": extraire_numero(texte)}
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
    resultat["total"] = choisir_total(data, CONFIG["total"])
    return resultat


def analyser(contenu, nom):
    pages = charger_pages(contenu, nom)
    texte = "\n".join(pytesseract.image_to_string(pretraiter(p), lang="eng", config="--psm 6")
                      for p in pages)
    resultat = extraire_champs(texte)

    # seconde lecture, seulement si la date ou le numéro manque
    for psm in (6, 11):
        if resultat["date"] and resultat["numero_facture"]:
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
        resultat["numero_facture"] = resultat["numero_facture"] or extraire_numero(autre)

    return {**resultat, "texte": texte}