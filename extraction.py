import json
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

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
modele = joblib.load("modele_final.joblib")
societes_connues = json.loads(Path("societes_connues.json").read_text(encoding="utf-8"))
adresses_connues = json.loads(Path("adresses_connues.json").read_text(encoding="utf-8"))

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


def extraire_adresse(data, seuil=0.1):
    """Assemble les lignes classées adresse, puis corrige avec une adresse connue et proche."""
    trouvee = " ".join(data.loc[data["p_address"] >= seuil, "ligne"])
    if not trouvee:
        return None
    index = {norm(a): a for a in adresses_connues}
    proche = get_close_matches(norm(trouvee), list(index), n=1, cutoff=0.7)
    return index[proche[0]] if proche else trouvee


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


def extraire_champs(texte):
    resultat = {"societe": None, "adresse": None, "date": extraire_date(texte), "total": None,
                "numero_facture": extraire_numero(texte)}
    lignes = [l.strip() for l in texte.splitlines() if l.strip()]
    if not lignes:
        return resultat
    data = ajouter_variables(variables(lignes))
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
    candidats = data[data["a_montant"] == 1]
    if len(candidats):
        resultat["total"] = float(candidats.loc[candidats["p_total"].idxmax(), "montant"])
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