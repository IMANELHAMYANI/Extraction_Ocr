import base64
import hashlib
import html
import json
import re
from difflib import SequenceMatcher

import cv2
import pandas as pd
import pytesseract
import streamlit as st

import extraction
from extraction import analyser, charger_pages, extraire_date, montants, norm, pretraiter

# clé : (libellé, icône, couleur d'encadrement RGB)
CHAMPS = {
    "societe": ("Société", "🏢", (37, 99, 235)),
    "adresse": ("Adresse", "📍", (8, 145, 178)),
    "date": ("Date", "📅", (217, 119, 6)),
    "total": ("Total", "💰", (22, 163, 74)),
    "numero_facture": ("Numéro de facture", "🧾", (147, 51, 234)),
}

st.set_page_config(page_title="ReçuScan", page_icon="🧾", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 4rem; max-width: 1250px;}
.bandeau {background: linear-gradient(120deg, #1e3a8a, #2563eb 60%, #0891b2);
          border-radius: 16px; padding: 26px 32px; margin-bottom: 18px;}
.bandeau h1 {color: #fff; font-size: 2rem; margin: 0; padding: 0;}
.bandeau p {color: #dbeafe; margin: 6px 0 0 0;}
.etape {border: 1px solid rgba(128,128,128,.3); border-radius: 14px; padding: 20px;
        text-align: center; min-height: 190px;}
.etape .icone {font-size: 2rem;}
.pastille {display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px;}
.legende {margin-right: 16px; font-size: .88rem; white-space: nowrap;}
[data-testid="stBaseButton-primary"] {background: #2563eb; border-color: #2563eb; color: #fff;}
[data-testid="stBaseButton-primary"]:hover {background: #1d4ed8; border-color: #1d4ed8; color: #fff;}
.barre {height: 8px; border-radius: 4px; background: rgba(128,128,128,.25); margin: 4px 0 12px 0;}
.barre div {height: 8px; border-radius: 4px; background: #2563eb;}
</style>
<div class="bandeau">
  <h1>🧾 ReçuScan</h1>
  <p>Déposez un reçu : la société, l'adresse, la date, le total et le numéro de facture sont extraits automatiquement.</p>
</div>
""", unsafe_allow_html=True)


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


def encadrer(pages, champs):
    """Dessine sur chaque page un cadre coloré autour des lignes des champs trouvés."""
    images = [cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in pages]
    restants = {c: v for c, v in champs.items() if v is not None}
    for image, page in zip(images, pages):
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
        echelle = image.shape[1] / gris.shape[1]
        epaisseur = max(2, image.shape[1] // 250)
        for cle in list(restants):
            indices = ligne_du_champ(cle, restants[cle], lignes)
            if indices:
                boites = [lignes[i][1] for i in indices]
                zone = (min(b[0] for b in boites), min(b[1] for b in boites),
                        max(b[2] for b in boites), max(b[3] for b in boites))
                x1, y1, x2, y2 = [int(v * echelle) for v in zone]
                cv2.rectangle(image, (x1 - 2 * epaisseur, y1 - 2 * epaisseur),
                              (x2 + 2 * epaisseur, y2 + 2 * epaisseur), CHAMPS[cle][2], epaisseur)
                del restants[cle]
    return images


@st.cache_data(show_spinner=False)
def traiter(contenu, nom):
    resultat = analyser(contenu, nom)
    texte = resultat.pop("texte")
    return resultat, texte


@st.cache_data(show_spinner=False)
def apercu(contenu, nom, champs, avec_cadres):
    pages = charger_pages(contenu, nom)
    if avec_cadres:
        images = encadrer(pages, champs)
    else:
        images = [cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in pages]
    # image réduite à 900 px de large : affichage plus léger
    return [cv2.resize(i, (900, i.shape[0] * 900 // i.shape[1]), interpolation=cv2.INTER_AREA)
            if i.shape[1] > 900 else i for i in images]


with st.sidebar:
    st.header("Comment ça marche")
    st.markdown("1. **Prétraitement** de l'image (PDF à 150 DPI)\n"
                "2. **Lecture** par Tesseract OCR\n"
                "3. **Extraction** : Regex pour la date et le numéro, "
                "classifieur Extra Trees pour la société, l'adresse et le total")
    st.header("Précision mesurée")
    st.caption("Sur 340 reçus de test (SROIE)")
    for nom_champ, score in [("Total", 76.8), ("Société", 71.8), ("Adresse", 68.5), ("Date", 70.2)]:
        st.markdown(f'{nom_champ} : <b>{str(score).replace(".", ",")} %</b>'
                    f'<div class="barre"><div style="width:{score}%"></div></div>',
                    unsafe_allow_html=True)
    st.caption("Vérifiez toujours les valeurs avant de les utiliser.")

fichier = st.file_uploader("Déposez un reçu (JPG, PNG ou PDF)", type=["jpg", "jpeg", "png", "pdf"])

if not fichier:
    for colonne, (icone, titre, detail) in zip(st.columns(3), [
            ("📤", "1. Déposez", "Une photo, un scan ou un PDF de votre reçu"),
            ("🔍", "2. Vérifiez", "Contrôlez les valeurs, et affichez les cadres si besoin"),
            ("💾", "3. Téléchargez", "Corrigez si besoin, puis exportez en CSV ou JSON")]):
        colonne.markdown(f'<div class="etape"><div class="icone">{icone}</div>'
                         f'<b>{titre}</b><br>{detail}</div>', unsafe_allow_html=True)
    st.stop()

contenu = fichier.getvalue()
try:
    with st.spinner("Lecture du document en cours..."):
        resultat, texte = traiter(contenu, fichier.name)
except Exception as erreur:
    st.error(f"Impossible de traiter ce fichier : {erreur}")
    st.stop()

empreinte = hashlib.md5(contenu).hexdigest()
gauche, droite = st.columns([1, 1], gap="large")

with gauche:
    st.subheader("Document")
    st.markdown("".join(
        f'<span class="legende"><span class="pastille" style="background:rgb{c}"></span>{html.escape(l)}</span>'
        for l, _, c in CHAMPS.values()), unsafe_allow_html=True)
    avec_cadres = st.toggle("Montrer où les champs ont été trouvés (un peu plus long)")
    with st.spinner("Préparation de l'aperçu..."):
        images = apercu(contenu, fichier.name, resultat, avec_cadres)
    with st.container(height=720, border=True):
        # balise HTML : l'image occupe toujours la largeur du cadre
        for image in images:
            jpg = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))[1]
            st.markdown(f'<img src="data:image/jpeg;base64,{base64.b64encode(jpg).decode()}" '
                        'style="width:100%">', unsafe_allow_html=True)

with droite:
    st.subheader("Informations extraites")
    nb = sum(v is not None for v in resultat.values())
    message = f"{nb} champ(s) trouvé(s) sur {len(CHAMPS)}"
    if nb == len(CHAMPS):
        st.success(message + ". Vérifiez les valeurs.", icon="✅")
    else:
        st.warning(message + ". Complétez les champs vides à la main.", icon="⚠️")

    corrige = {}
    for cle, (libelle, icone, _) in CHAMPS.items():
        valeur = resultat[cle]
        if cle == "total" and valeur is not None:
            valeur = f"{valeur:.2f}"
        aide = None
        if cle == "societe" and valeur in extraction.societes_connues:
            aide = "Nom reconnu parmi les sociétés connues"
        if cle == "adresse" and valeur in extraction.adresses_connues:
            aide = "Adresse reconnue parmi les adresses connues"
        with st.container(border=True):
            corrige[cle] = st.text_input(f"{icone} {libelle}", value=valeur or "",
                                         placeholder="Non trouvé : à saisir",
                                         key=f"{cle}_{empreinte}")
            if aide:
                st.caption("✔ " + aide)

    base = re.sub(r"\.\w+$", "", fichier.name)
    a, b = st.columns(2)
    a.download_button("⬇️ Télécharger en CSV",
                      pd.DataFrame([corrige]).to_csv(index=False).encode("utf-8-sig"),
                      file_name=f"{base}.csv", mime="text/csv",
                      type="primary", width="stretch")
    b.download_button("⬇️ Télécharger en JSON",
                      json.dumps(corrige, ensure_ascii=False, indent=2),
                      file_name=f"{base}.json", mime="application/json", width="stretch")
    with st.expander("Voir le texte lu par l'OCR"):
        st.code(texte, language=None)