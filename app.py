import json

import cv2
import streamlit as st

from extraction import analyser, charger_pages

st.set_page_config(page_title="Extraction OCR de reçus", layout="wide")
st.title("Extraction d'informations à partir de reçus")
st.caption("Tesseract OCR + Regex (date, numéro) + Extra Trees (société, total)")

fichier = st.file_uploader("Déposez un reçu (image ou PDF)", type=["jpg", "jpeg", "png", "pdf"])

if fichier:
    contenu = fichier.getvalue()
    try:
        pages = charger_pages(contenu, fichier.name)
        with st.spinner("Lecture du document..."):
            resultat = analyser(contenu, fichier.name)
    except Exception as erreur:
        st.error(f"Impossible de traiter ce fichier : {erreur}")
        st.stop()

    gauche, droite = st.columns(2)
    with gauche:
        for page in pages:
            st.image(cv2.cvtColor(page, cv2.COLOR_BGR2RGB))

    with droite:
        texte = resultat.pop("texte")
        total = resultat["total"]
        st.subheader("Champs extraits")
        st.metric("Société", resultat["societe"] or "Non trouvé")
        st.metric("Date", resultat["date"] or "Non trouvé")
        st.metric("Total", f"{total:.2f}" if total is not None else "Non trouvé")
        st.metric("Numéro de facture", resultat["numero_facture"] or "Non trouvé")
        st.download_button("Télécharger en JSON", json.dumps(resultat, ensure_ascii=False, indent=2),
                           file_name="resultat.json", mime="application/json")
        with st.expander("Texte brut OCR"):
            st.text(texte)