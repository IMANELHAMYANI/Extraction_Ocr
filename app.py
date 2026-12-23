"""Interface ReçuScan (Streamlit) : client de l'API d'extraction.

Toute l'extraction et l'historique sont gérés par l'API (api.py). L'interface envoie les reçus,
reçoit le JSON et l'affiche. L'API doit être lancée avant l'interface :
    python -m uvicorn api:app
    python -m streamlit run app.py
"""
import base64
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import requests
import streamlit as st

# en déploiement (Streamlit Community Cloud), les réglages viennent des « secrets »
try:
    for _cle in ("RECUSCAN_API_KEY", "RECUSCAN_API_URL", "RECUSCAN_LANCER_API"):
        if _cle in st.secrets:
            os.environ.setdefault(_cle, str(st.secrets[_cle]))
except Exception:  # pas de fichier de secrets en local
    pass

# adresse de l'API et clé (mêmes variables d'environnement que l'API)
API_URL = os.environ.get("RECUSCAN_API_URL", "http://127.0.0.1:8000")
CLE_API = os.environ.get("RECUSCAN_API_KEY", "dev-recuscan")
DELAI = 120        # secondes : l'OCR d'un PDF de plusieurs pages peut être long
LOT_MAX = 20       # reçus par lot (l'API accepte 30 lectures par minute)

# clé : (libellé, icône, couleur d'encadrement RGB)
CHAMPS = {
    "societe": ("Société", "🏢", (37, 99, 235)),
    "adresse": ("Adresse", "📍", (8, 145, 178)),
    "date": ("Date", "📅", (217, 119, 6)),
    "total": ("Total", "💰", (22, 163, 74)),
}
LIBELLES = {c: v[0] for c, v in CHAMPS.items()}

st.set_page_config(page_title="ReçuScan", page_icon="🧾", layout="wide")

LOGO = """<svg xmlns="http://www.w3.org/2000/svg" width="170" height="40" viewBox="0 0 170 40">
<rect x="2" y="2" width="36" height="36" rx="10" fill="#2563eb"/>
<path d="M12 10h16v20l-2.7-1.6-2.6 1.6-2.7-1.6-2.7 1.6-2.6-1.6L12 30z" fill="#fff"/>
<rect x="15" y="14" width="10" height="2" rx="1" fill="#2563eb"/><rect x="15" y="18" width="10" height="2" rx="1" fill="#2563eb"/>
<rect x="15" y="22" width="6" height="2" rx="1" fill="#2563eb"/>
<text x="48" y="27" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="700" fill="#0f172a">Reçu<tspan fill="#2563eb">Scan</tspan></text>
</svg>"""
st.logo(LOGO, size="large")

st.markdown("""
<style>
.block-container {padding-top: 5.2rem; padding-bottom: 3rem; max-width: 1240px;}
header[data-testid="stHeader"] {background: rgba(255,255,255,.88); backdrop-filter: blur(8px);
    border-bottom: 1px solid #e5e9f2;}
h1, h2, h3 {letter-spacing: -.01em;}
/* bannière d'accueil */
.hero {position: relative; overflow: hidden; border-radius: 22px; padding: 46px 48px; color: #fff;
       background: linear-gradient(125deg, #1e3a8a 0%, #2563eb 55%, #0891b2 100%); margin-bottom: 8px;}
.hero::before, .hero::after {content: ""; position: absolute; border-radius: 50%; background: rgba(255,255,255,.08);}
.hero::before {width: 360px; height: 360px; right: -90px; top: -150px;}
.hero::after {width: 220px; height: 220px; right: 140px; bottom: -130px;}
.hero .surtitre {display: inline-block; background: rgba(255,255,255,.16); border-radius: 999px;
       padding: 5px 14px; font-size: .85rem; font-weight: 600; margin-bottom: 14px;}
.hero h1 {color: #fff; font-size: 2.5rem; line-height: 1.15; margin: 0 0 12px 0; padding: 0; max-width: 720px;}
.hero p {color: #dbeafe; font-size: 1.08rem; max-width: 640px; margin: 0;}
/* en-tête des pages */
.entete {display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; margin: 4px 0 18px 0;}
.entete h2 {margin: 0; padding: 0; font-size: 1.85rem; color: #0f172a;}
.entete p {margin: 4px 0 0 0; color: #64748b;}
/* cartes */
.carte {background: #fff; border: 1px solid #e5e9f2; border-radius: 16px; padding: 20px 22px;
        box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.04); height: 100%;}
.kpi {display: flex; gap: 14px; align-items: center;}
.kpi .icone {width: 46px; height: 46px; border-radius: 12px; display: flex; align-items: center;
             justify-content: center; font-size: 1.35rem; flex-shrink: 0;}
.kpi .valeur {font-size: 1.55rem; font-weight: 700; color: #0f172a; line-height: 1.15;}
.kpi .libelle {font-size: .86rem; color: #64748b;}
.etape {text-align: left; min-height: 196px;}
.etape .num {width: 34px; height: 34px; border-radius: 10px; background: #eff6ff; color: #2563eb;
             font-weight: 700; display: flex; align-items: center; justify-content: center; margin-bottom: 12px;}
.etape b {color: #0f172a; font-size: 1.02rem;} .etape span {color: #64748b; font-size: .92rem;}
.titre-section {font-size: 1.2rem; font-weight: 700; color: #0f172a; margin: 26px 0 12px 0;}
.pastille {display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px;}
.legende {margin-right: 16px; font-size: .88rem; white-space: nowrap;}
.barre {height: 8px; border-radius: 4px; background: #e8edf5; margin: 6px 0 14px 0;}
.barre div {height: 8px; border-radius: 4px; background: linear-gradient(90deg, #2563eb, #0891b2);}
.ligne-score {display: flex; justify-content: space-between; font-size: .95rem; color: #334155;}
/* conteneurs Streamlit marqués « carte » */
[class*="st-key-carte"] {background: #fff; border: 1px solid #e5e9f2; border-radius: 16px; padding: 18px 20px;
        box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.04);}
[data-testid="stFileUploaderDropzone"] {background: #fff; border: 2px dashed #bfd0f5; border-radius: 16px;
        padding: 26px 22px;}
[data-testid="stFileUploaderDropzone"]:hover {border-color: #2563eb; background: #f8faff;}
[data-testid="stBaseButton-primary"] {background: #2563eb; border-color: #2563eb; color: #fff; font-weight: 600;}
[data-testid="stBaseButton-primary"]:hover {background: #1d4ed8; border-color: #1d4ed8; color: #fff;}
[data-testid="stExpander"] details {background: #fff; border-radius: 14px;}
</style>
""", unsafe_allow_html=True)


def entete(titre, sous_titre):
    """Titre et sous-titre de la page."""
    st.markdown(f'<div class="entete"><div><h2>{titre}</h2><p>{sous_titre}</p></div></div>',
                unsafe_allow_html=True)


def kpi(colonne, icone, valeur, libelle, couleur="#2563eb"):
    colonne.markdown(
        f'<div class="carte kpi"><div class="icone" style="background:{couleur}1a;color:{couleur}">{icone}</div>'
        f'<div><div class="valeur">{html.escape(str(valeur))}</div>'
        f'<div class="libelle">{html.escape(libelle)}</div></div></div>', unsafe_allow_html=True)


def titre_section(texte):
    st.markdown(f'<div class="titre-section">{texte}</div>', unsafe_allow_html=True)


# ================================================================= appels à l'API
class ErreurAPI(Exception):
    pass


MESSAGES = {
    401: "Accès refusé par l'API : la clé d'API est absente ou invalide.",
    429: "Trop de lectures envoyées à l'API : réessayez dans une minute.",
    500: "L'API a rencontré une erreur pendant le traitement.",
}


def requete(methode, chemin, **options):
    """Envoie une requête à l'API et renvoie la réponse, ou lève ErreurAPI."""
    try:
        reponse = requests.request(methode, f"{API_URL}{chemin}", headers={"X-API-Key": CLE_API},
                                   timeout=DELAI, **options)
    except requests.ConnectionError:
        raise ErreurAPI(f"L'API est injoignable à l'adresse {API_URL}. Lancez-la avec : "
                        "python -m uvicorn api:app")
    except requests.Timeout:
        raise ErreurAPI("L'API n'a pas répondu à temps.")
    if reponse.status_code >= 400:
        try:
            detail = reponse.json().get("detail", "")
        except ValueError:
            detail = ""
        if not isinstance(detail, str):   # erreur de validation : liste des champs refusés
            detail = "Données refusées par l'API : " + ", ".join(
                str(e.get("loc", ["?"])[-1]) for e in detail)
        raise ErreurAPI(MESSAGES.get(reponse.status_code) or detail
                        or f"Erreur de l'API (code {reponse.status_code}).")
    return reponse


@st.cache_data(show_spinner=False)
def traiter(contenu, nom):
    resultat = requete("POST", "/extraire", files={"fichier": (nom, contenu)}).json()
    texte = resultat.pop("texte")
    return resultat, texte


@st.cache_data(show_spinner=False)
def cadres(contenu, nom, champs_json):
    return requete("POST", "/localiser", files={"fichier": (nom, contenu)},
                   data={"champs": champs_json}).json()


@st.cache_data(ttl=60, show_spinner=False)
def historique():
    return requete("GET", "/recus").json()


def enregistrer(recu):
    """Enregistre un reçu vérifié. Renvoie True, ou False s'il était déjà enregistré."""
    try:
        requete("POST", "/recus", json=recu)
        return True
    except ErreurAPI as erreur:
        if "déjà été enregistré" in str(erreur):
            return False
        raise


def empreinte_de(contenu):
    return hashlib.sha256(contenu).hexdigest()


@st.cache_resource(show_spinner="Démarrage de l'API...")
def demarrer_api():
    """Déploiement : une seule commande est lancée (Streamlit), donc l'interface démarre
    l'API dans un processus séparé, sur la même machine. En local, l'API se lance à part."""
    try:
        if requests.get(f"{API_URL}/sante", timeout=2).ok:
            return None
    except requests.RequestException:
        pass
    port = urlparse(API_URL).port or 8000
    processus = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=Path(__file__).resolve().parent, env=os.environ.copy())
    for _ in range(120):  # le chargement du modèle prend quelques secondes
        try:
            if requests.get(f"{API_URL}/sante", timeout=2).ok:
                break
        except requests.RequestException:
            time.sleep(1)
    return processus


if os.environ.get("RECUSCAN_LANCER_API") == "1":
    demarrer_api()


# ================================================================= règles communes
def preparer(valeurs, empreinte, fichier):
    """Vérifie et convertit les valeurs saisies avant l'enregistrement (lève ValueError)."""
    recu = {"empreinte": empreinte, "fichier": fichier}
    for cle in CHAMPS:
        v = valeurs.get(cle)
        v = None if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "" else v
        recu[cle] = v if v is None else str(v).strip()
    if recu["date"] and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", recu["date"]):
        raise ValueError("la date doit être au format AAAA-MM-JJ")
    if recu["total"] is not None:
        try:
            recu["total"] = round(float(recu["total"].replace(",", ".").replace("RM", "").strip()), 2)
        except ValueError:
            raise ValueError("le total doit être un nombre")
    return recu


def meme_total(a, b):
    try:
        return abs(float(a) - float(b)) < 0.005
    except (TypeError, ValueError):
        return False


def doublon(empreinte, valeurs, deja):
    """« exact » si le fichier est déjà enregistré, « probable » si un reçu enregistré a la même
    société, la même date et le même total, sinon None."""
    if any(r["empreinte"] == empreinte for r in deja):
        return "exact"
    if valeurs.get("societe") and valeurs.get("date"):
        for r in deja:
            if (r["societe"] == valeurs["societe"] and r["date"] == valeurs["date"]
                    and meme_total(r["total"], valeurs.get("total"))):
                return "probable"
    return None


def historique_ou_vide():
    try:
        return historique()
    except ErreurAPI:
        return []


# ================================================================= aperçu du document
def pages_du_document(contenu, nom):
    """Pages du document en RGB, pour l'affichage uniquement."""
    if nom.lower().endswith(".pdf"):
        pdf = pdfium.PdfDocument(contenu)
        return [np.array(p.render(scale=150 / 72).to_pil().convert("RGB")) for p in pdf]
    img = cv2.imdecode(np.frombuffer(contenu, np.uint8), cv2.IMREAD_COLOR)
    return [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)]


@st.cache_data(show_spinner=False)
def apercu(contenu, nom, champs_json, avec_cadres):
    images = pages_du_document(contenu, nom)
    if avec_cadres:
        for c in cadres(contenu, nom, champs_json):
            image = images[c["page"]]
            e = max(2, image.shape[1] // 250)
            cv2.rectangle(image, (c["x1"] - 2 * e, c["y1"] - 2 * e), (c["x2"] + 2 * e, c["y2"] + 2 * e),
                          CHAMPS[c["champ"]][2], e)
    # image réduite à 900 px de large : affichage plus léger
    return [cv2.resize(i, (900, i.shape[0] * 900 // i.shape[1]), interpolation=cv2.INTER_AREA)
            if i.shape[1] > 900 else i for i in images]


# ================================================================= onglet 1 : un reçu
def onglet_recu():
    entete("Analyser un reçu", "Déposez une photo, un scan ou un PDF : les champs sont extraits en quelques secondes.")
    fichier = st.file_uploader("Déposez un reçu (JPG, PNG ou PDF)", type=["jpg", "jpeg", "png", "pdf"],
                               key="un_recu")
    if not fichier:
        for colonne, (num, titre, detail) in zip(st.columns(3), [
                ("1", "Déposez", "Une photo, un scan ou un PDF de votre reçu, jusqu'à 10 Mo."),
                ("2", "Vérifiez", "Contrôlez les valeurs et affichez où chaque champ a été trouvé."),
                ("3", "Enregistrez", "Corrigez si besoin, puis enregistrez dans l'historique ou exportez.")]):
            colonne.markdown(f'<div class="carte etape"><div class="num">{num}</div>'
                             f'<b>{titre}</b><br><span>{detail}</span></div>', unsafe_allow_html=True)
        return

    contenu = fichier.getvalue()
    try:
        with st.spinner("Lecture du document par l'API..."):
            resultat, texte = traiter(contenu, fichier.name)
    except ErreurAPI as erreur:
        st.error(str(erreur))
        return

    champs = {c: resultat[c] for c in CHAMPS}
    champs_json = json.dumps(champs)
    empreinte = empreinte_de(contenu)
    gauche, droite = st.columns([1, 1], gap="large")

    with gauche.container(key="carte_document"):
        st.markdown("#### Document")
        st.markdown("".join(
            f'<span class="legende"><span class="pastille" style="background:rgb{c}"></span>{html.escape(l)}</span>'
            for l, _, c in CHAMPS.values()), unsafe_allow_html=True)
        avec_cadres = st.toggle("Montrer où les champs ont été trouvés (un peu plus long)")
        try:
            with st.spinner("Préparation de l'aperçu..."):
                images = apercu(contenu, fichier.name, champs_json, avec_cadres)
        except ErreurAPI as erreur:
            st.warning(f"Cadres indisponibles : {erreur}")
            images = apercu(contenu, fichier.name, champs_json, False)
        with st.container(height=680, border=False):
            # balise HTML : l'image occupe toujours la largeur du cadre
            for image in images:
                jpg = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))[1]
                st.markdown(f'<img src="data:image/jpeg;base64,{base64.b64encode(jpg).decode()}" '
                            'style="width:100%">', unsafe_allow_html=True)

    with droite.container(key="carte_champs"):
        st.markdown("#### Informations extraites")
        nb = sum(v is not None for v in champs.values())
        message = f"{nb} champ(s) trouvé(s) sur {len(CHAMPS)}"
        if nb == len(CHAMPS):
            st.success(message + ". Vérifiez les valeurs.", icon="✅")
        else:
            st.warning(message + ". Complétez les champs vides à la main.", icon="⚠️")

        corrige = {}
        for cle, (libelle, icone, _) in CHAMPS.items():
            valeur = champs[cle]
            if cle == "total" and valeur is not None:
                valeur = f"{valeur:.2f}"
            aide = None
            if cle == "societe" and resultat["societe_connue"]:
                aide = "Nom reconnu parmi les sociétés connues"
            if cle == "adresse" and resultat["adresse_connue"]:
                aide = "Adresse reconnue parmi les adresses connues"
            with st.container(border=True):
                corrige[cle] = st.text_input(f"{icone} {libelle}", value=valeur or "",
                                             placeholder="Non trouvé : à saisir",
                                             key=f"{cle}_{empreinte}")
                if aide:
                    st.caption("✔ " + aide)

        # enregistrement dans l'historique, avec détection des doublons
        deja = historique_ou_vide()
        etat = doublon(empreinte, {**corrige, "total": corrige["total"].replace(",", ".")}, deja)
        if etat == "exact":
            st.info("Ce reçu est déjà enregistré dans l'historique.", icon="🔁")
        elif etat == "probable":
            st.warning("Un reçu de la même société, à la même date et du même montant est déjà "
                       "enregistré : il s'agit peut-être d'un doublon.", icon="🔁")
        if st.button("💾 Enregistrer dans l'historique", type="primary", width="stretch",
                     disabled=etat == "exact", key=f"enr_{empreinte}"):
            try:
                if enregistrer(preparer(corrige, empreinte, fichier.name)):
                    historique.clear()
                    st.toast("Reçu enregistré dans l'historique", icon="✅")
                    st.rerun()
                else:
                    st.info("Ce reçu était déjà enregistré.", icon="🔁")
            except ValueError as erreur:
                st.error(f"Impossible d'enregistrer : {erreur}.")
            except ErreurAPI as erreur:
                st.error(str(erreur))

        base = re.sub(r"\.\w+$", "", fichier.name)
        a, b = st.columns(2)
        a.download_button("⬇️ Télécharger en CSV",
                          pd.DataFrame([corrige]).to_csv(index=False).encode("utf-8-sig"),
                          file_name=f"{base}.csv", mime="text/csv", width="stretch")
        b.download_button("⬇️ Télécharger en JSON",
                          json.dumps(corrige, ensure_ascii=False, indent=2),
                          file_name=f"{base}.json", mime="application/json", width="stretch")
        with st.expander("Voir le texte lu par l'OCR"):
            st.code(texte, language=None)


# ================================================================= onglet 2 : lot de reçus
ORANGE, ORANGE_CLAIR, ROUGE = "#fdba74", "#fde7cf", "#fecaca"
STATUTS = {"ok": "✅ Complet", "verifier": "⚠️ À vérifier", "exact": "🔁 Déjà enregistré",
           "probable": "🔁 Doublon probable", "erreur": "⛔ Erreur"}


def statut_ligne(ligne, deja, vus):
    if ligne["erreur"]:
        return "erreur"
    etat = doublon(ligne["empreinte"], ligne, deja)
    if etat:
        return etat
    cle = (ligne["societe"], ligne["date"], ligne["total"])
    if ligne["societe"] and ligne["date"] and cle in vus:      # doublon à l'intérieur du lot
        return "probable"
    vus.add(cle)
    manque = any(ligne[c] in (None, "") or (isinstance(ligne[c], float) and np.isnan(ligne[c]))
                 for c in CHAMPS)
    douteux = not ligne["societe_connue"] or not ligne["adresse_connue"]
    return "verifier" if manque or douteux else "ok"


def couleurs(tableau, lignes):
    """Orange : champ manquant ; orange clair : société ou adresse non reconnue ; rouge : erreur."""
    styles = pd.DataFrame("", index=tableau.index, columns=tableau.columns)
    for i, ligne in enumerate(lignes):
        if ligne["erreur"]:
            styles.iloc[i, :] = f"background-color: {ROUGE}"
            continue
        for cle, libelle in LIBELLES.items():
            v = ligne[cle]
            if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
                styles.loc[tableau.index[i], libelle] = f"background-color: {ORANGE}"
        if not ligne["societe_connue"] and ligne["societe"]:
            styles.loc[tableau.index[i], "Société"] = f"background-color: {ORANGE_CLAIR}"
        if not ligne["adresse_connue"] and ligne["adresse"]:
            styles.loc[tableau.index[i], "Adresse"] = f"background-color: {ORANGE_CLAIR}"
    return styles


def onglet_lot():
    entete("Traitement par lot", f"Traitez jusqu'à {LOT_MAX} reçus d'un coup, vérifiez-les dans un tableau, puis enregistrez-les.")
    fichiers = st.file_uploader(f"Déposez jusqu'à {LOT_MAX} reçus (JPG, PNG ou PDF)",
                                type=["jpg", "jpeg", "png", "pdf"], accept_multiple_files=True,
                                key="lot_fichiers")
    if not fichiers:
        st.info("Sélectionnez plusieurs reçus à la fois : ils sont lus un par un par l'API, puis "
                "réunis dans un tableau récapitulatif à vérifier, enregistrer ou exporter.", icon="📚")
        st.session_state.pop("lot", None)
        return
    if len(fichiers) > LOT_MAX:
        st.warning(f"{len(fichiers)} fichiers déposés : seuls les {LOT_MAX} premiers seront traités.")
        fichiers = fichiers[:LOT_MAX]

    signature = tuple((f.name, f.size) for f in fichiers)
    if st.session_state.get("lot", {}).get("signature") != signature:
        st.session_state.pop("lot", None)
    if "lot" not in st.session_state:
        if not st.button(f"▶️ Extraire les {len(fichiers)} reçus", type="primary"):
            return
        lignes, barre = [], st.progress(0.0, text="Lecture des reçus...")
        for k, f in enumerate(fichiers):
            contenu = f.getvalue()
            ligne = {"fichier": f.name, "empreinte": empreinte_de(contenu), "erreur": None,
                     "societe_connue": False, "adresse_connue": False, **{c: None for c in CHAMPS}}
            try:
                resultat, _ = traiter(contenu, f.name)
                ligne.update({c: resultat[c] for c in CHAMPS},
                             societe_connue=resultat["societe_connue"],
                             adresse_connue=resultat["adresse_connue"])
            except ErreurAPI as erreur:
                ligne["erreur"] = str(erreur)
            lignes.append(ligne)
            barre.progress((k + 1) / len(fichiers), text=f"Reçu {k + 1} / {len(fichiers)} : {f.name}")
        barre.empty()
        st.session_state["lot"] = {"signature": signature, "lignes": lignes}
        st.rerun()

    lignes = st.session_state["lot"]["lignes"]
    valides = [l for l in lignes if not l["erreur"]]
    recap = st.container()

    # ---- correction (les modifications mettent à jour le récapitulatif ci-dessus)
    deja = historique_ou_vide()
    vus = set()
    initial = {l["fichier"]: statut_ligne(l, deja, vus) for l in lignes}
    with st.expander("✏️ Corriger les valeurs avant d'enregistrer", expanded=False):
        st.caption("Les doublons sont décochés : cochez « Enregistrer » pour les garder quand même.")
        edition = pd.DataFrame([{"Enregistrer": initial[l["fichier"]] not in ("exact", "probable"),
                                 "Fichier": l["fichier"],
                                 **{LIBELLES[c]: l[c] for c in CHAMPS}} for l in valides])
        if not edition.empty:
            edition["Total"] = edition["Total"].astype(float)
            edition = st.data_editor(
                edition, hide_index=True, width="stretch", key="lot_edition",
                disabled=["Fichier"],
                column_config={
                    "Enregistrer": st.column_config.CheckboxColumn(width="small"),
                    "Total": st.column_config.NumberColumn(format="%.2f", min_value=0),
                    "Date": st.column_config.TextColumn(help="Format AAAA-MM-JJ",
                                                        validate=r"^\d{4}-\d{2}-\d{2}$"),
                })
    # report des corrections sur les lignes
    corrigees = []
    for l in lignes:
        l = dict(l)
        if not l["erreur"]:
            rang = edition.index[edition["Fichier"] == l["fichier"]][0]
            for c in CHAMPS:
                v = edition.at[rang, LIBELLES[c]]
                if c != "total" and v != l[c]:
                    if c == "societe":
                        l["societe_connue"] = False
                    if c == "adresse":
                        l["adresse_connue"] = False
                l[c] = None if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else v
            l["choisi"] = bool(edition.at[rang, "Enregistrer"])
        corrigees.append(l)

    vus = set()
    for l in corrigees:
        l["statut"] = statut_ligne(l, deja, vus)

    with recap:
        n = {s: sum(l["statut"] == s for l in corrigees) for s in STATUTS}
        for colonne, (icone, titre, valeur, couleur) in zip(st.columns(5), [
                ("🧾", "Reçus traités", len(corrigees), "#2563eb"), ("✅", "Complets", n["ok"], "#16a34a"),
                ("⚠️", "À vérifier", n["verifier"], "#d97706"), ("🔁", "Doublons", n["exact"] + n["probable"], "#7c3aed"),
                ("⛔", "Erreurs", n["erreur"], "#dc2626")]):
            kpi(colonne, icone, valeur, titre, couleur)
        st.write("")
        tableau = pd.DataFrame([{"Fichier": l["fichier"], "Statut": STATUTS[l["statut"]],
                                 **{LIBELLES[c]: l[c] for c in CHAMPS}} for l in corrigees])
        textes = [c for c in tableau.columns if c != "Total"]
        tableau[textes] = tableau[textes].fillna("")
        st.dataframe(tableau.style.apply(lambda _: couleurs(tableau, corrigees), axis=None)
                     .format({"Total": lambda v: "" if v is None or pd.isna(v) else f"{v:.2f}"}),
                     hide_index=True, width="stretch",
                     column_config={"Fichier": st.column_config.TextColumn(width="small"),
                                    "Adresse": st.column_config.TextColumn(width="medium"),
                                    "Société": st.column_config.TextColumn(width="medium")})
        st.caption("🟧 champ non trouvé · 🟨 société ou adresse non reconnue parmi les valeurs connues : "
                   "à vérifier. Ouvrez « Corriger les valeurs » sous le tableau pour les modifier.")
        for l in corrigees:
            if l["erreur"]:
                st.error(f"{l['fichier']} : {l['erreur']}")

    # ---- actions
    a, b = st.columns(2)
    export = pd.DataFrame([{"fichier": l["fichier"], **{c: l[c] for c in CHAMPS}}
                           for l in corrigees if not l["erreur"]])
    a.download_button("⬇️ Exporter le lot en CSV", export.to_csv(index=False).encode("utf-8-sig"),
                      file_name="recus_lot.csv", mime="text/csv", width="stretch")
    a_enregistrer = [l for l in corrigees if not l["erreur"] and l.get("choisi") and l["statut"] != "exact"]
    if b.button(f"💾 Enregistrer {len(a_enregistrer)} reçu(s) dans l'historique", type="primary",
                width="stretch", disabled=not a_enregistrer):
        ajoutes, refuses = 0, []
        for l in a_enregistrer:
            try:
                ajoutes += enregistrer(preparer(l, l["empreinte"], l["fichier"]))
            except (ValueError, ErreurAPI) as erreur:
                refuses.append(f"{l['fichier']} : {erreur}")
        historique.clear()
        st.toast(f"{ajoutes} reçu(s) enregistré(s)", icon="✅")
        for r in refuses:
            st.error(r)
        if not refuses:
            st.rerun()


# ================================================================= page 3 : historique
def page_historique():
    entete("Historique", "Les reçus que vous avez vérifiés et enregistrés.")
    try:
        recus = historique()
    except ErreurAPI as erreur:
        st.error(str(erreur))
        return
    if not recus:
        st.info("Aucun reçu enregistré pour l'instant. Importez des reçus depuis « Analyser un reçu » "
                "ou « Traitement par lot », puis enregistrez-les.", icon="🗂️")
        a, b = st.columns(2)
        if a.button("Analyser un reçu", icon=":material/receipt_long:", width="stretch"):
            st.switch_page(PAGE_RECU)
        if b.button("Traitement par lot", icon=":material/library_add:", width="stretch"):
            st.switch_page(PAGE_LOT)
        return

    vue = pd.DataFrame(recus)
    vue["total"] = pd.to_numeric(vue["total"], errors="coerce")
    st.caption(f"{len(vue)} reçu(s) enregistré(s). Cochez des lignes pour les supprimer.")
    tableau = vue[["id", "date", "societe", "total", "adresse", "fichier", "ajoute_le"]]
    tableau = tableau.rename(columns={"id": "N°", "date": "Date", "societe": "Société", "total": "Total (RM)",
                                      "adresse": "Adresse",
                                      "fichier": "Fichier", "ajoute_le": "Ajouté le"})
    textes = [c for c in tableau.columns if c not in ("N°", "Total (RM)")]
    tableau[textes] = tableau[textes].fillna("")
    selection = st.dataframe(tableau, hide_index=True, width="stretch", on_select="rerun",
                             selection_mode="multi-row", key="historique",
                             column_config={"Total (RM)": st.column_config.NumberColumn(format="%.2f"),
                                            "Adresse": st.column_config.TextColumn(width="medium")})
    lignes = selection.selection.rows
    a, b = st.columns(2)
    a.download_button("⬇️ Exporter l'historique en CSV",
                      tableau.to_csv(index=False).encode("utf-8-sig"),
                      file_name="historique_recus.csv", mime="text/csv", width="stretch")
    if b.button(f"🗑️ Supprimer la sélection ({len(lignes)})", disabled=not lignes, width="stretch"):
        try:
            for i in lignes:
                requete("DELETE", f"/recus/{int(tableau.iloc[i]['N°'])}")
        except ErreurAPI as erreur:
            st.error(str(erreur))
        historique.clear()
        st.rerun()


# ================================================================= page d'accueil
SCORES = [("Adresse", 79.7), ("Total", 77.4), ("Société", 74.7), ("Date", 70.5)]


def page_accueil():
    st.markdown("""<div class="hero"><span class="surtitre">OCR · Machine Learning · API REST</span>
    <h1>Vos reçus, lus et classés automatiquement</h1>
    <p>Déposez une photo, un scan ou un PDF : ReçuScan en extrait la société, l'adresse, la date et
    le total, puis garde les reçus vérifiés dans un historique.</p></div>""", unsafe_allow_html=True)
    a, b, _ = st.columns([1, 1, 2])
    if a.button("Analyser un reçu", type="primary", icon=":material/receipt_long:", width="stretch"):
        st.switch_page(PAGE_RECU)
    if b.button("Traitement par lot", icon=":material/library_add:", width="stretch"):
        st.switch_page(PAGE_LOT)

    titre_section("Comment ça marche")
    for colonne, (num, titre, detail) in zip(st.columns(4), [
            ("1", "Déposer", "L'interface envoie le reçu à l'API, avec sa clé d'accès."),
            ("2", "Lire", "L'image est prétraitée (PDF à 150 DPI), puis lue par Tesseract OCR."),
            ("3", "Extraire", "Une Regex trouve la date ; un classifieur Extra Trees trouve la société, l'adresse et le total."),
            ("4", "Suivre", "Les reçus vérifiés sont enregistrés dans l'historique, sans doublon.")]):
        colonne.markdown(f'<div class="carte etape"><div class="num">{num}</div>'
                         f'<b>{titre}</b><br><span>{detail}</span></div>', unsafe_allow_html=True)

    gauche, droite = st.columns([1, 1], gap="medium")
    with gauche:
        titre_section("Précision mesurée")
        barres = "".join(f'<div class="ligne-score"><span>{nom}</span><b>{str(v).replace(".", ",")} %</b></div>'
                         f'<div class="barre"><div style="width:{v}%"></div></div>' for nom, v in SCORES)
        st.markdown(f'<div class="carte">{barres}<span style="color:#64748b;font-size:.85rem">Sur 340 reçus '
                    f'de test du jeu SROIE 2019. Vérifiez toujours les valeurs avant de les utiliser.</span></div>',
                    unsafe_allow_html=True)
    with droite:
        titre_section("Que voulez-vous faire ?")
        for page, icone, titre, detail in [
                (PAGE_RECU, ":material/receipt_long:", "Analyser un reçu", "Extraction détaillée, cadres sur l'image, correction"),
                (PAGE_LOT, ":material/library_add:", "Traitement par lot", f"Jusqu'à {LOT_MAX} reçus, tableau récapitulatif"),
                (PAGE_HISTORIQUE, ":material/history:", "Historique", "Reçus enregistrés, export CSV, suppression")]:
            with st.container(key=f"carte_lien_{page.url_path}"):
                c1, c2 = st.columns([3, 1], vertical_alignment="center")
                c1.markdown(f"**{titre}**  \n<span style='color:#64748b'>{detail}</span>", unsafe_allow_html=True)
                if c2.button("Ouvrir", icon=icone, key=f"ouvrir_{page.url_path}", width="stretch"):
                    st.switch_page(page)


# ================================================================= navigation
PAGE_ACCUEIL = st.Page(page_accueil, title="Accueil", icon=":material/home:", url_path="accueil", default=True)
PAGE_RECU = st.Page(onglet_recu, title="Analyser un reçu", icon=":material/receipt_long:", url_path="analyser")
PAGE_LOT = st.Page(onglet_lot, title="Traitement par lot", icon=":material/library_add:", url_path="lot")
PAGE_HISTORIQUE = st.Page(page_historique, title="Historique", icon=":material/history:", url_path="historique")
st.navigation([PAGE_ACCUEIL, PAGE_RECU, PAGE_LOT, PAGE_HISTORIQUE], position="top").run()
