import streamlit as st
import pickle
import os
import cv2
import numpy as np
from PIL import Image

MODEL_PATH = "model.pkl"
UPLOAD_DIR = "uploads"

if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

def extraire_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # pct_rouille
    lower_rouille = np.array([5, 50, 50])
    upper_rouille = np.array([30, 255, 200])
    masque_rouille = cv2.inRange(hsv, lower_rouille, upper_rouille)

    lower_feuille = np.array([20, 30, 20])
    upper_feuille = np.array([90, 255, 255])
    masque_feuille = cv2.inRange(hsv, lower_feuille, upper_feuille)
    masque_feuille = cv2.bitwise_or(masque_feuille, masque_rouille)

    total_pixels = np.count_nonzero(masque_feuille)
    if total_pixels == 0:
        total_pixels = img.shape[0] * img.shape[1]
    pct_rouille = np.count_nonzero(masque_rouille) / total_pixels

    # rugosite
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    rugosite = np.mean(magnitude)

    # nb_taches
    masque_clean = cv2.morphologyEx(masque_rouille, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    num_labels, _ = cv2.connectedComponents(masque_clean)
    nb_taches = num_labels - 1

    return pct_rouille, rugosite, nb_taches


st.set_page_config(page_title="Diagnostic Rouille Maïs", layout="wide")
st.title("Diagnostic Rouille Polysora - Madagascar")

if "historique" not in st.session_state:
    st.session_state.historique = []

# --- Upload + Prédiction ---
st.subheader("Téléverser une Image de Feuille")
fichier = st.file_uploader("Choisir une image", type=["jpg", "jpeg", "png"])

if fichier is not None:
    chemin_sauve = os.path.join(UPLOAD_DIR, fichier.name)
    with open(chemin_sauve, "wb") as f:
        f.write(fichier.getbuffer())

    res = extraire_features(chemin_sauve)
    if res:
        pct_rouille, rugosite, nb_taches = res
        pred = model.predict([[pct_rouille, rugosite, nb_taches]])[0]

        col1, col2 = st.columns(2)
        with col1:
            st.image(Image.open(chemin_sauve), caption="Image uploadée")
        with col2:
            if pred == 1:
                st.error("🔴 Feuille Malade")
            else:
                st.success("🟢 Feuille Saine")
            st.write(f"**pct_rouille**: {pct_rouille:.4f}")
            st.write(f"**rugosite**: {rugosite:.2f}")
            st.write(f"**nb_taches**: {nb_taches}")

        st.session_state.historique.append({
            "nom": fichier.name,
            "chemin": chemin_sauve,
            "diagnostic": "Malade" if pred == 1 else "Saine"
        })

# --- Galerie Historique ---
if st.session_state.historique:
    st.subheader("📸 Historique des Détections")
    cols = st.columns(4)
    for i, entree in enumerate(st.session_state.historique):
        with cols[i % 4]:
            st.image(Image.open(entree["chemin"]), caption=entree["nom"])
            couleur = "🔴" if entree["diagnostic"] == "Malade" else "🟢"
            st.write(f"{couleur} {entree['diagnostic']}")