import streamlit as st
import pickle
import os
import cv2
import numpy as np
from PIL import Image
from datetime import datetime

MODEL_PATH = "model.pkl"
UPLOAD_DIR = "uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)


@st.cache_resource
def load_model():
    """Load the trained RandomForest model."""
    if not os.path.exists(MODEL_PATH):
        st.error(f"Modèle introuvable : `{MODEL_PATH}`. Entraînez-le d'abord avec `main.py`.")
        st.stop()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def extract_features(image_path):
    """Extract rust percentage, roughness, and spot count from a leaf image."""
    img = cv2.imread(image_path)
    if img is None:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Rust mask (brown/orange hues)
    lower_rust = np.array([5, 50, 50])
    upper_rust = np.array([30, 255, 200])
    rust_mask = cv2.inRange(hsv, lower_rust, upper_rust)

    # Leaf mask (exclude background)
    lower_leaf = np.array([20, 30, 20])
    upper_leaf = np.array([90, 255, 255])
    leaf_mask = cv2.inRange(hsv, lower_leaf, upper_leaf)
    leaf_mask = cv2.bitwise_or(leaf_mask, rust_mask)

    total_pixels = np.count_nonzero(leaf_mask)
    if total_pixels == 0:
        total_pixels = img.shape[0] * img.shape[1]
    rust_pct = np.count_nonzero(rust_mask) / total_pixels

    # Roughness via Sobel
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    roughness = np.mean(magnitude)

    # Spot count via connected components
    clean_mask = cv2.morphologyEx(rust_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num_labels, _ = cv2.connectedComponents(clean_mask)
    spot_count = num_labels - 1

    return rust_pct, roughness, spot_count


# --- Page configuration ---
st.set_page_config(
    page_title="Diagnostic rouille du maïs",
    page_icon=":material/psychiatry:",
    layout="wide",
)

# --- Sidebar ---
with st.sidebar:
    st.title(":material/psychiatry: Diagnostic rouille")
    st.caption("Détection de la rouille polysora sur feuilles de maïs")

    st.divider()

    st.subheader(":material/info: À propos")
    st.markdown(
        """
        Cette application utilise un modèle **Random Forest** entraîné sur des
        caractéristiques visuelles extraites d'images de feuilles de maïs.

        **Caractéristiques analysées :**
        - :material/water_drop: Pourcentage de rouille
        - :material/texture: Rugosité de la surface
        - :material/contract_edit: Nombre de taches
        """
    )

    st.divider()

    with st.container(border=True):
        st.caption("Développé avec :material/bolt: pour Madagascar")

# --- Session state ---
if "history" not in st.session_state:
    st.session_state.history = []

# --- Main content ---
st.title(":material/psychiatry: Diagnostic de la rouille polysora")
st.markdown(
    "Téléversez une photo de feuille de maïs pour détecter la présence de rouille polysora."
)

model = load_model()

# --- Upload section ---
uploaded_file = st.file_uploader(
    "Image de la feuille",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    features = extract_features(file_path)

    if features is not None:
        rust_pct, roughness, spot_count = features
        prediction = model.predict([[rust_pct, roughness, spot_count]])[0]

        # --- Result card ---
        with st.container(border=True):
            result_col, image_col = st.columns([1, 1], vertical_alignment="center")

            with result_col:
                if prediction == 1:
                    st.markdown("## :material/error: Feuille malade")
                    st.badge("Rouille détectée", icon=":material/warning:", color="red")
                else:
                    st.markdown("## :material/check_circle: Feuille saine")
                    st.badge("Aucune rouille", icon=":material/check:", color="green")

                st.divider()

                st.metric("Taux de rouille", f"{rust_pct:.2%}")
                st.metric("Rugosité", f"{roughness:.2f}")
                st.metric("Nombre de taches", str(spot_count))

            with image_col:
                st.image(
                    Image.open(file_path),
                    caption="Image analysée",
                )

        # --- Add to history ---
        st.session_state.history.append({
            "name": uploaded_file.name,
            "path": file_path,
            "diagnosis": "Malade" if prediction == 1 else "Saine",
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        })

        st.toast(
            f"Diagnostic terminé : {st.session_state.history[-1]['diagnosis']}",
            icon=":material/check_circle:",
        )
    else:
        st.error("Impossible de lire l'image. Veuillez en essayer une autre.")

# --- History gallery ---
if st.session_state.history:
    st.divider()
    st.subheader(":material/history: Historique des détections")

    cols = st.columns(4, gap="small")
    for i, entry in enumerate(st.session_state.history):
        with cols[i % 4]:
            with st.container(border=True):
                st.image(Image.open(entry["path"]), caption=entry["name"])
                if entry["diagnosis"] == "Malade":
                    st.badge("Malade", icon=":material/warning:", color="red")
                else:
                    st.badge("Saine", icon=":material/check:", color="green")
                st.caption(entry["timestamp"])