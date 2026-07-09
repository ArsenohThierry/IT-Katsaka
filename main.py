import cv2
import numpy as np
import pandas as pd
import os
from glob import glob
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import confusion_matrix
import pickle



    
def extraire_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # --- X1: pct_rouille ---
    # teintes marron/jaune/orange (rouille)
    lower_rouille = np.array([5, 50, 50])
    upper_rouille = np.array([30, 255, 200])
    masque_rouille = cv2.inRange(hsv, lower_rouille, upper_rouille)

    # masque de la feuille (exclure fond, souvent blanc/gris)
    lower_feuille = np.array([20, 30, 20])
    upper_feuille = np.array([90, 255, 255])
    masque_feuille = cv2.inRange(hsv, lower_feuille, upper_feuille)
    masque_feuille = cv2.bitwise_or(masque_feuille, masque_rouille)

    total_pixels_feuille = np.count_nonzero(masque_feuille)
    if total_pixels_feuille == 0:
        total_pixels_feuille = img.shape[0] * img.shape[1]

    pct_rouille = np.count_nonzero(masque_rouille) / total_pixels_feuille

    # --- X2: rugosite (Sobel) ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    rugosite = np.mean(magnitude)

    # --- X3: nb_taches (composantes connexes du masque rouille) ---
    masque_clean = cv2.morphologyEx(masque_rouille, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    num_labels, _ = cv2.connectedComponents(masque_clean)
    nb_taches = num_labels - 1  # -1 pour exclure le fond

    return pct_rouille, rugosite, nb_taches


def construire_dataset(base_path="dataset"):
    lignes = []

    for label_nom, label_val in [("saines", 0), ("malades", 1)]:
        dossier = os.path.join(base_path, label_nom)
        images = glob(os.path.join(dossier, "*.jpg")) + \
                 glob(os.path.join(dossier, "*.jpeg")) + \
                 glob(os.path.join(dossier, "*.png"))

        for img_path in images:
            res = extraire_features(img_path)
            if res is None:
                print(f"❌ Échec lecture: {img_path}")
                continue
            pct_rouille, rugosite, nb_taches = res
            lignes.append({
                "ID_Image": os.path.basename(img_path),
                "pct_rouille": pct_rouille,
                "rugosite": rugosite,
                "nb_taches": nb_taches,
                "label_malade": label_val
            })

    df = pd.DataFrame(lignes)
    return df

import numpy as np

def purete(y):
    """P(t) = proportion de la classe majoritaire"""
    if len(y) == 0:
        return 0
    n = len(y)
    n_classe_1 = np.sum(y == 1)
    n_classe_0 = n - n_classe_1
    return max(n_classe_0, n_classe_1) / n


def trouver_meilleur_split(X_column, y):
    X_column = np.array(X_column)
    y = np.array(y)

    # etape 1: trier
    ordre = np.argsort(X_column)
    X_sorted = X_column[ordre]
    y_sorted = y[ordre]

    n = len(X_sorted)
    valeurs_uniques = np.unique(X_sorted)

    meilleur_seuil = None
    meilleure_purete = -1

    # etape 3: parcourir les seuils candidats (milieu entre valeurs uniques consecutives)
    for i in range(len(valeurs_uniques) - 1):
        seuil = (valeurs_uniques[i] + valeurs_uniques[i + 1]) / 2

        masque_gauche = X_column <= seuil
        y_gauche = y[masque_gauche]
        y_droite = y[~masque_gauche]

        if len(y_gauche) == 0 or len(y_droite) == 0:
            continue

        p_gauche = purete(y_gauche)
        p_droite = purete(y_droite)

        p_split = (len(y_gauche) / n) * p_gauche + (len(y_droite) / n) * p_droite

        if p_split > meilleure_purete:
            meilleure_purete = p_split
            meilleur_seuil = seuil

    return meilleur_seuil, meilleure_purete





class Noeud:
    def __init__(self, feature=None, seuil=None, gauche=None, droite=None, valeur=None):
        self.feature = feature      # index de la colonne utilisée pour le split
        self.seuil = seuil          # seuil de split
        self.gauche = gauche        # sous-noeud gauche (Noeud)
        self.droite = droite        # sous-noeud droit (Noeud)
        self.valeur = valeur        # classe prédite (si feuille)

    def est_feuille(self):
        return self.valeur is not None


def build_tree(X, y, depth=0, max_depth=5):
    X = np.array(X)
    y = np.array(y)
    n_samples, n_features = X.shape

    # Condition d'arret: noeud pur ou profondeur max atteinte
    if purete(y) == 1.0 or depth >= max_depth or n_samples < 2:
        classe_majoritaire = np.bincount(y).argmax()
        return Noeud(valeur=classe_majoritaire)

    # Chercher le meilleur split parmi toutes les features
    meilleure_feature = None
    meilleur_seuil = None
    meilleure_purete = -1

    for f in range(n_features):
        seuil, p = trouver_meilleur_split(X[:, f], y)
        if seuil is not None and p > meilleure_purete:
            meilleure_purete = p
            meilleur_seuil = seuil
            meilleure_feature = f

    # Aucun split utile trouve -> feuille
    if meilleure_feature is None:
        classe_majoritaire = np.bincount(y).argmax()
        return Noeud(valeur=classe_majoritaire)

    # Split effectif
    masque_gauche = X[:, meilleure_feature] <= meilleur_seuil
    X_gauche, y_gauche = X[masque_gauche], y[masque_gauche]
    X_droite, y_droite = X[~masque_gauche], y[~masque_gauche]

    noeud_gauche = build_tree(X_gauche, y_gauche, depth + 1, max_depth)
    noeud_droite = build_tree(X_droite, y_droite, depth + 1, max_depth)

    return Noeud(feature=meilleure_feature, seuil=meilleur_seuil,
                  gauche=noeud_gauche, droite=noeud_droite)


def predict_un(noeud, x):
    if noeud.est_feuille():
        return noeud.valeur
    if x[noeud.feature] <= noeud.seuil:
        return predict_un(noeud.gauche, x)
    else:
        return predict_un(noeud.droite, x)


def predict(noeud, X):
    X = np.array(X)
    return np.array([predict_un(noeud, x) for x in X])

class RandomForestMaison:
    def __init__(self, n_arbres=10, max_depth=5, ratio_echantillon=1.0):
        self.n_arbres = n_arbres
        self.max_depth = max_depth
        self.ratio_echantillon = ratio_echantillon
        self.arbres = []

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        n_samples = X.shape[0]
        n_echantillon = int(n_samples * self.ratio_echantillon)

        self.arbres = []
        for _ in range(self.n_arbres):
            # Bagging: tirage avec remplacement
            indices = np.random.choice(n_samples, size=n_echantillon, replace=True)
            X_boot, y_boot = X[indices], y[indices]

            arbre = build_tree(X_boot, y_boot, depth=0, max_depth=self.max_depth)
            self.arbres.append(arbre)

    def predict(self, X):
        X = np.array(X)
        # predictions de chaque arbre: shape (n_arbres, n_samples)
        toutes_preds = np.array([predict(arbre, X) for arbre in self.arbres])

        # vote majoritaire par colonne (par echantillon)
        preds_finales = []
        for i in range(X.shape[0]):
            votes = toutes_preds[:, i]
            preds_finales.append(np.bincount(votes.astype(int)).argmax())

        return np.array(preds_finales)

if __name__ == "__main__":
    # df = construire_dataset("dataset")
    # print(df)
    # print(df.shape)
    # df.to_csv("features.csv", index=False)
    
    df = pd.read_csv("features.csv")
    # # seuil, purete_split = trouver_meilleur_split(df["pct_rouille"], df["label_malade"])
    # # print(f"Meilleur seuil: {seuil}, Purete: {purete_split}")
    
    # for col in ["pct_rouille", "rugosite", "nb_taches"]:
    #     seuil, p = trouver_meilleur_split(df[col], df["label_malade"])
    #     print(f"{col}: seuil={seuil:.4f}, purete={p:.4f}")

    X = df[["pct_rouille", "rugosite", "nb_taches"]].values
    y = df["label_malade"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    arbre = build_tree(X_train, y_train, max_depth=5)
    preds = predict(arbre, X_test)

    accuracy = np.mean(preds == y_test)
    # print(f"Accuracy: {accuracy:.4f}")
    
    rf_maison = RandomForestMaison(n_arbres=10, max_depth=5)
    rf_maison.fit(X_train, y_train)
    preds_rf = rf_maison.predict(X_test)

    accuracy_rf = np.mean(preds_rf == y_test)
    # print(f"Accuracy RF maison: {accuracy_rf:.4f}")
    
    dt_sklearn = DecisionTreeClassifier(criterion="gini", random_state=42)
    dt_sklearn.fit(X_train, y_train)
    preds_dt_sklearn = dt_sklearn.predict(X_test)

    rf_sklearn = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_sklearn.fit(X_train, y_train)
    preds_rf_sklearn = rf_sklearn.predict(X_test)
    
    with open("model.pkl", "wb") as f:
        pickle.dump(rf_sklearn, f)

    print("Modèle sauvegardé en model.pkl")
    
    resultats = {
    "Arbre Maison (Max-Minority)": preds,
    "RF Maison (Max-Minority)": preds_rf,
    "Arbre Sklearn (Gini)": preds_dt_sklearn,
    "RF Sklearn (Gini)": preds_rf_sklearn,
    }

    for nom, preds_modele in resultats.items():
        acc = accuracy_score(y_test, preds_modele)
        prec = precision_score(y_test, preds_modele)
        rec = recall_score(y_test, preds_modele)
        print(f"{nom:35s} | Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f}")
    
    for nom, preds_modele in resultats.items():
        cm = confusion_matrix(y_test, preds_modele)
        print(f"\n{nom}\n{cm}")