"""
====================================================================
 [Script 01/04 du dossier de calcul — voir LISEZMOI.txt]
 ÉTUDE DE MAINTENANCE PRÉDICTIVE — GÉNÉRATION DU MODÈLE
 Jeu de données : AI4I 2020 Predictive Maintenance Dataset
====================================================================

Ce script reproduit, étape par étape, la construction du modèle
de forêt aléatoire présenté dans le mémoire. Chaque section est
commentée pour être compréhensible même sans expérience préalable
en data science.

Pour l'exécuter :
  1. Installer les bibliothèques nécessaires si ce n'est pas déjà fait :
       pip install pandas scikit-learn matplotlib seaborn
  2. Placer le fichier ai4i2020.csv dans le même dossier que ce script
  3. Lancer : python modele_maintenance_predictive.py
     (ou, plus simple : copier-coller ce script dans Google Colab)
====================================================================
"""

import pandas as pd
import numpy as np

# --------------------------------------------------------------
# ÉTAPE 1 — CHARGER LES DONNÉES
# --------------------------------------------------------------
# pandas lit le fichier CSV et le transforme en tableau manipulable,
# appelé "DataFrame" (comme un Excel, mais en Python).

import sys
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "ai4i2020.csv")
df.columns = [c.strip() for c in df.columns]  # sécurité : enlève les espaces parasites

print("Nombre total de lignes (cycles de production observés) :", len(df))
print("Nombre de pannes :", df["Machine failure"].sum())
print("Aperçu des 5 premières lignes :")
print(df.head())


# --------------------------------------------------------------
# ÉTAPE 2 — PRÉPARER LES DONNÉES
# --------------------------------------------------------------

# 2.a) Construire trois nouvelles variables, plus riches que les mesures brutes.
#      Voir le mémoire, section 6.2, pour la justification physique.

df["Temp_diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
df["Power"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
df["WxT"] = df["Tool wear [min]"] * df["Torque [Nm]"]   # usure x couple (règle de surcharge)

# 2.b) Choisir les variables d'entrée (ce que le modèle a le droit de regarder).
#      IMPORTANT : on exclut volontairement TWF, HDF, PWF, OSF, RNF, qui ne sont
#      connues qu'APRÈS la panne — les inclure serait donner la réponse au modèle
#      avant qu'il ne la cherche (voir mémoire, section 6.1 : « fuite de données »).

colonnes_features = [
    "Type",                       # gamme du produit (L, M, H)
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temp_diff",
    "Power",
    "WxT",
]
colonne_cible = "Machine failure"  # ce qu'on cherche à prédire (0 = normal, 1 = panne)

X = df[colonnes_features]   # X = les indices (les données d'entrée)
y = df[colonne_cible]        # y = la réponse (ce qu'on veut deviner)


# --------------------------------------------------------------
# ÉTAPE 3 — SÉPARER APPRENTISSAGE / TEST
# --------------------------------------------------------------
# On met de côté 25 % des lignes : le modèle ne les verra jamais pendant
# l'entraînement. On s'en sert ensuite pour vérifier honnêtement s'il a
# bien "compris", et pas seulement "récité" les cas déjà vus.
#
# stratify=y garantit que la proportion de pannes (3,4 %) est la même
# dans le tas d'entraînement et dans le tas de test.

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,       # 25 % des données pour le test, 75 % pour l'entraînement
    random_state=42,      # "graine aléatoire" fixe : le tirage sera toujours le même,
                           # ce qui rend le résultat reproductible d'une exécution à l'autre
    stratify=y,
)

print("\nDonnées d'entraînement :", X_train.shape[0], "lignes,", y_train.sum(), "pannes")
print("Données de test        :", X_test.shape[0], "lignes,", y_test.sum(), "pannes")


# --------------------------------------------------------------
# ÉTAPE 4 — TRANSFORMER LES VARIABLES POUR LE MODÈLE
# --------------------------------------------------------------
# La colonne "Type" contient du texte (L, M, H) : les algorithmes ont besoin
# de chiffres. On transforme donc cette colonne en plusieurs colonnes 0/1
# (encodage "one-hot"). Les variables numériques sont mises à l'échelle
# (standardisées) par souci de bonne pratique générale, même si la forêt
# aléatoire n'en a pas strictement besoin (voir mémoire, section 6.3).

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

variables_numeriques = [
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]", "Temp_diff", "Power", "WxT",
]
variables_categorielles = ["Type"]

preparation = ColumnTransformer([
    ("num", StandardScaler(), variables_numeriques),
    ("cat", OneHotEncoder(drop="first"), variables_categorielles),
])


# --------------------------------------------------------------
# ÉTAPE 5 — CRÉER ET ENTRAÎNER LA FORÊT ALÉATOIRE
# --------------------------------------------------------------
# On assemble la préparation des données ET le modèle dans un seul objet
# appelé "Pipeline" : c'est une bonne pratique qui évite tout mélange
# accidentel entre les données d'entraînement et de test.
#
# Paramètres choisis :
#   n_estimators=300        -> la forêt est composée de 300 arbres de décision
#   max_depth=10             -> chaque arbre ne peut poser que 10 questions
#                                successives au maximum (évite le "par cœur")
#   class_weight="balanced_subsample"
#                             -> on force le modèle à accorder plus d'attention
#                                aux pannes, qui sont rares (3,4 % des cas)
#   random_state=42          -> résultat reproductible

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

modele_foret = Pipeline([
    ("preparation", preparation),
    ("classifieur", RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,   # utilise tous les cœurs du processeur disponibles, pour aller plus vite
    )),
])

# La ligne suivante est LE moment où le modèle "apprend" :
# il regarde les 7 500 lignes d'entraînement et leurs mesures,
# et ajuste ses 300 arbres pour mieux distinguer panne / pas panne.
modele_foret.fit(X_train, y_train)

print("\nLe modèle a été entraîné avec succès.")


# --------------------------------------------------------------
# ÉTAPE 6 — ÉVALUER LE MODÈLE SUR DES DONNÉES JAMAIS VUES
# --------------------------------------------------------------

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Le modèle donne deux types de réponses :
#   .predict()       -> une réponse tranchée : 0 (normal) ou 1 (panne)
#   .predict_proba() -> une probabilité de panne, entre 0 et 1

y_pred = modele_foret.predict(X_test)
y_proba = modele_foret.predict_proba(X_test)[:, 1]  # probabilité de la classe "panne"

print("\n=== RAPPORT DE PERFORMANCE (jeu de test, 2 500 lignes jamais vues) ===\n")
print(classification_report(y_test, y_pred, target_names=["Normal", "Panne"], digits=3))

print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred))
# Lecture :
#   [ [vrais négatifs,  faux positifs ]
#     [faux négatifs,   vrais positifs] ]

print("\nAUC ROC :", round(roc_auc_score(y_test, y_proba), 3))
# Plus proche de 1 = meilleure capacité à distinguer panne / pas panne


# --------------------------------------------------------------
# BONUS — QUELLES VARIABLES COMPTENT LE PLUS POUR LE MODÈLE
# --------------------------------------------------------------

classifieur_entraine = modele_foret.named_steps["classifieur"]
noms_variables = (
    variables_numeriques
    + list(modele_foret.named_steps["preparation"]
           .named_transformers_["cat"].get_feature_names_out(variables_categorielles))
)
importances = classifieur_entraine.feature_importances_

print("\n=== IMPORTANCE DES VARIABLES ===")
for nom, score in sorted(zip(noms_variables, importances), key=lambda t: -t[1]):
    print(f"  {nom:30s} {score:.3f}")


# --------------------------------------------------------------
# BONUS — SAUVEGARDER LE MODÈLE POUR LE RÉUTILISER PLUS TARD
# --------------------------------------------------------------
# Une fois entraîné, on peut sauvegarder le modèle dans un fichier,
# pour ne pas avoir à refaire l'entraînement à chaque fois.

import joblib
joblib.dump(modele_foret, "modele_foret_aleatoire.joblib")
print("\nModèle sauvegardé dans 'modele_foret_aleatoire.joblib'")

# Pour le recharger plus tard, dans un autre script :
#   modele_foret = joblib.load("modele_foret_aleatoire.joblib")
#   nouvelle_prediction = modele_foret.predict(nouvelles_donnees)
