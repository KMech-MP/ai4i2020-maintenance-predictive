"""
====================================================================
 DÉMONSTRATION — UTILISER LE MODÈLE DÉJÀ ENTRAÎNÉ
====================================================================
Ce script recharge le modèle sauvegardé (modele_foret_aleatoire.joblib)
et l'utilise pour prédire si une machine risque de tomber en panne,
sans avoir besoin de refaire tout l'entraînement.

Utile pour ta soutenance : c'est la partie "mise en pratique" du modèle,
qui montre concrètement à quoi il sert une fois construit.
====================================================================
"""

import joblib
import pandas as pd
import numpy as np

# --------------------------------------------------------------
# ÉTAPE 1 — RECHARGER LE MODÈLE DÉJÀ ENTRAÎNÉ
# --------------------------------------------------------------
# Assure-toi que le fichier .joblib est dans le même dossier que ce script.

modele = joblib.load("modele_foret_aleatoire.joblib")
print("Modèle chargé avec succès.\n")


# --------------------------------------------------------------
# ÉTAPE 2 — DÉCRIRE UNE (OU PLUSIEURS) NOUVELLE(S) MACHINE(S)
# --------------------------------------------------------------
# Remplace les valeurs ci-dessous par les mesures réelles d'une machine
# que tu veux évaluer. Il faut fournir exactement les mêmes colonnes
# que celles utilisées à l'entraînement.

machines_a_tester = pd.DataFrame([
    {
        "Type": "L",
        "Air temperature [K]": 302.5,
        "Process temperature [K]": 311.0,
        "Rotational speed [rpm]": 1350,
        "Torque [Nm]": 58.0,
        "Tool wear [min]": 210,
    },
    {
        "Type": "H",
        "Air temperature [K]": 298.0,
        "Process temperature [K]": 308.5,
        "Rotational speed [rpm]": 1550,
        "Torque [Nm]": 38.0,
        "Tool wear [min]": 15,
    },
])

# Recalculer les trois variables construites (mêmes formules qu'à l'entraînement)
machines_a_tester["Temp_diff"] = (
    machines_a_tester["Process temperature [K]"] - machines_a_tester["Air temperature [K]"]
)
machines_a_tester["Power"] = (
    machines_a_tester["Torque [Nm]"] * machines_a_tester["Rotational speed [rpm]"] * 2 * np.pi / 60
)
machines_a_tester["WxT"] = machines_a_tester["Tool wear [min]"] * machines_a_tester["Torque [Nm]"]


# --------------------------------------------------------------
# ÉTAPE 3 — DEMANDER AU MODÈLE SON VERDICT
# --------------------------------------------------------------

predictions = modele.predict(machines_a_tester)
probabilites = modele.predict_proba(machines_a_tester)[:, 1]  # probabilité de panne

print("=== RÉSULTATS ===\n")
for i, (pred, proba) in enumerate(zip(predictions, probabilites)):
    verdict = "⚠️  RISQUE DE PANNE" if pred == 1 else "✅ Fonctionnement normal attendu"
    print(f"Machine {i + 1} : {verdict}  (probabilité de panne estimée : {proba:.1%})")
