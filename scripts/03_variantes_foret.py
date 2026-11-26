"""
Tableau récapitulatif des variantes de la forêt aléatoire (mémoire, section 3.4).

Trois jeux de variables :
  V1 = les 6 indicateurs d'origine (Type, 2 températures, vitesse, couple, usure)
  V2 = V1 + écart de température + puissance   (étape intermédiaire)
  V3 = V2 + produit usure x couple              (modèle des chapitres 6 à 8)

Trois protocoles d'évaluation, appliqués à l'identique aux trois jeux :
  A = test aléatoire : 7 500 lignes tirées au hasard pour apprendre, 2 500 pour tester
  B = validation croisée 5 plis sur les 10 000 lignes (mêmes plis pour V1, V2 et V3)
  C = découpage selon l'ordre des lignes : les 7 500 premières pour apprendre, les 2 500 dernières pour tester

Même modèle partout : 300 arbres, profondeur 10, class_weight balanced_subsample,
random_state 42, standardisation + one-hot dans un Pipeline (donc ajustés sur
l'apprentissage seulement, et ré-ajustés pli par pli en validation croisée).

Usage : python 03_variantes_foret.py [chemin_du_csv] [dossier_de_sortie]
"""
import sys, os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)

csv = sys.argv[1] if len(sys.argv) > 1 else "ai4i2020.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "resultats"
os.makedirs(out, exist_ok=True)

df = pd.read_csv(csv)
df.columns = [c.strip() for c in df.columns]
A, P, S, T, W = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
                 "Torque [Nm]", "Tool wear [min]")
df["Temp_diff"] = df[P] - df[A]
df["Power"] = df[T] * df[S] * 2 * np.pi / 60
df["WxT"] = df[W] * df[T]
y = df["Machine failure"].to_numpy()

base = [A, P, S, T, W]
variantes = {
    "V1 variables d'origine": base,
    "V2 + écart de température et puissance": base + ["Temp_diff", "Power"],
    "V3 + usure x couple (modèle des chap. 6 à 8)": base + ["Temp_diff", "Power", "WxT"],
}

def modele(num):
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(drop="first"), ["Type"])])
    return Pipeline([("prep", prep),
                     ("clf", RandomForestClassifier(n_estimators=300, max_depth=10,
                                                    class_weight="balanced_subsample",
                                                    random_state=42, n_jobs=-1))])

def scores(yt, pred, proba):
    return {"precision": precision_score(yt, pred), "recall": recall_score(yt, pred),
            "f1": f1_score(yt, pred), "roc_auc": roc_auc_score(yt, proba),
            "ap": average_precision_score(yt, proba)}

skf = StratifiedKFold(5, shuffle=True, random_state=42)   # LES mêmes plis pour toutes les variantes
idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.25, random_state=42, stratify=y)
cut = 7500
res = {}
for nom, num in variantes.items():
    X = df[["Type"] + num]
    r = {}
    # A. test aléatoire
    m = modele(num).fit(X.iloc[idx_tr], y[idx_tr])
    r["A_test_aleatoire"] = scores(y[idx_te], m.predict(X.iloc[idx_te]), m.predict_proba(X.iloc[idx_te])[:, 1])
    # B. validation croisée 5 plis (moyenne et écart-type sur les 5 plis)
    cv = cross_validate(modele(num), X, y, cv=skf,
                        scoring={"precision": "precision", "recall": "recall", "f1": "f1",
                                 "roc_auc": "roc_auc", "ap": "average_precision"})
    r["B_validation_croisee"] = {k[5:]: [float(v.mean()), float(v.std())] for k, v in cv.items() if k.startswith("test_")}
    # C. découpage selon l'ordre des lignes
    m = modele(num).fit(X.iloc[:cut], y[:cut])
    r["C_ordre_des_lignes"] = scores(y[cut:], m.predict(X.iloc[cut:]), m.predict_proba(X.iloc[cut:])[:, 1])
    res[nom] = r
    print(nom)
    print("  A :", {k: round(v, 3) for k, v in r["A_test_aleatoire"].items()})
    print("  B :", {k: (round(v[0], 3), round(v[1], 3)) for k, v in r["B_validation_croisee"].items()})
    print("  C :", {k: round(v, 3) for k, v in r["C_ordre_des_lignes"].items()})

with open(os.path.join(out, "variantes.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("\nRésultats écrits dans", os.path.join(out, "variantes.json"))
