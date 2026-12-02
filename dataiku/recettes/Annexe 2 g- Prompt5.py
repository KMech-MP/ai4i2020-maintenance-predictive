"""
Annexe 2- g-Prompt5 - Les variantes de la foret- les indicateurs que j’ai construits à partir de la physique du procédé améliorent-ils vraiment la détection des pannes ?
Entrée : ai4i2020      Sortie : variantes_foret (3 variantes x 3 protocoles : précision, rappel, F1, AUC ROC, précision moyenne)
V1 = variables d'origine ; V2 = + écart de température et puissance ; V3 = + usure x couple (modèle retenu dans le mémoire).
Protocoles : test aléatoire 75/25 ; validation croisée 5 plis (mêmes plis pour les trois variantes) ; ordre des lignes (7 500 / 2 500).
Durée : environ 1 minute.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)

import dataiku
import pandas as pd

def lire(nom):
    df = dataiku.Dataset(nom).get_dataframe()
    df.columns = [c.strip() for c in df.columns]
    return df

def ecrire(nom, df):
    dataiku.Dataset(nom).write_with_schema(df)
df = lire("ai4i2020")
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

lignes = []
nom_proto = {"A_test_aleatoire": "Test aléatoire", "B_validation_croisee": "Validation croisée 5 plis", "C_ordre_des_lignes": "Ordre des lignes"}
for v, r in res.items():
    for pk, sc in r.items():
        lignes.append({"variante": v, "protocole": nom_proto[pk], **{m: (x[0] if isinstance(x, list) else x) for m, x in sc.items()}})
ecrire("variantes_foret", pd.DataFrame(lignes))
