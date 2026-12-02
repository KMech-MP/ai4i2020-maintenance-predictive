"""
RECETTE 1 (Python) — Annexe 2-e.Prompt 3 - Préparation des données- ajout d’indicateurs
Entrée  : ai4i2020
Sorties : ai4i_prepare          (données + écart de température, puissance, usure x couple)
          taux_par_decile        (taux de panne par tranche de 10 % pour chaque indicateur : figure 2)
          taux_croises           (taux de panne par case, vitesse x couple et usure x couple : figure 3)
"""
import numpy as np
import pandas as pd
import dataiku
import pandas as pd

def lire(nom):
    df = dataiku.Dataset(nom).get_dataframe()
    df.columns = [c.strip() for c in df.columns]
    return df

def ecrire(nom, df):
    dataiku.Dataset(nom).write_with_schema(df)

df = lire("ai4i2020")
A, P, S, T, W = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]")
df["Temp_diff"] = df[P] - df[A]
df["Power"] = df[T] * df[S] * 2 * np.pi / 60
df["WxT"] = df[W] * df[T]
ecrire("ai4i_prepare", df)

# --- étape 1 : chaque indicateur seul, en dix tranches de même effectif (déciles)
noms = {A: "T° air", P: "T° process", S: "Vitesse", T: "Couple", W: "Usure"}
lignes = []
for col, nom in noms.items():
    tranche = pd.qcut(df[col], 10, labels=False, duplicates="drop") + 1
    g = df.groupby(tranche)["Machine failure"].agg(["mean", "sum", "count"])
    for d, r in g.iterrows():
        lignes.append({"indicateur": nom, "tranche": int(d), "taux_panne_pct": 100 * r["mean"], "pannes": int(r["sum"]), "cycles": int(r["count"])})
g = df.groupby("Type")["Machine failure"].agg(["mean", "sum", "count"])
for t, r in g.iterrows():
    lignes.append({"indicateur": "Gamme", "tranche": {"L": 1, "M": 2, "H": 3}[t], "taux_panne_pct": 100 * r["mean"], "pannes": int(r["sum"]), "cycles": int(r["count"])})
ecrire("taux_par_decile", pd.DataFrame(lignes))

# --- étape 2 : indicateurs croisés deux à deux (cases 10 x 10 par déciles ; cases à moins de 3 cycles ignorées)
out = []
for (c1, n1), (c2, n2) in [((S, "Vitesse"), (T, "Couple")), ((W, "Usure"), (T, "Couple"))]:
    q1 = pd.qcut(df[c1], 10, labels=False, duplicates="drop") + 1
    q2 = pd.qcut(df[c2], 10, labels=False, duplicates="drop") + 1
    g = df.groupby([q1, q2])["Machine failure"].agg(["mean", "sum", "count"]).reset_index()
    g.columns = ["tranche_x", "tranche_y", "taux", "pannes", "cycles"]
    g = g[g["cycles"] >= 3]
    g["croisement"] = f"{n1} x {n2}"; g["taux_panne_pct"] = 100 * g["taux"]
    out.append(g.drop(columns="taux"))
ecrire("taux_croises", pd.concat(out))
