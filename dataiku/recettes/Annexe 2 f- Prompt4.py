"""
Annexe 2 f- Prompt4 - Calcul de dénombrement- les 63 combinaisons d’indicateurs:
Entrée : ai4i2020      Sortie : combinaisons_63 (une ligne par combinaison : nb d'indicateurs, liste, précision moyenne, écart-type)
Protocole : forêt de 100 arbres, validation croisée à 5 plis sur les 10 000 lignes, graine 42 (mémoire, section 4.6).
Durée : 2 à 4 minutes.
"""
import itertools
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import dataiku
import pandas as pd

def lire(nom):
    df = dataiku.Dataset(nom).get_dataframe()
    df.columns = [c.strip() for c in df.columns]
    return df

def ecrire(nom, df):
    dataiku.Dataset(nom).write_with_schema(df)

df = lire("ai4i2020")
df["Type_num"] = df["Type"].map({"L": 0, "M": 1, "H": 2})
y = df["Machine failure"].to_numpy()
cols = {"Type": "Type_num", "T° air": "Air temperature [K]", "T° process": "Process temperature [K]",
        "Vitesse": "Rotational speed [rpm]", "Couple": "Torque [Nm]", "Usure": "Tool wear [min]"}
skf = StratifiedKFold(5, shuffle=True, random_state=42)
res = []
for k in range(1, 7):
    for c in itertools.combinations(cols, k):
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
        s = cross_val_score(rf, df[[cols[n] for n in c]], y, cv=skf, scoring="average_precision")
        res.append({"nb_indicateurs": k, "combinaison": " + ".join(c), "precision_moyenne": s.mean(), "ecart_type": s.std()})
ecrire("combinaisons_63", pd.DataFrame(res))
