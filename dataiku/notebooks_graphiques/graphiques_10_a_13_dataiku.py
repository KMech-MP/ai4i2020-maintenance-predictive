# %% [Cellule 1] Chargement, construction des variables et séparation entraînement / test
import dataiku
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, precision_recall_curve, average_precision_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

df = dataiku.Dataset("ai4i2020").get_dataframe()
df.columns = [c.strip() for c in df.columns]
A, P, S, T, W = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
                 "Torque [Nm]", "Tool wear [min]")
df["Temp_diff"] = df[P] - df[A]                   # écart de température
df["Power"] = df[T] * df[S] * 2 * np.pi / 60      # puissance mécanique (W)
df["WxT"] = df[W] * df[T]                         # usure x couple
y = df["Machine failure"]

BLUE, RED, GREEN = "#4C72B0", "#C44E52", "#55A868"
NOMS = {A: "Température air", P: "Température process", S: "Vitesse rotation", T: "Couple", W: "Usure outil",
        "Temp_diff": "Écart de température", "Power": "Puissance mécanique", "WxT": "Usure × couple"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})

num = [A, P, S, T, W, "Temp_diff", "Power", "WxT"]
X = df[["Type"] + num]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)   # 75 % / 25 %

# %% [Cellule 2] Entraînement des deux modèles et indicateurs (cette cellule prend quelques secondes)
def preparation():
    # variables numériques standardisées ; gamme (L, M, H) transformée en colonnes 0/1
    return ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(drop="first"), ["Type"])])

foret = Pipeline([("prep", preparation()),
                  ("clf", RandomForestClassifier(n_estimators=300, max_depth=10,
                          class_weight="balanced_subsample", random_state=42, n_jobs=-1))]).fit(Xtr, ytr)
logis = Pipeline([("prep", preparation()),
                  ("clf", LogisticRegression(class_weight="balanced", max_iter=1000,
                          random_state=42))]).fit(Xtr, ytr)

res = {}
for nom, m in [("Régression logistique", logis), ("Forêt aléatoire", foret)]:
    pred, proba = m.predict(Xte), m.predict_proba(Xte)[:, 1]
    res[nom] = (pred, proba)
    print(f"{nom:22s} précision {precision_score(yte, pred):.3f}  rappel {recall_score(yte, pred):.3f}  "
          f"F1 {f1_score(yte, pred):.3f}  AUC {roc_auc_score(yte, proba):.3f}  AP {average_precision_score(yte, proba):.3f}")
    print("   matrice de confusion [[VN, FP], [FN, VP]] :", confusion_matrix(yte, pred).tolist())

# %% [Cellule 3] Figure 10 : matrice de confusion de la forêt aléatoire
cm = confusion_matrix(yte, res["Forêt aléatoire"][0])
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.imshow(cm, cmap="Blues"); ax.grid(False)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Panne"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Panne"])
ax.set_xlabel("Prédiction du modèle"); ax.set_ylabel("Réalité")
ax.set_title("Matrice de confusion — Forêt aléatoire")
fig.tight_layout(); plt.show()

# %% [Cellule 4] Figure 11 : courbes ROC des deux modèles
fig, ax = plt.subplots(figsize=(6, 5.5))
for (nom, (pred, proba)), c in zip(res.items(), [BLUE, RED]):
    fpr, tpr, _ = roc_curve(yte, proba)
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{nom} (AUC = {roc_auc_score(yte, proba):.3f})".replace(".", ","))
ax.plot([0, 1], [0, 1], "--", color="grey")
ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs")
ax.set_title("Courbes ROC — comparaison des deux modèles"); ax.legend(loc="lower right")
fig.tight_layout(); plt.show()

# %% [Cellule 5] Figure 12 : courbes précision-rappel
fig, ax = plt.subplots(figsize=(6, 5.5))
for (nom, (pred, proba)), c in zip(res.items(), [BLUE, RED]):
    prec, rap, _ = precision_recall_curve(yte, proba)
    ax.plot(rap, prec, color=c, lw=2, label=nom)
ax.set_xlabel("Rappel (recall)"); ax.set_ylabel("Précision")
ax.set_title("Courbes précision-rappel"); ax.legend(loc="lower left")
fig.tight_layout(); plt.show()

# %% [Cellule 6] Figure 13 : importance des variables de la forêt aléatoire
clf = foret.named_steps["clf"]
cat = foret.named_steps["prep"].named_transformers_["cat"].categories_[0][1:]
noms = [NOMS[c] for c in num] + [f"Type_{c}" for c in cat]
imp = pd.Series(clf.feature_importances_, index=noms).sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(imp.index, imp.values, color=GREEN)
ax.set_xlabel("Importance relative"); ax.set_title("Importance des variables — Forêt aléatoire")
fig.tight_layout(); plt.show()
