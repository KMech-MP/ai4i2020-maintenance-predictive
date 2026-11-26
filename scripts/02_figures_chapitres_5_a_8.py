"""
Figures 5 à 13 du mémoire (exploration des données, chapitre 5, et évaluation, chapitre 8).

Reconstruit les graphiques et les chiffres de la forêt aléatoire et de la régression logistique sur le
jeu de test aléatoire (2 500 lignes, graine 42).

Les figures du mémoire (5 à 13) sont celles produites par ce script.

Usage : python 02_figures_chapitres_5_a_8.py [ai4i2020.csv] [dossier_de_sortie]
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, precision_recall_curve, average_precision_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

csv = sys.argv[1] if len(sys.argv) > 1 else "ai4i2020.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "figures_chapitres_5_a_8"
os.makedirs(out, exist_ok=True)

df = pd.read_csv(csv)
df.columns = [c.strip() for c in df.columns]
A, P, S, T, W = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
                 "Torque [Nm]", "Tool wear [min]")
df["Temp_diff"] = df[P] - df[A]
df["Power"] = df[T] * df[S] * 2 * np.pi / 60
df["WxT"] = df[W] * df[T]
y = df["Machine failure"]
BLUE, RED, GREEN = "#4C72B0", "#C44E52", "#55A868"
NOMS = {A: "Température air", P: "Température process", S: "Vitesse rotation", T: "Couple", W: "Usure outil",
        "Temp_diff": "Écart de température", "Power": "Puissance mécanique", "WxT": "Usure × couple"}

# ---- Figure 5 : répartition normal / panne
fig, ax = plt.subplots(figsize=(6, 4.5))
n = y.value_counts().sort_index()
ax.bar(["Fonctionnement normal", "Panne"], n.values, color=[BLUE, RED])
for i, v in enumerate(n.values):
    ax.text(i, v, f"{v}\n({v / len(y) * 100:.1f} %)".replace(".", ","), ha="center", va="bottom")
ax.set_ylabel("Nombre d'observations"); ax.set_ylim(0, 11500)
ax.set_title("Répartition des observations : panne ou non")
fig.tight_layout(); fig.savefig(f"{out}/fig05_repartition.png", dpi=150); plt.close()

# ---- Figure 6 : modes de panne
modes = [("TWF", "Usure outil\n(TWF)"), ("HDF", "Dissipation\nthermique (HDF)"), ("PWF", "Puissance\n(PWF)"),
         ("OSF", "Surcharge\n(OSF)"), ("RNF", "Aléatoire\n(RNF)")]
cnt = sorted([(df.loc[df["Machine failure"] == 1, c].sum(), lab) for c, lab in modes], reverse=True)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.bar([l for _, l in cnt], [v for v, _ in cnt], color=GREEN)
for i, (v, _) in enumerate(cnt):
    ax.text(i, v + 1, str(int(v)), ha="center")
ax.set_ylabel("Nombre de pannes concernées")
ax.set_title("Répartition des pannes réelles par mode de défaillance")
fig.tight_layout(); fig.savefig(f"{out}/fig06_modes_de_panne.png", dpi=150); plt.close()

# ---- Figure 7 : distributions selon l'état
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, c in zip(axes.flatten(), [A, P, S, T, W]):
    ax.boxplot([df.loc[y == 0, c], df.loc[y == 1, c]], tick_labels=["Normal", "Panne"], patch_artist=True,
               boxprops=dict(facecolor=BLUE), medianprops=dict(color="black"))
    ax.set_title(NOMS[c], fontsize=10)
for ax in axes.flatten()[:5]:
    for k, b in enumerate(ax.findobj(matplotlib.patches.PathPatch)[:2]):
        b.set_facecolor(BLUE if k == 0 else RED)
axes.flatten()[5].axis("off")
fig.suptitle("Distribution des variables de mesure selon l'état de la machine")
fig.tight_layout(); fig.savefig(f"{out}/fig07_distributions.png", dpi=150); plt.close()

# ---- Figure 8 : corrélations
cols = [A, P, S, T, W, "Machine failure"]
cm_ = df[cols].corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm_, cmap="RdBu_r", vmin=-1, vmax=1)
lab = [NOMS.get(c, c) for c in cols]
ax.set_xticks(range(6)); ax.set_xticklabels(lab, rotation=90); ax.set_yticks(range(6)); ax.set_yticklabels(lab)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cm_.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(cm_.iloc[i, j]) > 0.6 else "black")
ax.grid(False)
fig.colorbar(im, label="Corrélation"); ax.set_title("Matrice de corrélation entre variables numériques")
fig.tight_layout(); fig.savefig(f"{out}/fig08_correlations.png", dpi=150); plt.close()

# ---- Figure 9 : taux de panne par gamme
rt = df.groupby("Type")["Machine failure"].mean().reindex(["L", "M", "H"]) * 100
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.bar(["L (bas de gamme)", "M (milieu de gamme)", "H (haut de gamme)"], rt.values, color=BLUE)
for i, v in enumerate(rt.values):
    ax.text(i, v, f"{v:.2f} %".replace(".", ","), ha="center", va="bottom")
ax.set_ylabel("Taux de panne (%)"); ax.set_title("Taux de panne selon la gamme de produit")
fig.tight_layout(); fig.savefig(f"{out}/fig09_taux_par_gamme.png", dpi=150); plt.close()

# ---- Modèles (mêmes variables que le modèle des chapitres 6 à 8)
num = [A, P, S, T, W, "Temp_diff", "Power", "WxT"]
X = df[["Type"] + num]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

def prep():
    return ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(drop="first"), ["Type"])])

rf = Pipeline([("prep", prep()), ("clf", RandomForestClassifier(n_estimators=300, max_depth=10,
               class_weight="balanced_subsample", random_state=42, n_jobs=-1))]).fit(Xtr, ytr)
lr = Pipeline([("prep", prep()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000,
               random_state=42))]).fit(Xtr, ytr)
res = {}
for nom, m in [("Régression logistique", lr), ("Forêt aléatoire", rf)]:
    pr, pb = m.predict(Xte), m.predict_proba(Xte)[:, 1]
    res[nom] = (pr, pb)
    print(f"{nom:24s} précision {precision_score(yte, pr):.3f}  rappel {recall_score(yte, pr):.3f}  "
          f"F1 {f1_score(yte, pr):.3f}  AUC ROC {roc_auc_score(yte, pb):.3f}  AP {average_precision_score(yte, pb):.3f}")
    print("  matrice de confusion [[VN, FP], [FN, VP]] :", confusion_matrix(yte, pr).tolist())

# ---- Figure 10 : matrice de confusion de la forêt
cmx = confusion_matrix(yte, res["Forêt aléatoire"][0])
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.imshow(cmx, cmap="Blues"); ax.grid(False)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cmx[i, j]), ha="center", va="center", fontsize=16,
                color="white" if cmx[i, j] > cmx.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Panne"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Panne"])
ax.set_xlabel("Prédiction du modèle"); ax.set_ylabel("Réalité"); ax.set_title("Matrice de confusion — Forêt aléatoire")
fig.tight_layout(); fig.savefig(f"{out}/fig10_matrice_confusion.png", dpi=150); plt.close()

# ---- Figure 11 : ROC
fig, ax = plt.subplots(figsize=(6, 5.5))
for (nom, (pr, pb)), c in zip(res.items(), [BLUE, RED]):
    fpr, tpr, _ = roc_curve(yte, pb)
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{nom} (AUC = {roc_auc_score(yte, pb):.3f})".replace(".", ","))
ax.plot([0, 1], [0, 1], "--", color="grey")
ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs")
ax.set_title("Courbes ROC — comparaison des deux modèles"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(f"{out}/fig11_roc.png", dpi=150); plt.close()

# ---- Figure 12 : précision-rappel
fig, ax = plt.subplots(figsize=(6, 5.5))
for (nom, (pr, pb)), c in zip(res.items(), [BLUE, RED]):
    p_, r_, _ = precision_recall_curve(yte, pb)
    ax.plot(r_, p_, color=c, lw=2, label=nom)
ax.set_xlabel("Rappel (recall)"); ax.set_ylabel("Précision")
ax.set_title("Courbes précision-rappel"); ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(f"{out}/fig12_precision_rappel.png", dpi=150); plt.close()

# ---- Figure 13 : importance des variables
clf = rf.named_steps["clf"]
noms = [NOMS[c] for c in num] + [f"Type_{c}" for c in rf.named_steps["prep"].named_transformers_["cat"].categories_[0][1:]]
imp = pd.Series(clf.feature_importances_, index=noms).sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(imp.index, imp.values, color=GREEN)
ax.set_xlabel("Importance relative"); ax.set_title("Importance des variables — Forêt aléatoire")
fig.tight_layout(); fig.savefig(f"{out}/fig13_importance.png", dpi=150); plt.close()
print("\nFigures écrites dans", out)
