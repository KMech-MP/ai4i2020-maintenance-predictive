# %% [Cellule 1] Chargement du jeu de données et réglages communs
import dataiku
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = dataiku.Dataset("ai4i2020").get_dataframe()
df.columns = [c.strip() for c in df.columns]
A, P, S, T, W = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
                 "Torque [Nm]", "Tool wear [min]")
y = df["Machine failure"]
BLUE, RED, GREEN = "#4C72B0", "#C44E52", "#55A868"
NOMS = {A: "Température air", P: "Température process", S: "Vitesse rotation", T: "Couple", W: "Usure outil"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})
print(len(df), "lignes,", int(y.sum()), "pannes")

# %% [Cellule 2] Figure 19 : répartition normal / panne
fig, ax = plt.subplots(figsize=(6, 4.5))
n = y.value_counts().sort_index()                      # nombre de lignes avec 0 puis 1
ax.bar(["Fonctionnement normal", "Panne"], n.values, color=[BLUE, RED])
for i, v in enumerate(n.values):
    ax.text(i, v, f"{v}\n({v / len(y) * 100:.1f} %)".replace(".", ","), ha="center", va="bottom")
ax.set_ylabel("Nombre d'observations"); ax.set_ylim(0, 11500)
ax.set_title("Répartition des observations : panne ou non")
fig.tight_layout(); plt.show()

# %% [Cellule 3] Figure 20 : modes de panne
modes = [("TWF", "Usure outil\n(TWF)"), ("HDF", "Dissipation\nthermique (HDF)"), ("PWF", "Puissance\n(PWF)"),
         ("OSF", "Surcharge\n(OSF)"), ("RNF", "Aléatoire\n(RNF)")]
cnt = sorted([(df.loc[df["Machine failure"] == 1, c].sum(), lab) for c, lab in modes], reverse=True)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.bar([l for _, l in cnt], [v for v, _ in cnt], color=GREEN)
for i, (v, _) in enumerate(cnt):
    ax.text(i, v + 1, str(int(v)), ha="center")
ax.set_ylabel("Nombre de pannes concernées")
ax.set_title("Répartition des pannes réelles par mode de défaillance")
fig.tight_layout(); plt.show()

# %% [Cellule 4] Figure 21 : distribution de chaque mesure selon l'état (boîtes à moustaches)
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, c in zip(axes.flatten(), [A, P, S, T, W]):
    bp = ax.boxplot([df.loc[y == 0, c], df.loc[y == 1, c]], patch_artist=True,
                    medianprops=dict(color="black"))
    ax.set_xticklabels(["Normal", "Panne"])
    bp["boxes"][0].set_facecolor(BLUE); bp["boxes"][1].set_facecolor(RED)
    ax.set_title(NOMS[c], fontsize=10)
axes.flatten()[5].axis("off")
fig.suptitle("Distribution des variables de mesure selon l'état de la machine")
fig.tight_layout(); plt.show()

# %% [Cellule 5] Figure 22 : matrice de corrélation
cols = [A, P, S, T, W, "Machine failure"]
corr = df[cols].corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
lab = [NOMS.get(c, c) for c in cols]
ax.set_xticks(range(6)); ax.set_xticklabels(lab, rotation=90)
ax.set_yticks(range(6)); ax.set_yticklabels(lab)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
ax.grid(False)
fig.colorbar(im, label="Corrélation"); ax.set_title("Matrice de corrélation entre variables numériques")
fig.tight_layout(); plt.show()

# %% [Cellule 6] Figure 23 du dossier : taux de panne selon la gamme de produit
taux = df.groupby("Type")["Machine failure"].mean().reindex(["L", "M", "H"]) * 100
couleurs = ["#8172B3", "#CCB974", "#64B5CD"]          # violet, sable, bleu clair (une couleur par gamme)
fig, ax = plt.subplots(figsize=(6, 4.5), dpi=120)
ax.bar(["L (bas de gamme)", "M (milieu de gamme)", "H (haut de gamme)"], taux.values, color=couleurs, width=0.8)
for i, v in enumerate(taux.values):                      # valeur au-dessus de chaque barre
    ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom")
ax.set_ylabel("Taux de panne (%)")
ax.set_title("Taux de panne selon la gamme de produit", fontsize=13)
ax.grid(True, color="#CCCCCC", lw=1)                     # quadrillage gris clair
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_color("#CCCCCC")
fig.tight_layout(); plt.show()
