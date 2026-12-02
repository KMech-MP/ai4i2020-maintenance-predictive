# Figure 18- Capacité à repérer les pannes selon le nombre d'indicateurs fournis (63 combinaisons)
# Lit le jeu "combinaisons_63" produit par la recette Python n° 2.
import dataiku
import numpy as np
import matplotlib.pyplot as plt

df = dataiku.Dataset("combinaisons_63").get_dataframe()
BLUE, RED, INK = "#4C72B0", "#C44E52", "#262626"

def fr(x):
    return f"{x:.2f}".replace(".", ",")

fig, ax = plt.subplots(figsize=(7, 4.2))
hasard = np.random.RandomState(0)                  # petit décalage horizontal pour que les points ne se superposent pas

for k in range(1, 7):
    v = df.loc[df["nb_indicateurs"] == k, "precision_moyenne"]
    ax.scatter(k + hasard.uniform(-0.12, 0.12, len(v)), v, s=22, color=BLUE, alpha=0.35, edgecolor="none")

meilleure = df.groupby("nb_indicateurs")["precision_moyenne"].max()      # meilleure combinaison pour chaque taille
ax.plot(meilleure.index, meilleure.values, color=RED, lw=2, marker="o", ms=7,
        markeredgecolor="white", markeredgewidth=1.2, zorder=3)
for k, b in meilleure.items():
    ax.annotate(fr(b), (k, b), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)

ax.set_xticks(range(1, 7))
ax.set_xlabel("Nombre d'indicateurs fournis au modèle")
ax.set_ylabel("Capacité à repérer les pannes\n(précision moyenne, validation croisée)")
ax.set_ylim(0, 1)
ax.plot([], [], color=RED, marker="o", label="Meilleure combinaison")
ax.scatter([], [], color=BLUE, alpha=0.5, s=22, label="Autres combinaisons")
ax.legend(loc="lower right", frameon=False)
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
