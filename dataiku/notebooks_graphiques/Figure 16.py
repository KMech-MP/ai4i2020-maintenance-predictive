# Figure 16 - Taux de panne selon chaque indicateur, par tranche de 10 % des valeurs
import dataiku
import pandas as pd
import matplotlib.pyplot as plt

df = dataiku.Dataset("ai4i2020").get_dataframe()

def fr(x):                       # 8.0 -> "8,0"
    return f"{x:.1f}".replace(".", ",")

BLUE, RED, GREY = "#4C72B0", "#C44E52", "#8A8F98"
taux_moyen = df["Machine failure"].mean() * 100

indicateurs = [("Température air (K)", "Air temperature [K]"),
               ("Température process (K)", "Process temperature [K]"),
               ("Vitesse de rotation (tr/min)", "Rotational speed [rpm]"),
               ("Couple (Nm)", "Torque [Nm]"),
               ("Usure de l'outil (min)", "Tool wear [min]")]

fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.6), sharey=True)
axes = axes.flatten()
plafond = 0

for ax, (titre, col) in zip(axes[:5], indicateurs):
    tranche = pd.qcut(df[col], 10, labels=False, duplicates="drop")   # 10 tranches de même effectif
    taux = df.groupby(tranche)["Machine failure"].mean() * 100        # taux de panne par tranche
    plafond = max(plafond, taux.max())
    couleurs = [RED if v == taux.max() else BLUE for v in taux.values]  # tranche la plus à risque en rouge
    ax.bar(range(1, len(taux) + 1), taux.values, color=couleurs, width=0.72)
    ax.axhline(taux_moyen, color=GREY, ls="--", lw=1)
    ax.set_title(titre, fontsize=9.5, loc="left")
    ax.set_xticks([1, 5, 10])
    ax.annotate(fr(taux.max()) + " %", (taux.values.argmax() + 1, taux.max()),
                ha="center", va="bottom", fontsize=8.5, xytext=(0, 2), textcoords="offset points")

# Dernier panneau : la gamme de produit (L, M, H) n'a pas besoin de tranches
ax = axes[5]
par_gamme = df.groupby("Type")["Machine failure"].mean().reindex(["L", "M", "H"]) * 100
ax.bar(range(3), par_gamme.values, color=BLUE, width=0.55)
ax.axhline(taux_moyen, color=GREY, ls="--", lw=1)
ax.set_xticks(range(3)); ax.set_xticklabels(["L", "M", "H"])
ax.set_title("Gamme du produit", fontsize=9.5, loc="left")
for i, v in enumerate(par_gamme.values):
    ax.annotate(fr(v) + " %", (i, v), ha="center", va="bottom", fontsize=8.5,
                xytext=(0, 3), textcoords="offset points",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

for ax in axes:
    ax.set_ylim(0, plafond * 1.25)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Taux de panne (%)")
axes[3].set_ylabel("Taux de panne (%)")
axes[0].text(0.55, taux_moyen + plafond * 0.03, f"moyenne {fr(taux_moyen)} %",
             ha="left", va="bottom", fontsize=8, color=GREY)
fig.supxlabel("Tranche de valeurs (10 tranches de même effectif ; 1 = valeurs les plus basses, 10 = les plus élevées)", fontsize=9)
plt.tight_layout()
plt.show()
