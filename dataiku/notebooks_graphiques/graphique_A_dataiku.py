# Graphique "usure de l'outil et températures" (figure A du mémoire)
import dataiku
import pandas as pd
import matplotlib.pyplot as plt

df = dataiku.Dataset("ai4i2020").get_dataframe()

A, P, W = "Air temperature [K]", "Process temperature [K]", "Tool wear [min]"
BLUE, RED, GREEN, INK = "#4C72B0", "#C44E52", "#55A868", "#262626"

n = 1500
sub = df.sort_values("UDI").iloc[:n]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1]})

# Haut : usure de l'outil + pannes
a1.plot(sub["UDI"], sub[W], color=BLUE, lw=1.4, label="Usure cumulée de l'outil")
f = sub[sub["Machine failure"] == 1]
a1.scatter(f["UDI"], f[W], s=26, color=RED, zorder=3, edgecolor="white",
           linewidth=0.8, label="Panne")
a1.set_ylabel("Usure de l'outil (min)")
a1.set_title("Usure de l'outil : elle monte à chaque cycle puis retombe à zéro au remplacement",
             loc="left", fontsize=10.5)
a1.legend(loc="upper left", frameon=False, ncol=2)
a1.set_ylim(0, 290)

# Bas : températures
a2.plot(sub["UDI"], sub[A], color=BLUE, lw=1.4, label="Température de l'air")
a2.plot(sub["UDI"], sub[P], color=GREEN, lw=1.4, label="Température du procédé")
a2.legend(loc="center left", frameon=False, ncol=2, bbox_to_anchor=(0.0, 0.52))
a2.set_xticks(range(0, 1501, 250))
a2.set_ylabel("Température (K)")
a2.set_title("Températures : elles dérivent lentement d'un cycle au suivant",
             loc="left", fontsize=10.5)
a2.set_xlabel("Numéro de cycle (UDI)")
a2.set_xlim(0, n * 1.02)
for ax in (a1, a2):
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
