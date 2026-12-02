# Figure 17 -Taux de panne selon DEUX indicateurs croisés (cartes de chaleur)
import dataiku
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = dataiku.Dataset("ai4i2020").get_dataframe()

V, C, U = "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
panne = df["Machine failure"] == 1
INK = "#262626"

def carte(x, y, bords_x, bords_y, mini=10):
    """Taux de panne (%) dans chaque case ; case grisée si moins de 'mini' lignes."""
    n, xe, ye = np.histogram2d(df[x], df[y], bins=[bords_x, bords_y])          # lignes par case
    p, _, _ = np.histogram2d(df.loc[panne, x], df.loc[panne, y], bins=[xe, ye])  # pannes par case
    taux = np.where(n >= mini, p / np.maximum(n, 1) * 100, np.nan)
    return taux.T, xe, ye

palette = plt.get_cmap("Blues").copy()
palette.set_bad("#F3F4F6")                       # cases trop peu peuplées

fig, (g1, g2) = plt.subplots(1, 2, figsize=(9, 4.4))

# Gauche : vitesse x couple, avec les seuils de puissance (couple = puissance / vitesse angulaire)
t1, xe, ye = carte(V, C, np.linspace(1150, 2900, 22), np.linspace(3, 77, 22))
g1.pcolormesh(xe, ye, np.ma.masked_invalid(t1), cmap=palette, vmin=0, vmax=100)
vit = np.linspace(1150, 2900, 200)
for watts in (3500, 9000):
    couple = watts / (vit * 2 * np.pi / 60)
    ok = (couple > 3) & (couple < 77)
    g1.plot(vit[ok], couple[ok], color=INK, ls="--", lw=1)
g1.text(2850, 14.5, "3 500 W", fontsize=8.5, ha="right")
g1.text(2250, 41.5, "9 000 W", fontsize=8.5, ha="left")
g1.set_xlabel("Vitesse de rotation (tr/min)"); g1.set_ylabel("Couple (Nm)")
g1.set_title("Vitesse × couple", loc="left", fontsize=10)
g1.set_xlim(1150, 2900); g1.set_ylim(3, 77)

# Droite : usure x couple, avec les seuils de surcharge (couple = seuil / usure)
t2, xe2, ye2 = carte(U, C, np.linspace(0, 255, 22), np.linspace(3, 77, 22))
im = g2.pcolormesh(xe2, ye2, np.ma.masked_invalid(t2), cmap=palette, vmin=0, vmax=100)
usure = np.linspace(40, 253, 200)
for seuil in (11000, 12000, 13000):
    couple = seuil / usure
    ok = (couple > 3) & (couple < 77)
    g2.plot(usure[ok], couple[ok], color=INK, ls="--", lw=1)
g2.text(8, 5, "Courbes en pointillé : seuils de surcharge\n(de gauche à droite : L 11 000, M 12 000, H 13 000)",
        fontsize=8, ha="left", va="bottom")
g2.set_xlabel("Usure de l'outil (min)"); g2.set_ylabel("Couple (Nm)")
g2.set_title("Usure × couple", loc="left", fontsize=10)
g2.set_xlim(0, 255); g2.set_ylim(3, 77)

for ax in (g1, g2):
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
fig.colorbar(im, ax=[g1, g2], fraction=0.025, pad=0.02).set_label("Taux de panne dans la case (%)")
plt.show()
