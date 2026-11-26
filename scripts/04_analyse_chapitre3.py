"""
Chapitre 3 du mémoire : analyse personnelle du jeu de données.

Ce script refait, dans l'ordre : la lecture séquentielle des lignes (remplacements d'outil,
autocorrélations), la vérification des règles de panne, le taux de panne de chaque indicateur seul,
la recherche exhaustive des 63 combinaisons d'indicateurs, la robustesse du modèle final
(validation croisée et découpage selon l'ordre des lignes), puis les figures 1 à 4.

Protocole des 63 combinaisons : validation croisée à 5 plis sur les 10 000 lignes,
forêt de 100 arbres, sans standardisation ; elles complètent l'analyse sans servir à choisir la
forêt ni ses réglages (voir mémoire, section 4.6).

Usage : python 04_analyse_chapitre3.py [ai4i2020.csv] [dossier_de_sortie]
Durée : environ 2 à 4 minutes.
"""
import sys, json, time, itertools, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

csv = sys.argv[1] if len(sys.argv) > 1 else "ai4i2020.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "resultats_chapitre3"
os.makedirs(out, exist_ok=True)
df = pd.read_csv(csv)
df.columns = [c.strip() for c in df.columns]

A, P, S, T, W = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
                 "Torque [Nm]", "Tool wear [min]")
df["Temp_diff"] = df[P] - df[A]
df["Power"] = df[T] * df[S] * 2 * np.pi / 60
df["WxT"] = df[W] * df[T]
df["Type_num"] = df["Type"].map({"L": 0, "M": 1, "H": 2})
y = df["Machine failure"].to_numpy()
res = {"n": int(len(df)), "n_fail": int(y.sum()), "base_rate": float(y.mean())}

BLUE, RED, ORANGE, GREY, INK = "#4C72B0", "#C44E52", "#55A868", "#8A8F98", "#262626"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#9CA3AF", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E5E7EB", "grid.linewidth": 0.8, "axes.axisbelow": True,
})

def fr(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")

# ------------------------------------------------------------------ 1. structure séquentielle
tw = df[W].to_numpy()
d = np.diff(tw)
resets = np.where(d < 0)[0]
cur_type = df["Type"].iloc[:-1].to_numpy()
steps = pd.DataFrame({"pas": d, "type_ligne": cur_type})
steps = steps[steps["pas"] > 0]
res["wear_step_by_current_type"] = steps.groupby("type_ligne")["pas"].agg(["mean", "median", "count"]).round(2).to_dict()
res["n_tool_cycles"] = int(len(resets) + 1)
res["n_resets"] = int(len(resets))
res["resets_with_failure_before"] = int(y[resets].sum())
res["resets_with_TWF_before"] = int(df["TWF"].to_numpy()[resets].sum())
res["TWF_total"] = int(df["TWF"].sum())
res["wear_at_reset_quantiles"] = {k: float(v) for k, v in pd.Series(tw[resets]).describe().round(1).items()}
res["RNF_flags_total"] = int(df["RNF"].sum())
res["RNF_flags_with_failure"] = int(df.loc[df["Machine failure"] == 1, "RNF"].sum())
modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]
res["fail_without_mode"] = int(((df[modes].sum(axis=1) == 0) & (df["Machine failure"] == 1)).sum())
res["mode_without_fail"] = int(((df[modes].sum(axis=1) > 0) & (df["Machine failure"] == 0)).sum())
res["multi_mode_failures"] = int(((df[modes].sum(axis=1) > 1) & (df["Machine failure"] == 1)).sum())
res["corr_air_process"] = float(df[A].corr(df[P]))
res["corr_speed_torque"] = float(df[S].corr(df[T]))
res["autocorr_lag1"] = {c: float(df[c].autocorr(1)) for c in [A, P, S, T]}
res["power_describe"] = {k: float(v) for k, v in df["Power"].describe().round(0).items()}
res["type_share"] = {k: float(v) for k, v in df["Type"].value_counts(normalize=True).round(3).items()}
res["type_fail_rate"] = {k: float(v) for k, v in df.groupby("Type")["Machine failure"].mean().round(4).items()}

# ------------------------------------------------------------------ 2. vérification des règles
thr = df["Type"].map({"L": 11000, "M": 12000, "H": 13000})
rules = {
    "HDF": (df["Temp_diff"] < 8.6) & (df[S] < 1380),
    "PWF": (df["Power"] < 3500) | (df["Power"] > 9000),
    "OSF": df["WxT"] > thr,
    "TWF": df[W].between(200, 240),
}
rr = {}
for k, m in rules.items():
    m = m.to_numpy()
    rr[k] = {"n_lignes": int(m.sum()), "n_pannes": int(y[m].sum()),
             "taux_panne": float(y[m].mean()), "couverture": float(y[m].sum() / y.sum()),
             "accord_flag": float((m == df[k].to_numpy().astype(bool)).mean())}
u3 = (rules["HDF"] | rules["PWF"] | rules["OSF"]).to_numpy()
u4 = u3 | rules["TWF"].to_numpy()
rr["union_HDF_PWF_OSF"] = {"n_lignes": int(u3.sum()), "taux_panne": float(y[u3].mean()), "couverture": float(y[u3].sum() / y.sum())}
rr["union_4_regles"] = {"n_lignes": int(u4.sum()), "taux_panne": float(y[u4].mean()), "couverture": float(y[u4].sum() / y.sum())}
res["rules"] = rr

# ------------------------------------------------------------------ 3. chaque indicateur seul
feats = {"Température air": A, "Température process": P, "Vitesse de rotation": S, "Couple": T,
         "Usure de l'outil": W, "Écart de température": "Temp_diff", "Puissance": "Power", "Usure × couple": "WxT"}
single = {}
for nom, c in feats.items():
    x = df[c].to_numpy()
    auc = roc_auc_score(y, x)
    sgn = 1 if auc >= 0.5 else -1
    sc = sgn * x
    ap = average_precision_score(y, sc)
    p, r, _ = precision_recall_curve(y, sc)
    f1 = np.max(2 * p * r / np.maximum(p + r, 1e-9))
    q = pd.qcut(df[c], 20, duplicates="drop")
    rate = df.groupby(q, observed=True)["Machine failure"].mean()
    single[nom] = {"auc": float(max(auc, 1 - auc)), "sens": "↑" if sgn == 1 else "↓", "ap": float(ap),
                   "best_f1": float(f1), "max_rate_20bins": float(rate.max()),
                   "max_rate_bin": str(rate.idxmax())}
res["single"] = single

# ------------------------------------------------------------------ 4. recherche exhaustive des sous-ensembles
cols = {"Type": "Type_num", "T° air": A, "T° process": P, "Vitesse": S, "Couple": T, "Usure": W}
names = list(cols)
skf = StratifiedKFold(5, shuffle=True, random_state=42)

def rf(n=100):
    return RandomForestClassifier(n_estimators=n, max_depth=10, class_weight="balanced_subsample",
                                  random_state=42, n_jobs=-1)

t0 = time.time()
subset_scores = {}
for k in range(1, len(names) + 1):
    for comb in itertools.combinations(names, k):
        X = df[[cols[n] for n in comb]]
        s = cross_val_score(rf(), X, y, cv=skf, scoring="average_precision")
        subset_scores[comb] = (float(s.mean()), float(s.std()))
print("recherche exhaustive :", round(time.time() - t0, 1), "s,", len(subset_scores), "sous-ensembles", flush=True)
res["subsets_top"] = {}
for k in range(1, 7):
    lst = sorted([(c, v) for c, v in subset_scores.items() if len(c) == k], key=lambda t: -t[1][0])
    res["subsets_top"][k] = [{"indicateurs": list(c), "ap": v[0], "std": v[1]} for c, v in lst[:5]]
full = subset_scores[tuple(names)][0]
res["full6_ap"] = full
res["drop_one"] = {n: {"ap_sans": subset_scores[tuple(m for m in names if m != n)][0],
                       "perte": full - subset_scores[tuple(m for m in names if m != n)][0]} for n in names}
res["all_singles"] = {c[0]: v[0] for c, v in subset_scores.items() if len(c) == 1}

# ajout des indicateurs construits
derived_cols = [cols[n] for n in names] + ["Temp_diff", "Power"]
res["raw6_plus_derived_ap"] = float(cross_val_score(rf(), df[derived_cols], y, cv=skf, scoring="average_precision").mean())
res["minimal_physical_ap"] = float(cross_val_score(rf(), df[[S, T, W, "Temp_diff", "Type_num"]], y, cv=skf, scoring="average_precision").mean())

# ------------------------------------------------------------------ 5. robustesse du modèle final
num = [A, P, S, T, W, "Temp_diff", "Power", "WxT"]
prep = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(drop="first"), ["Type"])])
def final_model():
    return Pipeline([("prep", prep), ("clf", RandomForestClassifier(n_estimators=300, max_depth=10,
                     class_weight="balanced_subsample", random_state=42, n_jobs=-1))])
Xf = df[["Type"] + num]
cv = cross_validate(final_model(), Xf, y, cv=skf, scoring={"precision": "precision", "recall": "recall",
                    "f1": "f1", "ap": "average_precision"})
res["cv_final"] = {k.replace("test_", ""): [float(v.mean()), float(v.std())] for k, v in cv.items() if k.startswith("test_")}
cut = 7500
m = final_model().fit(Xf.iloc[:cut], y[:cut])
pr = m.predict(Xf.iloc[cut:])
pb = m.predict_proba(Xf.iloc[cut:])[:, 1]
res["ordre_des_lignes"] = {"n_test": int(len(pr)), "n_fail_test": int(y[cut:].sum()),
                 "precision": float(precision_score(y[cut:], pr)), "recall": float(recall_score(y[cut:], pr)),
                 "f1": float(f1_score(y[cut:], pr)), "ap": float(average_precision_score(y[cut:], pb)),
                 "cm": confusion_matrix(y[cut:], pr).tolist()}
mo = df.iloc[cut:]
res["ordre_des_lignes"]["par_mode"] = {c: [int(mo[c].sum()), int(((pr == 1) & (mo[c].to_numpy() == 1)).sum())] for c in modes}
# détection par mode de panne en validation croisée (prédictions hors-pli, seuil 0,5)
from sklearn.model_selection import cross_val_predict
pcv = cross_val_predict(final_model(), Xf, y, cv=skf)
res["detection_par_mode_cv"] = {c: [int(df[c].sum()), int(((pcv == 1) & (df[c].to_numpy() == 1)).sum())] for c in modes}
res["detection_par_mode_cv"]["aucun"] = [int(res["fail_without_mode"]), int(((pcv == 1) & (df[modes].sum(axis=1).to_numpy() == 0) & (y == 1)).sum())]

# ------------------------------------------------------------------ 6. figures
# A. lecture opérationnelle
n = 1500
sub = df.iloc[:n]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
a1.plot(sub["UDI"], sub[W], color=BLUE, lw=1.4, label="Usure cumulée de l'outil")
f = sub[sub["Machine failure"] == 1]
a1.scatter(f["UDI"], f[W], s=26, color=RED, zorder=3, edgecolor="white", linewidth=0.8, label="Panne")
a1.set_ylabel("Usure de l'outil (min)")
a1.set_title("Usure de l'outil : elle monte à chaque cycle puis retombe à zéro au remplacement", loc="left", fontsize=10.5)
a1.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 0.995))
a1.set_ylim(0, 290)
a2.plot(sub["UDI"], sub[A], color=BLUE, lw=1.4)
a2.plot(sub["UDI"], sub[P], color=ORANGE, lw=1.4)
a2.text(n * 1.01, sub[A].iloc[-1], "Air", color=INK, va="center", fontsize=9)
a2.text(n * 1.01, sub[P].iloc[-1], "Process", color=INK, va="center", fontsize=9)
a2.plot([], [], color=BLUE, label="Température de l'air"); a2.plot([], [], color=ORANGE, label="Température du procédé")
a2.legend(loc="center left", frameon=False, ncol=2, bbox_to_anchor=(0.0, 0.52))
a2.set_xticks(range(0, 1501, 250))
a2.set_ylabel("Température (K)")
a2.set_title("Températures : elles dérivent lentement d'un cycle au suivant", loc="left", fontsize=10.5)
a2.set_xlabel("Numéro de cycle (UDI)")
a2.set_xlim(0, n * 1.08)
plt.tight_layout()
plt.savefig(f"{out}/fig_A_lecture_operationnelle.png", dpi=150)
plt.close()

# B. chaque indicateur seul : taux de panne par tranche
raw = [("Température air (K)", A), ("Température process (K)", P), ("Vitesse de rotation (tr/min)", S),
       ("Couple (Nm)", T), ("Usure de l'outil (min)", W)]
fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.6), sharey=True)
axes = axes.flatten()
gmax = 0
for ax, (lab, c) in zip(axes[:5], raw):
    q = pd.qcut(df[c], 10, labels=False, duplicates="drop")
    r = df.groupby(q)["Machine failure"].mean() * 100
    gmax = max(gmax, r.max())
    cols_b = [RED if v == r.max() else BLUE for v in r.values]
    ax.bar(range(1, len(r) + 1), r.values, color=cols_b, width=0.72)
    ax.axhline(y.mean() * 100, color=GREY, ls="--", lw=1)
    ax.set_title(lab, fontsize=9.5, loc="left")
    ax.set_xticks([1, 5, 10])
    ax.set_xticklabels(["1", "5", "10"])
    ax.annotate(fr(r.max()) + " %", (r.values.argmax() + 1, r.max()), ha="center", va="bottom", fontsize=8.5,
                xytext=(0, 2), textcoords="offset points")
ax = axes[5]
rt = df.groupby("Type")["Machine failure"].mean().reindex(["L", "M", "H"]) * 100
ax.bar(range(3), rt.values, color=BLUE, width=0.55)
ax.axhline(y.mean() * 100, color=GREY, ls="--", lw=1)
ax.set_xticks(range(3)); ax.set_xticklabels(["L", "M", "H"])
ax.set_title("Gamme du produit", fontsize=9.5, loc="left")
for i, v in enumerate(rt.values):
    ax.annotate(fr(v) + " %", (i, v), ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points", bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
axes[0].set_ylabel("Taux de panne (%)")
axes[3].set_ylabel("Taux de panne (%)")
for ax in axes:
    ax.set_ylim(0, gmax * 1.25)
axes[0].text(0.55, y.mean() * 100 + gmax * 0.03, f"moyenne {fr(y.mean() * 100)} %", ha="left", va="bottom", fontsize=8, color=GREY)
fig.supxlabel("Tranche de valeurs (10 tranches de même effectif ; 1 = valeurs les plus basses, 10 = les plus élevées)", fontsize=9)
plt.tight_layout()
plt.savefig(f"{out}/fig_B_indicateur_seul.png", dpi=150)
plt.close()

# C. combinaisons à deux indicateurs
def grid(xc, yc, xb, yb, minn=10):
    H, xe, ye = np.histogram2d(df[xc], df[yc], bins=[xb, yb])
    F, _, _ = np.histogram2d(df.loc[df["Machine failure"] == 1, xc], df.loc[df["Machine failure"] == 1, yc], bins=[xe, ye])
    Rr = np.where(H >= minn, F / np.maximum(H, 1) * 100, np.nan)
    return Rr.T, xe, ye
cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("#F3F4F6")
fig, (c1, c2) = plt.subplots(1, 2, figsize=(9, 4.4))
R1, xe, ye = grid(S, T, np.linspace(1150, 2900, 22), np.linspace(3, 77, 22))
im = c1.pcolormesh(xe, ye, np.ma.masked_invalid(R1), cmap=cmap, vmin=0, vmax=100)
nn = np.linspace(1150, 2900, 200)
for pw, lab in [(3500, "3 500 W"), (9000, "9 000 W")]:
    tq = pw / (nn * 2 * np.pi / 60)
    ok = (tq > 3) & (tq < 77)
    c1.plot(nn[ok], tq[ok], color=INK, ls="--", lw=1)
c1.text(2850, 14.5, "3 500 W", fontsize=8.5, ha="right")
c1.text(2250, 41.5, "9 000 W", fontsize=8.5, ha="left")
c1.set_xlabel("Vitesse de rotation (tr/min)"); c1.set_ylabel("Couple (Nm)")
c1.set_title("Vitesse × couple", loc="left", fontsize=10); c1.grid(False)
c1.set_xlim(1150, 2900); c1.set_ylim(3, 77)
R2, xe2, ye2 = grid(W, T, np.linspace(0, 255, 22), np.linspace(3, 77, 22))
im2 = c2.pcolormesh(xe2, ye2, np.ma.masked_invalid(R2), cmap=cmap, vmin=0, vmax=100)
ww = np.linspace(40, 253, 200)
for th, lab, xl in [(11000, "L", 235), (12000, "M", 236), (13000, "H", 237)]:
    tq = th / ww
    ok = (tq > 3) & (tq < 77)
    c2.plot(ww[ok], tq[ok], color=INK, ls="--", lw=1)
c2.text(8, 5, "Courbes en pointillé : seuils de surcharge\n(de gauche à droite : L 11 000, M 12 000, H 13 000)", fontsize=8, ha="left", va="bottom")
c2.set_xlabel("Usure de l'outil (min)"); c2.set_ylabel("Couple (Nm)")
c2.set_title("Usure × couple", loc="left", fontsize=10); c2.grid(False)
c2.set_xlim(0, 255); c2.set_ylim(3, 77)
cb = fig.colorbar(im2, ax=[c1, c2], fraction=0.025, pad=0.02)
cb.set_label("Taux de panne dans la case (%)")
plt.savefig(f"{out}/fig_C_combinaisons.png", dpi=150, bbox_inches="tight")
plt.close()


# D. performance selon le nombre d'indicateurs
fig, ax = plt.subplots(figsize=(7, 4.2))
rng = np.random.RandomState(0)
for k in range(1, 7):
    v = [s[0] for c, s in subset_scores.items() if len(c) == k]
    ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=BLUE, alpha=0.35, edgecolor="none")
best = [max(s[0] for c, s in subset_scores.items() if len(c) == k) for k in range(1, 7)]
ax.plot(range(1, 7), best, color=RED, lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.2, zorder=3)
for k, b in zip(range(1, 7), best):
    ax.annotate(fr(b, 2), (k, b), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(1, 7))
ax.set_xlabel("Nombre d'indicateurs fournis au modèle")
ax.set_ylabel("Capacité à repérer les pannes\n(précision moyenne, validation croisée)")
ax.set_ylim(0, 1)
ax.plot([], [], color=RED, marker="o", label="Meilleure combinaison")
ax.scatter([], [], color=BLUE, alpha=0.5, s=22, label="Autres combinaisons")
ax.legend(loc="lower right", frameon=False)
plt.tight_layout()
plt.savefig(f"{out}/fig_D_nombre_indicateurs.png", dpi=150)
plt.close()

with open(f"{out}/resultats.json", "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1, default=str)
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
