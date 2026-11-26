"""
Lance les quatre scripts à la suite, dans le dossier où se trouve ce fichier.
Compter 3 à 6 minutes au total. Les résultats vont dans le sous-dossier « resultats ».

Utilisation : python 00_tout_lancer.py     (ou bouton « Run » dans Thonny)
"""
import os, subprocess, sys, time

ici = os.path.dirname(os.path.abspath(__file__))
os.chdir(ici)
csv = os.path.abspath(os.path.join(ici, "..", "data", "ai4i2020.csv"))
res = os.path.abspath(os.path.join(ici, "..", "resultats"))
os.makedirs(res, exist_ok=True)

etapes = [
    ("01_modele_principal.py", [csv]),
    ("02_figures_chapitres_5_a_8.py", [csv, os.path.join(res, "figures_chapitres_5_a_8")]),
    ("03_variantes_foret.py", [csv, os.path.join(res, "variantes")]),
    ("04_analyse_chapitre3.py", [csv, os.path.join(res, "chapitre_3")]),
]
for script, args in etapes:
    print("\n" + "=" * 70 + f"\n>>> {script}\n" + "=" * 70, flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(ici, script)] + args, cwd=res if script.startswith("01") else ici)
    if r.returncode != 0:
        sys.exit(f"Arrêt : {script} a rencontré une erreur (voir les messages ci-dessus).")
    print(f"--- terminé en {time.time() - t0:.0f} s", flush=True)
print("\nTout est terminé. Les résultats sont dans :", res)
