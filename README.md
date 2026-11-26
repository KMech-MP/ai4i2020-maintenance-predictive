# Maintenance prédictive sur le jeu AI4I 2020 — code et instructions de relance

Ce dépôt accompagne le dossier de VAE de Karim Mechri (Master Data Science). Il contient les scripts, les
notebooks et les instructions pour refaire les calculs et les figures de l'étude de cas de maintenance
prédictive (chapitres 3 à 9 du dossier).

**Important** : seul un jeu de données public est utilisé (voir ci-dessous). Aucune donnée d'entreprise n'est
présente dans ce dépôt.

> Les codes ont été générés avec l'aide d'une IA à partir de prompts rédigés par l'auteur ; ils ont été exécutés
> et contrôlés par l'auteur. Le fichier `docs/Equivalence_figures_prompts.docx` donne, pour chaque figure du
> dossier, le prompt correspondant.

## 1. Les données

- Jeu : **AI4I 2020 Predictive Maintenance Dataset** (10 000 cycles d'usinage, 14 colonnes, 339 pannes).
- Source officielle : <https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset>
  (UCI Machine Learning Repository). La licence et la citation à utiliser sont indiquées sur cette page.
- Une copie non modifiée du fichier est fournie dans `data/ai4i2020.csv`, pour que tout se relance sans
  téléchargement. En cas de doute, télécharger le fichier d'origine sur la page ci-dessus.

## 2. Contenu

| Dossier / fichier | Rôle |
|---|---|
| `data/ai4i2020.csv` | Données d'origine, non modifiées |
| `scripts/00_tout_lancer.py` | Lance les quatre scripts ci-dessous à la suite |
| `scripts/01_modele_principal.py` | Modèle des chapitres 6 à 8 : préparation, séparation entraînement/test, entraînement, performances, importance des variables |
| `scripts/02_figures_chapitres_5_a_8.py` | Figures des chapitres 5 à 8 (exploration, évaluation, comparaison avec la régression logistique) |
| `scripts/03_variantes_foret.py` | Tableau des variantes V1, V2, V3 de la forêt, selon trois protocoles |
| `scripts/04_analyse_chapitre3.py` | Chapitre 3 : règles de panne, indicateur par indicateur, 63 combinaisons, détection par mode de panne |
| `scripts/utiliser_le_modele.py` | Exemple d'utilisation du modèle enregistré |
| `dataiku/` | Version pour Dataiku : recettes Python, notebooks de graphiques, pas à pas (`LISEZMOI_Dataiku.txt`) |
| `docs/` | Équivalence figures ↔ prompts, figure 24 |
| `requirements.txt` | Bibliothèques Python nécessaires |

## 3. Relancer les calculs sur son poste

Prérequis : Python 3.10 ou plus récent. Les résultats du dossier ont été obtenus avec Python 3.13,
scikit-learn 1.9, pandas 3.0, numpy 2.5 et matplotlib 3.11.

```bash
# 1. Récupérer le dépôt
git clone <ADRESSE_DU_DEPOT>
cd ai4i2020-maintenance-predictive

# 2. (Conseillé) créer un environnement isolé
python -m venv .venv
source .venv/bin/activate          # sous Windows : .venv\Scripts\activate

# 3. Installer les bibliothèques
pip install -r requirements.txt

# 4. Tout lancer (3 à 6 minutes)
python scripts/00_tout_lancer.py
```

Les résultats sont écrits dans le dossier `resultats/` (figures, tableaux, modèle enregistré).
Un script peut aussi être lancé seul, par exemple :
`python scripts/03_variantes_foret.py data/ai4i2020.csv resultats/variantes`

## 4. Ce que l'on doit retrouver

- Forêt aléatoire (variante V3), test aléatoire de 2 500 lignes : précision 0,92, rappel 0,80, F1 0,86,
  AUC ROC 0,983 (68 pannes détectées sur 85, 6 fausses alertes).
- Régression logistique (mêmes variables) : précision 0,18, rappel 0,86, F1 0,29 (344 fausses alertes).
- Variantes en validation croisée à 5 plis (F1) : V1 0,64 ; V2 0,81 ; V3 0,87.
- Détection par mode de panne, validation croisée : HDF 110/115, PWF 90/95, OSF 92/98, TWF 2/46, RNF 0/19.

Les graines aléatoires sont fixées (`random_state=42`). Avec une autre version de scikit-learn, de légers
écarts sont possibles (quelques cas sur la détection, de l'ordre du millième sur la précision moyenne).

## 5. Précautions de méthode (rappel)

- Standardisation et encodage de la gamme : ajustés uniquement sur les données d'entraînement ; en validation
  croisée, ils sont recalculés dans chaque pli (pipeline scikit-learn).
- L'analyse des 63 combinaisons n'utilise aucune standardisation.
- La variable « usure × couple » est issue d'une analyse faite sur les mêmes 10 000 lignes que l'évaluation :
  ses gains sont donc probablement un peu optimistes (voir sections 3.4 et 9.b du dossier).

## 6. Version Dataiku

Voir `dataiku/LISEZMOI_Dataiku.txt` (installation, création du projet, ordre des recettes) et
`dataiku/notebooks_graphiques/` pour les figures.
