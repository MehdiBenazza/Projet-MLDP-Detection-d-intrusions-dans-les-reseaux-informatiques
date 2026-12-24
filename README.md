# Projet MLDP : détection d'intrusions dans les réseaux informatiques

Classification binaire (BENIGN / ATTACK) et multiclasse sur CIC-IDS2017 avec
Logistic Regression, LightGBM et MLP, **sans et avec PCA** (11 composantes).

## Installation
```bash
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Données
Télécharger les 8 fichiers CSV depuis https://www.unb.ca/cic/datasets/ids-2017.html
et les placer dans `data/raw/`. Les données ne sont jamais envoyées sur GitHub.

## Structure
```
data/raw/          CSV d'origine
data/processed/    fichiers produits par le pipeline
notebooks/         exploration et essais
src/config.py      constantes communes
src/data/          chargement, nettoyage, split, prétraitement
src/models/        les trois modèles
src/evaluation/    métriques communes
results/           métriques et figures
reports/           PDF et support de soutenance
```

## Répartition
| Membre | Fichiers | Analyse |
|---|---|---|
| Personne 1 | `data/load.py`, `data/clean.py`, `models/logistic_regression.py` | Qualité des données, limites |
| Personne 2 | `data/split.py`, `data/preprocess.py`, `models/lightgbm_model.py` | PCA, temps, interprétabilité |
| Personne 3 | `evaluation/metrics.py`, `models/mlp.py` | Classes minoritaires, comparaison |

## Exécution
Depuis la racine, une fois le code complété :
```bash
python -m src.data.load
```

## Règles
- Une branche par tâche (`feature/nettoyage`, `feature/mlp`...), puis Pull Request relue par un autre membre.
- Tout prétraitement appris est ajusté sur le train uniquement.
- Constantes (`RANDOM_STATE`, chemins) : uniquement dans `src/config.py`.
