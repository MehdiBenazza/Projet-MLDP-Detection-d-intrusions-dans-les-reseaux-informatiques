"""Nettoyage des données.

Responsable : Personne 1
"""
import numpy as np

from src import config
from src.data.load import load_raw

SENTINELS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]  # -1 est légitime


def clean(df):
    """Traite les valeurs infinies, manquantes ou impossibles, les doublons et les colonnes
    constantes ou redondantes. Sauvegarde clean_data.parquet dans PROCESSED_DIR.

    Les NaN sont conservés : l'imputation est apprise sur le train (preprocess.py).
    """
    df = df.copy()
    for c in df.select_dtypes("float").columns:
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)

    df = df.drop_duplicates()
    features = [c for c in df.columns if c != config.TARGET]
    conflict = df.duplicated(subset=features, keep=False)  # mêmes valeurs, labels différents
    print("Lignes contradictoires retirées :", int(conflict.sum()))
    df = df[~conflict].copy()

    cols = [c for c in features if c not in SENTINELS]
    df[cols] = df[cols].mask(df[cols] < 0)

    # colonnes constantes ou identiques (règle sans les labels)
    constant = [c for c in features if df[c].nunique(dropna=False) <= 1]
    kept, redundant = [], []
    for c in features:
        if c in constant:
            continue
        if any(df[c].equals(df[k]) for k in kept):
            redundant.append(c)
        else:
            kept.append(c)
    print("Constantes :", constant)
    print("Redondantes :", redundant)

    df = df[kept + [config.TARGET]]
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PROCESSED_DIR / "clean_data.parquet")
    return df


if __name__ == "__main__":
    print("Dimensions finales :", clean(load_raw()).shape)
