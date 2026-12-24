"""Chargement et fusion des CSV.

Responsable : Personne 1
"""
import pandas as pd

from src import config


def load_raw():
    """Vérifie les colonnes des 8 CSV, nettoie les noms et les labels, puis les fusionne."""
    files = sorted(config.RAW_DIR.rglob("*.csv"))
    if len(files) != 8:
        raise FileNotFoundError(f"8 CSV attendus dans {config.RAW_DIR}, {len(files)} trouvés")

    frames = []
    for path in files:
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()
        if frames and list(df.columns) != list(frames[0].columns):
            raise ValueError(f"Colonnes différentes dans {path.name}")
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    # caractères illisibles des labels "Web Attack"
    data[config.TARGET] = data[config.TARGET].str.replace("\xef\xbf\xbd", "-", regex=False)
    return data


if __name__ == "__main__":
    df = load_raw()
    print("Dimensions :", df.shape)
    print(df[config.TARGET].value_counts().to_string())
