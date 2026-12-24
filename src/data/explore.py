"""Graphiques d'exploration (à lancer après clean.py).

Responsable : Personne 1
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config


def explore():
    df = pd.read_parquet(config.PROCESSED_DIR / "clean_data.parquet")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    print("Dimensions :", df.shape)
    print(df.dtypes.astype(str).value_counts().to_string())

    counts = df[config.TARGET].value_counts()
    counts.sort_values().plot(kind="barh", logx=True, figsize=(10, 6))
    plt.title("Distribution des classes (échelle logarithmique)")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "distribution_classes.png", dpi=150)
    plt.close()

    sample = df.drop(columns=config.TARGET).sample(min(len(df), 200_000),
                                                  random_state=config.RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(16, 14))
    image = ax.imshow(sample.corr(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(sample.shape[1]), sample.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(sample.shape[1]), sample.columns, fontsize=6)
    ax.set_title("Corrélations (échantillon des données nettoyées)")
    fig.colorbar(image)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "correlations.png", dpi=150)
    plt.close(fig)
    print("Figures enregistrées dans", config.RESULTS_DIR)


if __name__ == "__main__":
    explore()
