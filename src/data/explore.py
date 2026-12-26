"""Analyse exploratoire (à lancer après clean.py).

Responsable : Personne 1
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data.clean import SENTINELS
from src.data.load import load_raw


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / name, dpi=150)
    plt.close(fig)


def quality_report():
    """Bilan de qualité des données brutes, avant tout nettoyage."""
    raw = load_raw()
    X = raw.drop(columns=config.TARGET)
    numeric = X.drop(columns=SENTINELS)
    duplicated = raw.duplicated()
    report = pd.Series({
        "lignes": len(raw),
        "valeurs_manquantes": int(X.isna().sum().sum()),
        "valeurs_infinies": int(np.isinf(X).sum().sum()),
        "valeurs_negatives_hors_Init_Win": int((numeric < 0).sum().sum()),
        "doublons_complets": int(duplicated.sum()),
        "colonnes_constantes": int((X.nunique(dropna=False) <= 1).sum()),
    }, name="nombre")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    report.to_csv(config.RESULTS_DIR / "rapport_qualite.csv")
    print("Données brutes :")
    print(report.to_string())


def explore():
    df = pd.read_parquet(config.PROCESSED_DIR / "clean_data.parquet")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    X = df.drop(columns=config.TARGET)
    attack = df[config.TARGET] != "BENIGN"
    print("Dimensions :", df.shape)
    print(df.dtypes.astype(str).value_counts().to_string())

    # statistiques descriptives
    stats = X.describe().T
    stats["manquants"] = X.isna().sum()
    stats["asymetrie"] = X.skew()
    stats.to_csv(config.RESULTS_DIR / "statistiques.csv")

    # valeurs aberrantes (intervalle interquartile)
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    out = (X.lt(q1 - 1.5 * iqr) | X.gt(q3 + 1.5 * iqr)) & (iqr > 0)
    table = pd.DataFrame({"pct_total": 100 * out.mean(),
                          "pct_benign": 100 * out[~attack].mean(),
                          "pct_attack": 100 * out[attack].mean()})
    table.loc[iqr == 0] = np.nan  # IQR nul : la règle ne permet pas de mesurer
    table = table.sort_values("pct_total", ascending=False)
    table.to_csv(config.RESULTS_DIR / "valeurs_aberrantes.csv", na_rep="non mesuré")
    print("Colonnes non mesurées (IQR nul) :", int((iqr == 0).sum()))
    print(table.head(10).round(2).to_string())
    print("Lignes avec au moins une valeur aberrante (%) :",
          round(100 * out.any(axis=1).mean(), 2))
    del out

    # distribution des classes
    fig, ax = plt.subplots(figsize=(10, 6))
    df[config.TARGET].value_counts().sort_values().plot(kind="barh", logx=True, ax=ax)
    ax.set_title("Distribution des classes (échelle logarithmique)")
    save(fig, "distribution_classes.png")

    # figures sur un échantillon
    sample = X.sample(min(len(X), 200_000), random_state=config.RANDOM_STATE)
    sample = sample.loc[:, sample.nunique() > 1]
    is_attack = attack.loc[sample.index]
    Z = np.sign(sample) * np.log1p(sample.abs())

    top = Z.corrwith(is_attack.astype(int)).abs().sort_values(ascending=False).head(6).index
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, c in zip(axes.ravel(), top):
        ax.hist([Z.loc[~is_attack, c].dropna(), Z.loc[is_attack, c].dropna()],
                bins=40, density=True, label=["BENIGN", "ATTACK"])
        ax.set_title(c)
        ax.legend()
    fig.suptitle("Distributions (logarithme signé)")
    save(fig, "distributions_features.png")

    fig, ax = plt.subplots(figsize=(16, 14))
    image = ax.imshow(sample.corr(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(sample.shape[1]), sample.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(sample.shape[1]), sample.columns, fontsize=6)
    ax.set_title("Corrélations (échantillon des données nettoyées)")
    fig.colorbar(image)
    save(fig, "correlations.png")

    freq = X.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
    quasi = freq[(freq > config.QUASI_CONSTANT) & (X.nunique(dropna=False) > 1)]
    quasi.rename("part_valeur_dominante").to_csv(config.RESULTS_DIR / "quasi_constantes.csv")
    corr = sample.corr().abs()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    pairs = pairs[pairs > config.CORR_THRESHOLD].sort_values(ascending=False)
    pairs.rename("correlation").to_csv(config.RESULTS_DIR / "paires_correlees.csv")
    print("Quasi-constantes :", len(quasi), "| paires très corrélées :", len(pairs))
    print("Figures et tableaux enregistrés dans", config.RESULTS_DIR)


if __name__ == "__main__":
    quality_report()
    explore()
