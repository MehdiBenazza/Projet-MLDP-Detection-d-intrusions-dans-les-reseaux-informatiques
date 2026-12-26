"""Transformation, standardisation, sélection et PCA.

Responsable : Personne 2
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import config
from src.data.clean import SENTINELS
from src.data.split import split_and_sample

SKEW_THRESHOLD = 1.0
CORR_THRESHOLD = 0.95


def preprocess(X_train, X_test, y_train, y_test):
    """Ajuste sur le train uniquement, puis transforme train et test.
    Sauvegarde X_{train,test}_{nopca,pca}.parquet et y_{train,test}.parquet."""
    X_train, X_test = X_train.astype("float64"), X_test.astype("float64")

    # 1. colonnes constantes dans le train
    cols = [c for c in X_train if X_train[c].nunique() > 1]
    X_train, X_test = X_train[cols].copy(), X_test[cols].copy()

    # 2. imputation par la médiane du train
    medians = X_train.median()
    X_train, X_test = X_train.fillna(medians), X_test.fillna(medians)

    # 3. log1p sur les colonnes positives très asymétriques
    shifted = [c for c in SENTINELS if c in cols]  # -1 devient 0
    for X in (X_train, X_test):
        X[shifted] = X[shifted] + 1
    skew = X_train.skew()
    logged = [c for c in cols if skew[c] > SKEW_THRESHOLD and X_train[c].min() >= 0]
    for X in (X_train, X_test):
        X[logged] = np.log1p(X[logged].clip(lower=0))

    # 4. sélection : de chaque paire très corrélée, on retire la seconde colonne
    corr = X_train.corr().abs()
    selected = []
    for c in cols:
        if not (corr.loc[c, selected] > CORR_THRESHOLD).any():
            selected.append(c)
    X_train, X_test = X_train[selected], X_test[selected]

    # 5. standardisation
    scaler = StandardScaler().fit(X_train)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)

    # 6. PCA
    pca = PCA(n_components=config.PCA_COMPONENTS, random_state=config.RANDOM_STATE)
    names = [f"PC{i + 1}" for i in range(config.PCA_COMPONENTS)]
    P_train, P_test = pca.fit_transform(Z_train), pca.transform(Z_test)

    out = config.PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)
    for name, data, index, columns in [
            ("train_nopca", Z_train, X_train.index, selected),
            ("test_nopca", Z_test, X_test.index, selected),
            ("train_pca", P_train, X_train.index, names),
            ("test_pca", P_test, X_test.index, names)]:
        pd.DataFrame(data, index=index, columns=columns, dtype="float32").to_parquet(
            out / f"X_{name}.parquet")
    y_train.to_frame().to_parquet(out / "y_train.parquet")
    y_test.to_frame().to_parquet(out / "y_test.parquet")

    # objets ajustés et graphique de variance expliquée
    joblib.dump({"columns": cols, "medians": medians, "shifted": shifted, "logged": logged,
                 "selected": selected, "scaler": scaler, "pca": pca},
                out / "preprocessor.joblib")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    cumulative = pca.explained_variance_ratio_.cumsum()
    plt.plot(range(1, len(cumulative) + 1), cumulative, marker="o")
    plt.xlabel("Composantes")
    plt.ylabel("Variance expliquée cumulée")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "pca_variance.png", dpi=150)
    plt.close()

    print(f"Variables : {len(cols)} non constantes, {len(logged)} en log, "
          f"{len(selected)} sélectionnées ; variance PCA : {cumulative[-1]:.3f}")


if __name__ == "__main__":
    df = pd.read_parquet(config.PROCESSED_DIR / "clean_data.parquet")
    preprocess(*split_and_sample(df))
