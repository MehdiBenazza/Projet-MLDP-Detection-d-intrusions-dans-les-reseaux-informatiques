"""Split et échantillonnage.

Responsable : Personne 2
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def split_and_sample(df):
    """Split 80/20 stratifié sur le label multiclasse, puis TRAIN_SAMPLES lignes du train
    (stratifié). Retourne X_train, X_test, y_train, y_test."""
    X = df.drop(columns=config.TARGET)
    y = df[config.TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)

    # échantillon du train uniquement ; le test reste intact
    if len(X_train) > config.TRAIN_SAMPLES:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=config.TRAIN_SAMPLES, stratify=y_train,
            random_state=config.RANDOM_STATE)

    return X_train, X_test, y_train, y_test


def to_binary(y):
    """Label binaire dérivé du multiclasse : 0 = BENIGN, 1 = attaque."""
    return (y != "BENIGN").astype(int)


if __name__ == "__main__":
    df = pd.read_parquet(config.PROCESSED_DIR / "clean_data.parquet")
    X_train, X_test, y_train, y_test = split_and_sample(df)
    print("Train :", X_train.shape, "| Test :", X_test.shape)
    print(pd.DataFrame({"train": y_train.value_counts(),
                        "test": y_test.value_counts()}).fillna(0).astype(int).to_string())
    print("Binaire (train) :", to_binary(y_train).value_counts().to_dict())
