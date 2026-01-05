import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def make_synthetic(n_samples=400, random_state=42):
    rng = np.random.default_rng(random_state)
    X1 = rng.normal(loc=0.0, scale=1.0, size=(n_samples // 2, 2))
    X2 = rng.normal(loc=2.5, scale=1.0, size=(n_samples // 2, 2))
    X = np.vstack([X1, X2])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    return X, y

def load_data(test_size=0.2, random_state=42):
    X, y = make_synthetic(random_state=random_state)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    train_df = pd.DataFrame(X_train, columns=["x1", "x2"])
    val_df = pd.DataFrame(X_val, columns=["x1", "x2"])
    train_df["target"] = y_train
    val_df["target"] = y_val
    return train_df, val_df