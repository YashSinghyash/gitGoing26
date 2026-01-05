from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

@dataclass
class ModelResult:
    model: LogisticRegression
    val_accuracy: float

def train_model(train_df, val_df):
    X_train = train_df[["x1", "x2"]].values
    y_train = train_df["target"].values
    X_val = val_df[["x1", "x2"]].values
    y_val = val_df["target"].values

    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    acc = accuracy_score(y_val, preds)
    return ModelResult(model=clf, val_accuracy=acc)