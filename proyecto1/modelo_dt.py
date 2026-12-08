import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def entrenar_dt(X: np.ndarray, y: np.ndarray):
    X_rel = X[:, :15]
    X_train, X_test, y_train, y_test = train_test_split(
        X_rel, y, test_size=0.2, random_state=42
    )

    dt = DecisionTreeClassifier(max_depth=12, min_samples_leaf=3, random_state=42)
    dt.fit(X_train, y_train)
    acc = dt.score(X_test, y_test) * 100
    return dt, acc


def predecir_dt(modelo, feats: np.ndarray) -> int:
    return int(modelo.predict(feats[:, :15])[0])
