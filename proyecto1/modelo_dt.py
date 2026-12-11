import os

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RUTA_DT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_dt.joblib")


def hay_dt_guardado() -> bool:
    return os.path.exists(RUTA_DT)


def entrenar_dt(X: np.ndarray, y: np.ndarray):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    dt = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42)
    dt.fit(X_train, y_train)
    acc = dt.score(X_test, y_test) * 100
    joblib.dump(dt, RUTA_DT)
    return dt, acc


def cargar_dt():
    if not os.path.exists(RUTA_DT):
        return None
    return joblib.load(RUTA_DT)


def predecir_dt(modelo, feats: np.ndarray) -> int:
    return int(modelo.predict(feats)[0])
