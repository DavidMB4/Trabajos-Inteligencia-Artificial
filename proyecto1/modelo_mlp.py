import os

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

try:
    from tensorflow.keras.layers import Dense, Input
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.regularizers import l2
    HAS_TF = True
except Exception:
    HAS_TF = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_MLP_KERAS = os.path.join(BASE_DIR, "modelo_mlp.keras")
RUTA_MLP_SK = os.path.join(BASE_DIR, "modelo_mlp.joblib")
RUTA_SCALER = os.path.join(BASE_DIR, "scaler_mlp.joblib")


def hay_mlp_guardado() -> bool:
    ruta_modelo = RUTA_MLP_KERAS if HAS_TF else RUTA_MLP_SK
    return os.path.exists(ruta_modelo) and os.path.exists(RUTA_SCALER)


def entrenar_mlp(X: np.ndarray, y: np.ndarray):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    joblib.dump(scaler, RUTA_SCALER)

    if HAS_TF:
        model = Sequential([
            Input(shape=(X.shape[1],)),
            Dense(64, activation='relu', kernel_regularizer=l2(0.01)),
            Dense(32, activation='relu', kernel_regularizer=l2(0.01)),
            Dense(9, activation='softmax')
        ])
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        model.fit(X_train_s, y_train, epochs=25, batch_size=32, verbose=0)
        _, acc = model.evaluate(X_test_s, y_test, verbose=0)
        acc = acc * 100
        model.save(RUTA_MLP_KERAS)
    else:
        model = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1, max_iter=200, random_state=42)
        model.fit(X_train_s, y_train)
        acc = model.score(X_test_s, y_test) * 100
        joblib.dump(model, RUTA_MLP_SK)

    return model, scaler, acc


def cargar_mlp():
    if not hay_mlp_guardado():
        return None, None

    scaler = joblib.load(RUTA_SCALER)
    if HAS_TF:
        model = load_model(RUTA_MLP_KERAS)
    else:
        model = joblib.load(RUTA_MLP_SK)
    return model, scaler


def predecir_mlp(modelo, scaler, feats: np.ndarray) -> int:
    if scaler is not None:
        feats = scaler.transform(feats)

    if HAS_TF and hasattr(modelo, "predict_on_batch"):
        probs = modelo(feats, training=False).numpy()
        return int(np.argmax(probs[0]))

    return int(modelo.predict(feats)[0])
