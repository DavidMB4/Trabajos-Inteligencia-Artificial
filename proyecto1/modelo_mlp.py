import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

try:
    from tensorflow.keras.layers import Dense, Input
    from tensorflow.keras.models import Sequential
    HAS_TF = True
except Exception:
    HAS_TF = False


def entrenar_mlp(X: np.ndarray, y: np.ndarray):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    if HAS_TF:
        model = Sequential([
            Input(shape=(X.shape[1],)),
            Dense(64, activation='relu'),
            Dense(32, activation='relu'),
            Dense(9, activation='softmax')
        ])
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        model.fit(X_train_s, y_train, epochs=45, batch_size=32, verbose=0)
        _, acc = model.evaluate(X_test_s, y_test, verbose=0)
        acc = acc * 100
    else:
        model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        model.fit(X_train_s, y_train)
        acc = model.score(X_test_s, y_test) * 100

    return model, scaler, acc


def predecir_mlp(modelo, scaler, feats: np.ndarray) -> int:
    if scaler is not None:
        feats = scaler.transform(feats)

    if HAS_TF and hasattr(modelo, "predict_on_batch"):
        probs = modelo(feats, training=False).numpy()
        return int(np.argmax(probs[0]))

    return int(modelo.predict(feats)[0])
