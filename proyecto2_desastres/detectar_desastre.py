"""Detección de desastres naturales en video o webcam usando la CNN entrenada."""

from collections import deque
import json
import os
import sys
import cv2 as cv
import numpy as np
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELO_KERAS = os.path.join(BASE_DIR, "modelo_desastres.keras")
MODELO_H5 = os.path.join(BASE_DIR, "modelo_desastres.h5")
CLASES_PATH = os.path.join(BASE_DIR, "clases.json")
VIDEO_DEFECTO = "sin nombre.mp4"

ANCHO_PREVIEW = 960
VENTANA_SUAVIZADO = 5
SALTO_INFERENCIA = 2

COLORES_CLASE = {
    "incendio": (0, 100, 255),
    "inundacion": (255, 180, 0),
    "terremoto": (80, 180, 255),
    "tornado": (255, 100, 220),
    "tsunami": (220, 240, 0),
}


def cargar_modelo_y_clases():
    """Carga el modelo Keras más reciente y el archivo clases.json."""
    modelo_path = MODELO_KERAS if os.path.exists(MODELO_KERAS) else MODELO_H5
    if not os.path.exists(modelo_path) or not os.path.exists(CLASES_PATH):
        print("Error: No se encontró el modelo entrenado ni 'clases.json'.")
        print("Ejecuta primero completo el notebook 'CNN_desastres.ipynb'.")
        sys.exit(1)

    print(f"Cargando modelo: {os.path.basename(modelo_path)} ...")
    modelo = load_model(modelo_path)
    with open(CLASES_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return modelo, meta["clases"], meta["img_width"], meta["img_height"]


def resolver_ruta_video(entrada: str) -> str:
    """Limpia comillas y busca la ruta tanto directa como relativa a proyecto2_desastres/."""
    limpia = entrada.strip("\"' ") or VIDEO_DEFECTO
    if os.path.exists(limpia):
        return limpia
    en_base = os.path.join(BASE_DIR, limpia)
    if os.path.exists(en_base):
        return en_base
    return limpia


def seleccionar_fuente():
    """Pide al usuario elegir webcam o escribir la ruta de un archivo de video."""
    print("\nSelecciona la fuente:")
    print(" [0] Cámara Web en vivo")
    print(f" [1] Archivo de video (Enter usa '{VIDEO_DEFECTO}')")
    opc = input("Opción (0/1): ").strip()

    if opc == "0":
        return 0, "Cámara Web"

    if opc in ("1", ""):
        ruta_raw = input(f"Ruta del video (Enter = '{VIDEO_DEFECTO}'): ")
    else:
        # Si el usuario pegó directamente la ruta en lugar de '1'
        ruta_raw = opc

    ruta = resolver_ruta_video(ruta_raw)
    if not os.path.exists(ruta):
        print(f"Error: No se encontró el archivo '{ruta}'.")
        sys.exit(1)
    return ruta, os.path.basename(ruta)


def redimensionar_preview(frame, max_ancho: int = ANCHO_PREVIEW):
    """Escala el frame para mostrarlo cómodo sin deformar su proporción."""
    h, w = frame.shape[:2]
    if w <= max_ancho:
        return frame.copy()
    escala = max_ancho / w
    return cv.resize(frame, (max_ancho, int(h * escala)), interpolation=cv.INTER_AREA)


def predecir_frame(modelo, frame, img_w: int, img_h: int) -> np.ndarray:
    """Convierte BGR->RGB, redimensiona, normaliza y devuelve probabilidades."""
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    resized = cv.resize(rgb, (img_w, img_h), interpolation=cv.INTER_AREA)
    entrada = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
    return modelo(entrada, training=False).numpy()[0]


def main() -> None:
    print("=" * 62)
    print("  DETECCIÓN DE DESASTRES NATURALES EN VIDEO (CNN)")
    print("=" * 62)

    modelo, clases, img_w, img_h = cargar_modelo_y_clases()
    print(f"Clases cargadas ({len(clases)}): {clases}")

    fuente, titulo_fuente = seleccionar_fuente()
    cap = cv.VideoCapture(fuente)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir la fuente: {fuente}")
        sys.exit(1)

    fps = cap.get(cv.CAP_PROP_FPS) or 30.0
    espera_ms = max(1, int(1000 / min(fps, 30.0)))
    salto_frames = int(fps * 3)

    umbral = 0.30
    pausado = False
    historial = deque(maxlen=VENTANA_SUAVIZADO)
    frame_num = 0
    probs_promedio = np.zeros(len(clases), dtype=np.float32)

    print("\nControles:")
    print("  - [ESPACIO]: Pausar / Reanudar")
    print("  - [D]: Adelantar 3 segundos")
    print("  - [+ / -]: Subir o bajar umbral de confianza")
    print("  - [ESC]: Salir")
    print("-" * 62)

    frame_actual = None
    while True:
        if not pausado or frame_actual is None:
            ret, frame = cap.read()
            if not ret:
                print("\nFin del video o cámara desconectada.")
                break
            frame_actual = frame
            frame_num += 1

            if frame_num % SALTO_INFERENCIA == 1 or not historial:
                probs = predecir_frame(modelo, frame_actual, img_w, img_h)
                historial.append(probs)
                probs_promedio = np.mean(historial, axis=0)

        vista = redimensionar_preview(frame_actual)
        orden = np.argsort(probs_promedio)[::-1]
        idx_top = int(orden[0])
        conf_top = float(probs_promedio[idx_top])
        clase_top = clases[idx_top]

        if conf_top >= umbral:
            color = COLORES_CLASE.get(clase_top, (0, 255, 0))
            texto_principal = f"DETECTANDO: {clase_top.upper()} ({conf_top * 100:.1f}%)"
        else:
            color = (0, 165, 255)
            texto_principal = f"BAJA CONFIANZA: {clase_top.upper()} ({conf_top * 100:.1f}%)"

        segundo = ""
        if len(orden) > 1:
            idx_2 = int(orden[1])
            segundo = f"2da opcion: {clases[idx_2]} ({probs_promedio[idx_2] * 100:.0f}%)  |  "

        # Barra superior oscura con el resultado y controles
        cv.rectangle(vista, (0, 0), (vista.shape[1], 76), (18, 18, 18), -1)
        cv.putText(vista, texto_principal, (15, 34), cv.FONT_HERSHEY_SIMPLEX, 0.95, color, 2, cv.LINE_AA)
        estado_pausa = " [PAUSADO]" if pausado else ""
        cv.putText(
            vista,
            f"{segundo}Umbral: {umbral * 100:.0f}% (+/-)  |  [ESPACIO] Pausa  [D] +3s  [ESC] Salir{estado_pausa}",
            (15, 62),
            cv.FONT_HERSHEY_SIMPLEX,
            0.50,
            (220, 220, 220),
            1,
            cv.LINE_AA,
        )

        cv.imshow(f"Deteccion de Desastres - {titulo_fuente}", vista)
        tecla = cv.waitKey(espera_ms) & 0xFF

        if tecla == 27:  # ESC
            break
        elif tecla == ord(" "):
            pausado = not pausado
        elif tecla in (ord("d"), ord("D")) and isinstance(fuente, str):
            pos_actual = cap.get(cv.CAP_PROP_POS_FRAMES)
            cap.set(cv.CAP_PROP_POS_FRAMES, pos_actual + salto_frames)
            historial.clear()
        elif tecla in (ord("+"), ord("=")):
            umbral = min(0.95, umbral + 0.05)
        elif tecla == ord("-"):
            umbral = max(0.15, umbral - 0.05)

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
