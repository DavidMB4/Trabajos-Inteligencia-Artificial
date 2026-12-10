"""Prueba rápida por consola usando el modelo entrenado (modelo_desastres.h5)."""

import json
import os
import sys
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELO_PATH = os.path.join(BASE_DIR, "modelo_desastres.h5")
CLASES_PATH = os.path.join(BASE_DIR, "clases.json")
CARPETA_PRUEBAS = os.path.join(BASE_DIR, "imagenes_prueba")
EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")


def cargar_recursos():
    """Carga el modelo entrenado y los metadatos de clases."""
    if not os.path.exists(MODELO_PATH) or not os.path.exists(CLASES_PATH):
        print("Error: Primero entrena y guarda el modelo ejecutando CNN_desastres.ipynb.")
        sys.exit(1)

    modelo = load_model(MODELO_PATH)
    with open(CLASES_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return modelo, meta["clases"], meta["img_height"], meta["img_width"]


def predecir_lote(modelo, rutas: list[str], w: int, h: int):
    """Redimensiona y predice un lote de rutas de imágenes válidas."""
    imagenes = []
    validas = []
    for ruta in rutas:
        if not os.path.exists(ruta):
            print(f"[AVISO] No existe: {ruta}")
            continue
        with Image.open(ruta) as img:
            img_rgb = img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            imagenes.append(np.asarray(img_rgb, dtype=np.float32) / 255.0)
            validas.append(ruta)

    if not imagenes:
        return [], []
    return validas, modelo.predict(np.array(imagenes), verbose=0)


def imprimir_rutas(modelo, clases: list[str], w: int, h: int, rutas: list[str]) -> None:
    """Imprime la predicción individual para cada imagen."""
    validas, preds = predecir_lote(modelo, rutas, w, h)
    if not validas:
        print("No hay imágenes válidas para evaluar.")
        return
    print("=" * 60)
    for ruta, probs in zip(validas, preds):
        idx = int(np.argmax(probs))
        print(f"  {os.path.basename(ruta):<30} -> {clases[idx]} ({probs[idx] * 100:.1f}%)")
    print("=" * 60)


def main() -> None:
    modelo, clases, h, w = cargar_recursos()

    if len(sys.argv) > 1:
        imprimir_rutas(modelo, clases, w, h, sys.argv[1:])
        return

    os.makedirs(CARPETA_PRUEBAS, exist_ok=True)
    sueltas = sorted(
        os.path.join(CARPETA_PRUEBAS, f)
        for f in os.listdir(CARPETA_PRUEBAS)
        if os.path.isfile(os.path.join(CARPETA_PRUEBAS, f)) and f.lower().endswith(EXTENSIONES)
    )
    if sueltas:
        imprimir_rutas(modelo, clases, w, h, sueltas)

    subcarpetas = sorted(
        d for d in os.listdir(CARPETA_PRUEBAS)
        if os.path.isdir(os.path.join(CARPETA_PRUEBAS, d))
    )

    total_ok = 0
    total_eval = 0
    for sub in subcarpetas:
        ruta_sub = os.path.join(CARPETA_PRUEBAS, sub)
        archivos = sorted(
            os.path.join(ruta_sub, f)
            for f in os.listdir(ruta_sub)
            if os.path.isfile(os.path.join(ruta_sub, f)) and f.lower().endswith(EXTENSIONES)
        )
        if not archivos:
            continue
        validas, preds = predecir_lote(modelo, archivos, w, h)
        if sub in clases:
            aciertos = sum(1 for probs in preds if clases[int(np.argmax(probs))] == sub)
            total_ok += aciertos
            total_eval += len(validas)
            print(f"[{sub}] {aciertos}/{len(validas)} aciertos ({aciertos / len(validas) * 100:.1f}%)")
        else:
            print(f"[{sub}] {len(validas)} imágenes evaluadas")
        for ruta, probs in zip(validas[:3], preds[:3]):
            idx = int(np.argmax(probs))
            print(f"   ej. {os.path.basename(ruta)} -> {clases[idx]} ({probs[idx] * 100:.1f}%)")

    if total_eval > 0:
        print(f"\nTotal en imágenes externas nuevas: {total_ok}/{total_eval} ({total_ok / total_eval * 100:.1f}%)")
    elif not sueltas:
        print(f"Coloca imágenes en {CARPETA_PRUEBAS} o pásalas como argumento:")
        print("  python probar_modelo.py ruta/a/imagen.jpg")


if __name__ == "__main__":
    main()
