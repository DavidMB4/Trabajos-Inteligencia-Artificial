"""Extrae fotogramas espaciados de videos de tsunamis hacia datasets/tsunami_raw."""

import os
import cv2 as cv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CARPETA_VIDEOS = os.path.join(BASE_DIR, "videos_tsunami")
CARPETA_SALIDA = os.path.join(BASE_DIR, "datasets", "tsunami_raw")

EXTENSIONES_VIDEO = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MAX_FRAMES_POR_VIDEO = 150
INTERVALO_POR_DEFECTO = 15


def extraer_frames_video(ruta_video: str, nombre_base: str, carpeta_destino: str) -> int:
    """Extrae frames distribuidos uniformemente de un archivo de video."""
    cap = cv.VideoCapture(ruta_video)
    if not cap.isOpened():
        print(f"  [ERROR] No se pudo abrir: {ruta_video}")
        return 0

    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if total_frames > 0:
        paso = max(1, total_frames // MAX_FRAMES_POR_VIDEO)
    else:
        paso = INTERVALO_POR_DEFECTO

    guardados = 0
    indice = 0

    while guardados < MAX_FRAMES_POR_VIDEO:
        ret, frame = cap.read()
        if not ret:
            break

        if indice % paso == 0:
            archivo = os.path.join(carpeta_destino, f"{nombre_base}_f{guardados:04d}.jpg")
            cv.imwrite(archivo, frame)
            guardados += 1

        indice += 1

    cap.release()
    return guardados


def main() -> None:
    os.makedirs(CARPETA_VIDEOS, exist_ok=True)
    os.makedirs(CARPETA_SALIDA, exist_ok=True)

    videos = sorted(
        f for f in os.listdir(CARPETA_VIDEOS)
        if f.lower().endswith(EXTENSIONES_VIDEO)
    )

    if not videos:
        print("=" * 60)
        print("No se encontraron videos en:", CARPETA_VIDEOS)
        print("Coloca ahí tus videos (.mp4, .mov, .mkv, etc.) de tsunamis")
        print("y vuelve a ejecutar este script.")
        print("=" * 60)
        return

    print("=" * 60)
    print(f"Procesando {len(videos)} video(s) de tsunami...")
    print("=" * 60)

    total_guardados = 0
    for idx, nombre_archivo in enumerate(videos, start=1):
        ruta_video = os.path.join(CARPETA_VIDEOS, nombre_archivo)
        nombre_limpio = os.path.splitext(nombre_archivo)[0].replace(" ", "_")
        subcarpeta = os.path.join(CARPETA_SALIDA, f"vid_{idx:02d}_{nombre_limpio}")
        os.makedirs(subcarpeta, exist_ok=True)

        n = extraer_frames_video(ruta_video, f"v{idx:02d}", subcarpeta)
        total_guardados += n
        print(f"  [{idx}/{len(videos)}] {nombre_archivo} -> {n} frames extraídos")

    print("-" * 60)
    print(f"Listo. Total acumulado en {CARPETA_SALIDA}: {total_guardados} frames nuevos.")
    print("Siguiente paso: ejecuta 'python preparar_dataset.py'")


if __name__ == "__main__":
    main()
