"""Organiza, balancea y redimensiona las 5 clases hacia proyecto2_desastres/dataset/."""

from collections import defaultdict
import os
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CARPETA_SALIDA = os.path.join(BASE_DIR, "dataset")

# Resolución uniforme (ancho, alto) que usará la CNN
IMG_WIDTH = 64
IMG_HEIGHT = 64
MAX_IMAGENES_POR_CLASE = 2200
EXTENSIONES_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")

FUENTES_CLASES = {
    "incendio": os.path.join(BASE_DIR, "datasets", "disasterview", "disasterview-raw", "images", "wildfire"),
    "inundacion": os.path.join(BASE_DIR, "datasets", "disasterview", "disasterview-raw", "images", "flood"),
    "terremoto": os.path.join(BASE_DIR, "datasets", "disasterview", "disasterview-raw", "images", "earthquake"),
    "tornado": os.path.join(BASE_DIR, "datasets", "disasterview", "disasterview-raw", "images", "tornado"),
    "tsunami": os.path.join(BASE_DIR, "datasets", "tsunami_raw"),
}


def recolectar_por_grupo(carpeta_raiz: str) -> dict[str, list[str]]:
    """Agrupa rutas de imágenes por subcarpeta para muestrear equilibradamente entre videos."""
    grupos: dict[str, list[str]] = defaultdict(list)
    if not os.path.exists(carpeta_raiz):
        return grupos

    for root, _, files in os.walk(carpeta_raiz):
        imagenes = sorted(
            os.path.join(root, f)
            for f in files
            if f.lower().endswith(EXTENSIONES_IMG)
        )
        if imagenes:
            grupos[root].extend(imagenes)
    return grupos


def seleccionar_balanceado(grupos: dict[str, list[str]], limite: int) -> list[str]:
    """Toma imágenes repartidas equitativamente entre todos los grupos/videos."""
    if not grupos:
        return []

    total_disponible = sum(len(lista) for lista in grupos.values())
    if total_disponible <= limite:
        todas = []
        for clave in sorted(grupos):
            todas.extend(grupos[clave])
        return todas

    # Selección round-robin por grupo tomando frames espaciados dentro de cada video
    colas = []
    cuota_base = max(1, limite // len(grupos))
    for clave in sorted(grupos):
        lista = grupos[clave]
        if len(lista) > cuota_base:
            paso = len(lista) / cuota_base
            muestra = [lista[int(i * paso)] for i in range(cuota_base)]
            extras = [p for idx, p in enumerate(lista) if idx not in {int(i * paso) for i in range(cuota_base)}]
            colas.append(muestra + extras)
        else:
            colas.append(list(lista))

    seleccionadas: list[str] = []
    pos = 0
    while len(seleccionadas) < limite:
        hubo_cambio = False
        for cola in colas:
            if pos < len(cola):
                seleccionadas.append(cola[pos])
                hubo_cambio = True
                if len(seleccionadas) >= limite:
                    break
        if not hubo_cambio:
            break
        pos += 1

    return seleccionadas


def limpiar_carpeta(carpeta: str) -> None:
    """Elimina imágenes previas en la carpeta destino antes de regenerarla."""
    os.makedirs(carpeta, exist_ok=True)
    for archivo in os.listdir(carpeta):
        ruta = os.path.join(carpeta, archivo)
        if os.path.isfile(ruta) and archivo.lower().endswith(EXTENSIONES_IMG):
            os.remove(ruta)


def contar_existentes(carpeta: str) -> int:
    """Cuenta cuántas imágenes válidas ya existen en la carpeta destino."""
    if not os.path.exists(carpeta):
        return 0
    return sum(
        1 for f in os.listdir(carpeta)
        if os.path.isfile(os.path.join(carpeta, f)) and f.lower().endswith(EXTENSIONES_IMG)
    )


def procesar_clase(clase: str, ruta_origen: str) -> tuple[int, int, int, bool]:
    """Convierte a RGB, redimensiona y guarda las imágenes seleccionadas de una clase."""
    grupos = recolectar_por_grupo(ruta_origen)
    disponibles = sum(len(v) for v in grupos.values())
    carpeta_destino = os.path.join(CARPETA_SALIDA, clase)
    existentes = contar_existentes(carpeta_destino)

    if existentes > 0 and (existentes >= MAX_IMAGENES_POR_CLASE or disponibles < existentes):
        return disponibles, existentes, 0, True

    seleccionadas = seleccionar_balanceado(grupos, MAX_IMAGENES_POR_CLASE)

    limpiar_carpeta(carpeta_destino)

    guardadas = 0
    errores = 0
    for ruta in seleccionadas:
        try:
            with Image.open(ruta) as img:
                img_rgb = img.convert("RGB")
                img_resized = img_rgb.resize((IMG_WIDTH, IMG_HEIGHT), Image.Resampling.LANCZOS)
                destino = os.path.join(carpeta_destino, f"{clase}_{guardadas:04d}.jpg")
                img_resized.save(destino, format="JPEG", quality=95)
                guardadas += 1
        except Exception:
            errores += 1

    return disponibles, guardadas, errores, False


def main() -> None:
    print("=" * 65)
    print(f"PREPARANDO DATASET EN: {CARPETA_SALIDA}")
    print(f"Resolución objetivo: {IMG_WIDTH}x{IMG_HEIGHT} RGB | Límite/clase: {MAX_IMAGENES_POR_CLASE}")
    print("=" * 65)

    total = 0
    for clase, ruta_origen in FUENTES_CLASES.items():
        disponibles, guardadas, errores, conservada = procesar_clase(clase, ruta_origen)
        total += guardadas
        if conservada:
            estado = "CONSERVADA (ya lista)"
        else:
            estado = "OK" if guardadas > 0 else "VACÍA (falta origen)"
        print(
            f"  - {clase:<11} | disponibles: {disponibles:>5} | guardadas: {guardadas:>4} "
            f"| errores: {errores:>2} | {estado}"
        )

    print("-" * 65)
    print(f"Total de imágenes listas para entrenar: {total}")
    if total > 0:
        print("Siguiente paso: abre y ejecuta 'CNN_desastres.ipynb'")


if __name__ == "__main__":
    main()
