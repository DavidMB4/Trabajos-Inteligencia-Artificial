"""Organiza, balancea y redimensiona dataset_imagenes/raw/ hacia 64x64/ y dataset/."""

from collections import defaultdict
import os
import random
import shutil
from PIL import Image, ImageEnhance, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CARPETA_RAW = os.path.join(BASE_DIR, "dataset_imagenes", "raw")
CARPETA_64X64 = os.path.join(BASE_DIR, "dataset_imagenes", "64x64")
CARPETA_SALIDA = os.path.join(BASE_DIR, "dataset")
CARPETA_PRUEBAS = os.path.join(BASE_DIR, "imagenes_prueba")

# Resolución uniforme (ancho, alto) que usará la CNN
IMG_WIDTH = 64
IMG_HEIGHT = 64
MAX_IMAGENES_POR_CLASE = 1500
MAX_PRUEBAS_AUTO = 100
EXTENSIONES_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")

FUENTES_CLASES = {
    "incendio": os.path.join(CARPETA_RAW, "incendio"),
    "inundacion": os.path.join(CARPETA_RAW, "inundacion"),
    "terremoto": os.path.join(CARPETA_RAW, "terremoto"),
    "tornado": os.path.join(CARPETA_RAW, "tornado"),
    "tsunami": os.path.join(CARPETA_RAW, "tsunami"),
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


def apartar_para_pruebas(clase: str, rutas: list[str]) -> list[str]:
    """Si imagenes_prueba/<clase>/ está vacía, aparta ~15% de originales para pruebas externas."""
    carpeta_prueba = os.path.join(CARPETA_PRUEBAS, clase)
    if contar_existentes(carpeta_prueba) > 0 or len(rutas) < 50:
        return rutas

    os.makedirs(carpeta_prueba, exist_ok=True)
    cantidad_prueba = min(MAX_PRUEBAS_AUTO, max(30, int(len(rutas) * 0.15)))
    paso = len(rutas) / cantidad_prueba
    indices_prueba = {int(i * paso) for i in range(cantidad_prueba)}

    restantes: list[str] = []
    guardadas_prueba = 0
    for idx, ruta in enumerate(rutas):
        if idx in indices_prueba:
            ext = os.path.splitext(ruta)[1].lower() or ".jpg"
            destino = os.path.join(carpeta_prueba, f"{clase}_test_{guardadas_prueba:04d}{ext}")
            shutil.move(ruta, destino)
            guardadas_prueba += 1
        else:
            restantes.append(ruta)

    print(f"  [PRUEBAS] Apartadas {guardadas_prueba} imágenes reales en imagenes_prueba/{clase}/")
    return restantes


def generar_aumento(img_rgb: Image.Image, rng: random.Random) -> Image.Image:
    """Aplica transformaciones ligeras (espejo, rotación con recorte, brillo/contraste)."""
    out = img_rgb.copy()
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)

    angulo = rng.uniform(-10.0, 10.0)
    out = out.rotate(angulo, resample=Image.Resampling.BICUBIC)

    # Recorte central ligero para evitar bordes negros de la rotación y dar zoom suave
    w, h = out.size
    escala = rng.uniform(0.82, 0.92)
    cw, ch = int(w * escala), int(h * escala)
    left = rng.randint(0, max(0, w - cw))
    top = rng.randint(0, max(0, h - ch))
    out = out.crop((left, top, left + cw, top + ch))

    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.85, 1.15))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.90, 1.15))
    return out


def sincronizar_hacia_dataset(clase: str, carpeta_64: str) -> None:
    """Copia las imágenes 64x64 hacia dataset/<clase>/ para que el notebook las lea directo."""
    carpeta_train = os.path.join(CARPETA_SALIDA, clase)
    limpiar_carpeta(carpeta_train)
    for nombre in sorted(os.listdir(carpeta_64)):
        origen = os.path.join(carpeta_64, nombre)
        if os.path.isfile(origen) and nombre.lower().endswith(EXTENSIONES_IMG):
            shutil.copy2(origen, os.path.join(carpeta_train, nombre))


def procesar_clase(clase: str, ruta_origen: str) -> tuple[int, int, int, bool]:
    """Convierte a RGB, recorta al centro a 64x64 y guarda en 64x64/ y dataset/."""
    grupos = recolectar_por_grupo(ruta_origen)
    disponibles = sum(len(v) for v in grupos.values())
    carpeta_destino = os.path.join(CARPETA_64X64, clase)
    existentes = contar_existentes(carpeta_destino)

    if existentes > 0 and (existentes >= MAX_IMAGENES_POR_CLASE or disponibles < existentes):
        sincronizar_hacia_dataset(clase, carpeta_destino)
        return disponibles, existentes, 0, True

    seleccionadas = seleccionar_balanceado(grupos, MAX_IMAGENES_POR_CLASE)
    if seleccionadas:
        seleccionadas = apartar_para_pruebas(clase, seleccionadas)

    limpiar_carpeta(carpeta_destino)

    guardadas = 0
    errores = 0
    rutas_validas: list[str] = []
    for ruta in seleccionadas:
        try:
            with Image.open(ruta) as img:
                img_rgb = img.convert("RGB")
                img_resized = ImageOps.fit(
                    img_rgb,
                    (IMG_WIDTH, IMG_HEIGHT),
                    method=Image.Resampling.LANCZOS,
                )
                destino = os.path.join(carpeta_destino, f"{clase}_{guardadas:04d}.jpg")
                img_resized.save(destino, format="JPEG", quality=95)
                guardadas += 1
                rutas_validas.append(ruta)
        except Exception:
            errores += 1

    # Si faltan imágenes para llegar a MAX_IMAGENES_POR_CLASE, completar con Data Augmentation
    if rutas_validas and guardadas < MAX_IMAGENES_POR_CLASE:
        rng = random.Random(42)
        idx = 0
        max_intentos = MAX_IMAGENES_POR_CLASE * 3
        print(f"  [AUMENTO] Completando {clase} de {guardadas} a {MAX_IMAGENES_POR_CLASE} con Data Augmentation...")
        while guardadas < MAX_IMAGENES_POR_CLASE and idx < max_intentos:
            ruta_base = rutas_validas[idx % len(rutas_validas)]
            try:
                with Image.open(ruta_base) as img:
                    aug = generar_aumento(img.convert("RGB"), rng)
                    aug_resized = ImageOps.fit(
                        aug,
                        (IMG_WIDTH, IMG_HEIGHT),
                        method=Image.Resampling.LANCZOS,
                    )
                    destino = os.path.join(carpeta_destino, f"{clase}_{guardadas:04d}.jpg")
                    aug_resized.save(destino, format="JPEG", quality=95)
                    guardadas += 1
            except Exception:
                errores += 1
            idx += 1

    sincronizar_hacia_dataset(clase, carpeta_destino)
    return disponibles, guardadas, errores, False


def main() -> None:
    print("=" * 65)
    print(f"PREPARANDO DATASET EN: {CARPETA_64X64}")
    print(f"Y COPIANDO PARA ENTRENAR EN: {CARPETA_SALIDA}")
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
