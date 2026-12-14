import cv2 as cv
import os
import sys

CARPETA_RAIZ = os.path.dirname(os.path.abspath(__file__))
CARPETA_RAW = os.path.join(CARPETA_RAIZ, "dataset_raw")
CARPETA_DESTINO = os.path.join(CARPETA_RAIZ, "dataset")
TAMANO = (32, 32)


def main():
    if not os.path.exists(CARPETA_RAW):
        print(f"Error: No existe la carpeta {CARPETA_RAW}")
        sys.exit(1)

    personas = sorted([
        d for d in os.listdir(CARPETA_RAW)
        if os.path.isdir(os.path.join(CARPETA_RAW, d))
    ])

    if not personas:
        print("Error: No se encontraron carpetas de personas en dataset_raw.")
        sys.exit(1)

    print("Personas encontradas:", personas)
    print(f"Redimensionando imagenes a {TAMANO[0]}x{TAMANO[1]}...")

    total_global = 0
    for persona in personas:
        ruta_origen = os.path.join(CARPETA_RAW, persona)
        ruta_salida = os.path.join(CARPETA_DESTINO, persona)
        os.makedirs(ruta_salida, exist_ok=True)

        archivos = sorted(os.listdir(ruta_origen))
        total_persona = 0

        for nombre_img in archivos:
            if not nombre_img.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            img = cv.imread(os.path.join(ruta_origen, nombre_img), 0)
            if img is None:
                continue

            img_chica = cv.resize(img, TAMANO, interpolation=cv.INTER_AREA)
            cv.imwrite(os.path.join(ruta_salida, nombre_img), img_chica)
            total_persona += 1

        total_global += total_persona
        print(f"  {persona}: {total_persona} imagenes guardadas en {ruta_salida}")

    print(f"\nListo. Total procesado: {total_global} imagenes en {TAMANO[0]}x{TAMANO[1]}")


if __name__ == "__main__":
    main()
