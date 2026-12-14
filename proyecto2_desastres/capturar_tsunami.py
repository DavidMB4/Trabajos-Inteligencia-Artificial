"""Captura interactiva de frames desde video hacia dataset_imagenes/raw/<desastre>/ (meta: 1500)."""

import os
import cv2 as cv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CARPETA_RAW = os.path.join(BASE_DIR, "dataset_imagenes", "raw")
CANTIDAD_FOTOS = 1500
CLASES = ("incendio", "inundacion", "terremoto", "tornado", "tsunami")
EXTENSIONES_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def limpiar_carpeta(carpeta: str) -> None:
    """Elimina las imágenes previas de la carpeta destino."""
    for nombre in os.listdir(carpeta):
        ruta = os.path.join(carpeta, nombre)
        if os.path.isfile(ruta) and nombre.lower().endswith(EXTENSIONES_IMG):
            os.remove(ruta)


def resolver_ruta_video(entrada: str) -> str | None:
    """Busca el archivo de video tal cual o relativo a proyecto2_desastres/."""
    limpia = entrada.strip("\"' ")
    if not limpia:
        return None
    if os.path.isfile(limpia):
        return limpia
    relativa = os.path.join(BASE_DIR, limpia)
    if os.path.isfile(relativa):
        return relativa
    return None


def seleccionar_desastre() -> str:
    """Muestra un menú numérico para elegir la carpeta destino del desastre."""
    print("¿De qué desastre van a ser los frames?")
    for idx, nombre in enumerate(CLASES, start=1):
        print(f"  [{idx}] {nombre}")

    mapa_numeros = {str(i): c for i, c in enumerate(CLASES, start=1)}
    while True:
        opcion = input(f"Elige una opción [1-{len(CLASES)}]: ").strip().lower()
        if opcion in mapa_numeros:
            return mapa_numeros[opcion]
        if opcion in CLASES:
            return opcion
        print(f"Opción inválida. Escribe un número del 1 al {len(CLASES)}.")


def ajustar_para_vista(frame, max_ancho: int = 960):
    """Escala el frame solo para mostrarlo cómodo en pantalla sin recortar el guardado."""
    h, w = frame.shape[:2]
    if w <= max_ancho:
        return frame.copy()
    escala = max_ancho / w
    return cv.resize(frame, (max_ancho, int(h * escala)), interpolation=cv.INTER_AREA)


def main() -> None:
    print("=" * 60)
    print("  CAPTURA DE FRAMES RAW PARA DATASET")
    print("=" * 60)

    desastre = seleccionar_desastre()
    print(f"-> Seleccionado: {desastre}")

    ruta_input = input("\nIngresa la ruta completa o nombre del archivo de video: ")
    ruta_video = resolver_ruta_video(ruta_input)
    if not ruta_video:
        print(f"Error: El archivo '{ruta_input.strip()}' no existe.")
        return

    carpeta_desastre = os.path.join(CARPETA_RAW, desastre)
    os.makedirs(carpeta_desastre, exist_ok=True)

    fotos_existentes = [
        f for f in os.listdir(carpeta_desastre)
        if os.path.isfile(os.path.join(carpeta_desastre, f)) and f.lower().endswith(EXTENSIONES_IMG)
    ]
    contador = len(fotos_existentes)

    if contador > 0:
        print(f"\nYa hay {contador} imágenes en 'dataset_imagenes/raw/{desastre}/'.")
        print("  [1] Borrar las anteriores y empezar desde 0")
        print(f"  [2] Conservarlas y seguir acumulando hasta {CANTIDAD_FOTOS}")
        modo = input("Opción [1/2]: ").strip()
        if modo == "1":
            limpiar_carpeta(carpeta_desastre)
            contador = 0
            print(f"Carpeta 'dataset_imagenes/raw/{desastre}/' limpiada.")
        elif contador >= CANTIDAD_FOTOS:
            print(f"Ya tienes {contador}/{CANTIDAD_FOTOS} imágenes. Elige [1] si quieres reemplazarlas.")
            return

    faltantes = CANTIDAD_FOTOS - contador
    entrada_lote = input(
        f"¿Cuántos frames tomar de este video? [Enter = {faltantes} para completar {CANTIDAD_FOTOS}]: "
    ).strip()
    if entrada_lote:
        try:
            objetivo_video = max(1, min(faltantes, int(entrada_lote)))
        except ValueError:
            objetivo_video = faltantes
    else:
        objetivo_video = faltantes

    cap = cv.VideoCapture(ruta_video)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video: {ruta_video}")
        return

    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    paso = max(1.0, (total_frames - 1) / objetivo_video) if total_frames > 0 else 4.0

    print("\n" + "-" * 60)
    print(f"Carpeta destino: {carpeta_desastre}")
    print(f"Previas: {contador} | A capturar de este video: {objetivo_video} | Meta: {CANTIDAD_FOTOS}")
    print("Controles:")
    print("  - [ESPACIO]: Pausar / Reanudar video")
    print("  - [ESC]: Salir y guardar progreso")
    print("-" * 60)

    capturadas_sesion = 0
    indice_frame = 0
    siguiente_objetivo = 0
    indice_archivo = contador
    pausado = False
    ultimo_frame = None

    while capturadas_sesion < objetivo_video and contador < CANTIDAD_FOTOS:
        if not pausado:
            ret, frame = cap.read()
            if not ret:
                print("\nFin del video.")
                break

            ultimo_frame = frame

            if indice_frame >= siguiente_objetivo:
                while True:
                    archivo = os.path.join(carpeta_desastre, f"{desastre}_{indice_archivo:04d}.jpg")
                    indice_archivo += 1
                    if not os.path.exists(archivo):
                        break
                cv.imwrite(archivo, frame, [cv.IMWRITE_JPEG_QUALITY, 92])
                contador += 1
                capturadas_sesion += 1
                siguiente_objetivo = int(capturadas_sesion * paso)

            indice_frame += 1

        if ultimo_frame is not None:
            vista = ajustar_para_vista(ultimo_frame)
            color = (0, 165, 255) if pausado else (0, 255, 0)
            texto = f"{desastre}: {contador}/{CANTIDAD_FOTOS}"
            if pausado:
                texto += " [PAUSADO]"
            cv.putText(vista, texto, (20, 40), cv.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
            cv.imshow("Captura de Desastres (RAW)", vista)

        tecla = cv.waitKey(30 if pausado else 1) & 0xFF
        if tecla == 27:  # ESC
            print("\nCaptura detenida por el usuario.")
            break
        elif tecla == ord(" "):  # ESPACIO
            pausado = not pausado

    cap.release()
    cv.destroyAllWindows()

    print("=" * 60)
    print(f"Finalizado para '{desastre}'.")
    print(f"Capturadas en esta sesión: {capturadas_sesion}")
    print(f"Total acumulado en raw: {contador} fotos en {carpeta_desastre}")
    print("=" * 60)


if __name__ == "__main__":
    main()
