import cv2 as cv
import os
import sys

CARPETA_DATASET = os.path.join(os.path.dirname(__file__), "dataset")
MODELO_XML = os.path.join(os.path.dirname(__file__), "01_eigenfaces", "modelo_eigenfaces.xml")

CASCADE_PATH = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_alt2.xml")
if not os.path.exists(CASCADE_PATH):
    CASCADE_PATH = cv.data.haarcascades + "haarcascade_frontalface_alt2.xml"

THRESHOLD = 1500


def main():
    global THRESHOLD

    if not os.path.exists(MODELO_XML):
        print(f"Error: No se encontro el modelo '{MODELO_XML}'")
        sys.exit(1)

    if not os.path.exists(CARPETA_DATASET):
        print(f"Error: Carpeta '{CARPETA_DATASET}' no encontrada.")
        sys.exit(1)

    personas = sorted([
        d for d in os.listdir(CARPETA_DATASET)
        if os.path.isdir(os.path.join(CARPETA_DATASET, d))
    ])

    if not personas:
        print("Error: No se encontraron personas en el dataset.")
        sys.exit(1)

    print("Personas:", personas)

    face_recognizer = cv.face.EigenFaceRecognizer_create()
    face_recognizer.read(MODELO_XML)
    print("Modelo cargado.")

    cascade = cv.CascadeClassifier(CASCADE_PATH)
    if cascade.empty():
        print("Error al cargar Haar Cascade.")
        sys.exit(1)

    print("\nOrigen:")
    print(" [0] Camara web")
    print(" [1] Video")
    opc = input("Opcion (0/1): ").strip()

    if opc == "1":
        video_path = input("Ruta del video: ").strip("\"' ")
        cap = cv.VideoCapture(video_path)
    else:
        cap = cv.VideoCapture(0)

    if not cap.isOpened():
        print("Error: No se pudo abrir la camara o video.")
        sys.exit(1)

    print("Controles: [ESC] Salir | [+] Subir umbral | [-] Bajar umbral")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        rostros = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

        for (x, y, w, h) in rostros:
            roi = cv.resize(gray[y:y+h, x:x+w], (32, 32), interpolation=cv.INTER_AREA)
            label_id, confidence = face_recognizer.predict(roi)

            if confidence < THRESHOLD and label_id < len(personas):
                nombre = personas[label_id]
                color = (0, 255, 0)
                texto = f"{nombre} ({confidence:.0f})"
            else:
                color = (0, 0, 255)
                texto = f"Desconocido ({confidence:.0f})"

            cv.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv.putText(frame, texto, (x, y - 10), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv.LINE_AA)

        cv.putText(frame, f"Umbral: {THRESHOLD}", (15, 25),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv.LINE_AA)

        cv.imshow("Eigenfaces", frame)

        tecla = cv.waitKey(1) & 0xFF
        if tecla == 27:
            break
        elif tecla == ord('+') or tecla == ord('='):
            THRESHOLD += 100
            print(f"Nuevo umbral: {THRESHOLD}")
        elif tecla == ord('-'):
            THRESHOLD = max(100, THRESHOLD - 100)
            print(f"Nuevo umbral: {THRESHOLD}")

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
