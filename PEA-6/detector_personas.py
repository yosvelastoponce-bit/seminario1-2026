import cv2
from ultralytics import YOLO

# ─────────────────────────────────────────────
#  CONFIGURACIÓN
# ─────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.45
IOU_OVERLAP_THRESHOLD = 0.20   # % mínimo de solape persona-moto para considerarla "sobre la moto"

# IDs de clases en COCO
CLASS_PERSON     = 0
CLASS_MOTORCYCLE = 3

# Colores BGR
COLOR_MOTO    = (255, 140, 0)   # naranja
COLOR_ALERT   = (0, 0, 255)     # rojo  → 2 personas en moto
COLOR_NORMAL  = (0, 200, 0)     # verde → 1 persona en moto


# ─────────────────────────────────────────────
#  UTILIDADES DE GEOMETRÍA
# ─────────────────────────────────────────────
def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection_area(boxA, boxB):
    ix1 = max(boxA[0], boxB[0])
    iy1 = max(boxA[1], boxB[1])
    ix2 = min(boxA[2], boxB[2])
    iy2 = min(boxA[3], boxB[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def overlap_ratio(person_box, moto_box):
    """Fracción del área de la persona que solapa con la moto."""
    inter = intersection_area(person_box, moto_box)
    p_area = box_area(person_box)
    if p_area == 0:
        return 0.0
    return inter / p_area


def draw_box(frame, box, label, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


# ─────────────────────────────────────────────
#  PROGRAMA PRINCIPAL
# ─────────────────────────────────────────────
def main():
    model   = YOLO("yolov8n.pt")
    capture = cv2.VideoCapture(0)

    if not capture.isOpened():
        print("❌ No se pudo abrir la cámara.")
        return

    print("✅ Detector iniciado. Presiona 'q' para salir.")

    while True:
        ret, frame = capture.read()
        if not ret:
            break

        results = model(frame, verbose=False)

        # ── Recopilar detecciones por clase ──────────────────────────
        motos   = []   # list of (box, conf)
        persons = []   # list of (box, conf)

        for res in results:
            for box_obj in res.boxes:
                conf   = float(box_obj.conf[0])
                cls_id = int(box_obj.cls[0])

                if conf < CONFIDENCE_THRESHOLD:
                    continue

                coords = tuple(map(int, box_obj.xyxy[0]))

                if cls_id == CLASS_MOTORCYCLE:
                    motos.append((coords, conf))
                elif cls_id == CLASS_PERSON:
                    persons.append((coords, conf))

        # ── Para cada moto, buscar personas que solapen ──────────────
        for moto_box, moto_conf in motos:
            riders = []

            for person_box, person_conf in persons:
                ratio = overlap_ratio(person_box, moto_box)
                if ratio >= IOU_OVERLAP_THRESHOLD:
                    riders.append((person_box, person_conf))

            # Dibujar la moto
            moto_label = f"Moto {moto_conf:.2f}"
            draw_box(frame, moto_box, moto_label, COLOR_MOTO)

            # Solo nos interesa cuando hay personas EN la moto
            if len(riders) == 0:
                continue   # ← sin personas en la moto → no mostrar nada más

            # Elegir color según cantidad de ocupantes
            color = COLOR_ALERT if len(riders) >= 2 else COLOR_NORMAL

            for person_box, person_conf in riders:
                person_label = f"Persona {person_conf:.2f}"
                draw_box(frame, person_box, person_label, color)

            # ── Banner de alerta cuando hay 2 o más personas ─────────
            if len(riders) >= 2:
                alert_text = f"⚠ {len(riders)} PERSONAS EN MOTO"
                (bw, bh), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
                mx, my = moto_box[0], max(moto_box[1] - 35, 0)
                cv2.rectangle(frame, (mx, my), (mx + bw + 10, my + bh + 12), (0, 0, 200), -1)
                cv2.putText(frame, alert_text, (mx + 5, my + bh + 4),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)

        # ── HUD info ─────────────────────────────────────────────────
        cv2.putText(frame, "Detector: 2 personas en moto", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Detector - 2 Personas en Moto", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()