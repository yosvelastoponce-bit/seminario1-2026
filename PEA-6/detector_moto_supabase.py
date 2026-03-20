import cv2
import time
import base64
import json
import re
import requests
import numpy as np
from ultralytics import YOLO
import easyocr

# ─────────────────────────────────────────────
#  CONFIGURACIÓN SUPABASE
# ─────────────────────────────────────────────
SUPABASE_URL = "https://vvsbwpjxwdpzuepwccug.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ2c2J3cGp4d2RwenVlcHdjY3VnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzI3NDQ0MTksImV4cCI6MjA4ODMyMDQxOX0.Jp5Eig_KtEkl5U-pFJMbTp1Eo55d-45OZi6j0Wr_GCI"

SUPABASE_ENDPOINT = f"{SUPABASE_URL}/rest/v1/detecciones_moto"
SUPABASE_HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
    "Prefer": "return=minimal",
}

# ─────────────────────────────────────────────
#  CONFIGURACIÓN DETECTOR
# ─────────────────────────────────────────────
CONFIDENCE_THRESHOLD  = 0.45
IOU_OVERLAP_THRESHOLD = 0.20
COOLDOWN_SEGUNDOS     = 5

CLASS_PERSON     = 0
CLASS_MOTORCYCLE = 3

COLOR_MOTO    = (255, 140, 0)
COLOR_ALERT   = (0, 0, 255)
COLOR_NORMAL  = (0, 200, 0)
COLOR_PLACA   = (0, 255, 255)

# ─────────────────────────────────────────────
#  CONFIGURACIÓN OCR
# ─────────────────────────────────────────────
PATRON_PLACA_PERU = re.compile(r'[A-Z]{2,3}[-\s]?\d{3,4}', re.IGNORECASE)
OCR_CONFIDENCE_MIN = 0.35

PLACA_ROI_TOP   = 0.60
PLACA_ROI_LEFT  = 0.10
PLACA_ROI_RIGHT = 0.90


# ═════════════════════════════════════════════
#  INICIALIZAR MODELOS (una sola vez)
# ═════════════════════════════════════════════
print("⏳ Cargando YOLOv8...")
model = YOLO("yolov8n.pt")

print("⏳ Cargando EasyOCR (primera vez descarga ~100MB)...")
ocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
print("✅ Modelos listos.")


# ─────────────────────────────────────────────
#  GEOMETRÍA
# ─────────────────────────────────────────────
def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)

def intersection_area(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)

def overlap_ratio(person_box, moto_box):
    inter  = intersection_area(person_box, moto_box)
    p_area = box_area(person_box)
    return inter / p_area if p_area > 0 else 0.0

def box_to_dict(box):
    return {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}


# ─────────────────────────────────────────────
#  DIBUJO
# ─────────────────────────────────────────────
def draw_box(frame, box, label, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


# ─────────────────────────────────────────────
#  PREPROCESAR ROI PARA MEJOR OCR
# ─────────────────────────────────────────────
def preprocesar_placa(roi):
    h, w = roi.shape[:2]
    if h < 60:
        scale = 60 / h
        roi = cv2.resize(roi, (int(w * scale), 60), interpolation=cv2.INTER_CUBIC)
    gris    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe   = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    gris    = clahe.apply(gris)
    binaria = cv2.adaptiveThreshold(
        gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    kernel  = np.ones((2, 2), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)
    return binaria


# ─────────────────────────────────────────────
#  LEER PLACA — se llama para CUALQUIER moto
# ─────────────────────────────────────────────
def leer_placa(frame, moto_box):
    x1, y1, x2, y2 = moto_box
    moto_h = y2 - y1
    moto_w = x2 - x1

    roi_y1 = int(y1 + moto_h * PLACA_ROI_TOP)
    roi_y2 = y2
    roi_x1 = int(x1 + moto_w * PLACA_ROI_LEFT)
    roi_x2 = int(x1 + moto_w * PLACA_ROI_RIGHT)

    if (roi_y2 - roi_y1) < 10 or (roi_x2 - roi_x1) < 20:
        return None

    roi_color = frame[roi_y1:roi_y2, roi_x1:roi_x2]
    if roi_color.size == 0:
        return None

    roi_proc = preprocesar_placa(roi_color)

    try:
        resultados = ocr_reader.readtext(roi_proc, detail=1, paragraph=False)
    except Exception as e:
        print(f"⚠️  OCR error: {e}")
        return None

    mejor_placa = None
    mejor_conf  = 0.0

    for (coords, texto, conf) in resultados:
        if conf < OCR_CONFIDENCE_MIN:
            continue
        texto_limpio = texto.strip().upper().replace(' ', '-')
        match = PATRON_PLACA_PERU.search(texto_limpio)
        if match and conf > mejor_conf:
            mejor_placa = match.group().upper()
            mejor_conf  = conf
            continue
        solo_alfanum = re.sub(r'[^A-Z0-9]', '', texto_limpio)
        if 5 <= len(solo_alfanum) <= 8 and conf > mejor_conf * 0.8:
            if mejor_placa is None:
                mejor_placa = solo_alfanum
                mejor_conf  = conf

    return mejor_placa


# ─────────────────────────────────────────────
#  RECORTE → BASE64
# ─────────────────────────────────────────────
def frame_to_base64(frame, moto_box, padding=20):
    h, w = frame.shape[:2]
    x1 = max(0, moto_box[0] - padding)
    y1 = max(0, moto_box[1] - padding)
    x2 = min(w, moto_box[2] + padding)
    y2 = min(h, moto_box[3] + padding)
    crop = frame[y1:y2, x1:x2]
    _, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf).decode("utf-8")


# ─────────────────────────────────────────────
#  ENVIAR A SUPABASE
# ─────────────────────────────────────────────
def enviar_a_supabase(frame, moto_box, moto_conf, riders, placa):
    p1_box, p1_conf = riders[0]
    p2_box, p2_conf = riders[1]

    imagen_b64 = frame_to_base64(frame, moto_box)

    payload = {
        "num_personas":   len(riders),
        "confianza_moto": round(moto_conf, 4),
        "confianza_p1":   round(float(p1_conf), 4),
        "confianza_p2":   round(float(p2_conf), 4),
        "bbox_moto":      box_to_dict(moto_box),
        "bbox_persona1":  box_to_dict(p1_box),
        "bbox_persona2":  box_to_dict(p2_box),
        "imagen_base64":  imagen_b64,
        "placa":          placa,
    }

    try:
        resp = requests.post(
            SUPABASE_ENDPOINT,
            headers=SUPABASE_HEADERS,
            data=json.dumps(payload),
            timeout=5,
        )
        if resp.status_code in (200, 201):
            placa_str = placa if placa else "no detectada"
            print(f"✅ Enviado a Supabase — placa: {placa_str} (HTTP {resp.status_code})")
        else:
            print(f"⚠️  Supabase {resp.status_code}: {resp.text}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Error conexión Supabase: {e}")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("❌ No se pudo abrir la cámara.")
        return

    print("✅ Detector iniciado. Presiona 'q' para salir.")

    ultimo_envio = 0.0          # cooldown para envío a Supabase (2+ personas)
    ultimo_ocr   = {}           # {moto_idx: timestamp} cooldown OCR por moto

    while True:
        ret, frame = capture.read()
        if not ret:
            break

        results = model(frame, verbose=False)

        motos, persons = [], []
        for res in results:
            for box_obj in res.boxes:
                conf   = float(box_obj.conf[0])
                cls_id = int(box_obj.cls[0])
                if conf < CONFIDENCE_THRESHOLD:
                    continue
                coords = tuple(map(int, box_obj.xyxy[0]))
                if   cls_id == CLASS_MOTORCYCLE: motos.append((coords, conf))
                elif cls_id == CLASS_PERSON:     persons.append((coords, conf))

        alerta_activa = False
        ahora = time.time()

        for moto_idx, (moto_box, moto_conf) in enumerate(motos):

            riders = [
                (pb, pc) for pb, pc in persons
                if overlap_ratio(pb, moto_box) >= IOU_OVERLAP_THRESHOLD
            ]

            # ── Dibujar moto ─────────────────────────────────────────
            draw_box(frame, moto_box, f"Moto {moto_conf:.2f}", COLOR_MOTO)

            # ── OCR de placa para CUALQUIER moto con cooldown ─────────
            if ahora - ultimo_ocr.get(moto_idx, 0) >= COOLDOWN_SEGUNDOS:
                placa = leer_placa(frame, moto_box)
                ultimo_ocr[moto_idx] = ahora
            else:
                placa = None  # en cooldown, no releer

            # Mostrar placa debajo del bbox siempre, independiente de personas
            if placa:
                placa_label = f"PLACA: {placa}"
                placa_color = COLOR_PLACA
            else:
                placa_label = "PLACA: leyendo..."
                placa_color = (120, 120, 120)

            px, py = moto_box[0], moto_box[3] + 25
            (pw, ph), _ = cv2.getTextSize(placa_label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame, (px, py - ph - 6), (px + pw + 8, py + 4), (0, 0, 0), -1)
            cv2.putText(frame, placa_label, (px + 4, py),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, placa_color, 2)

            # ── Si no hay personas en la moto, no seguir ─────────────
            if not riders:
                continue

            # ── Dibujar personas ──────────────────────────────────────
            color = COLOR_ALERT if len(riders) >= 2 else COLOR_NORMAL
            for pb, pc in riders:
                draw_box(frame, pb, f"Persona {pc:.2f}", color)

            # ── Alerta y envío a Supabase solo si hay 2+ personas ─────
            if len(riders) >= 2:
                alerta_activa = True

                txt = f"!!! {len(riders)} PERSONAS EN MOTO"
                (bw, bh), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
                mx, my = moto_box[0], max(moto_box[1] - 35, 0)
                cv2.rectangle(frame, (mx, my), (mx + bw + 10, my + bh + 12), (0, 0, 200), -1)
                cv2.putText(frame, txt, (mx + 5, my + bh + 4),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)

                if ahora - ultimo_envio >= COOLDOWN_SEGUNDOS:
                    # Aprovechar la placa ya leída; si estaba en cooldown, releer
                    placa_envio = placa if placa else leer_placa(frame, moto_box)
                    enviar_a_supabase(frame, moto_box, moto_conf, riders[:2], placa_envio)
                    ultimo_envio = ahora

        # HUD
        estado       = "ALERTA ACTIVA" if alerta_activa else "Monitoreando..."
        color_estado = (0, 0, 255) if alerta_activa else (0, 220, 100)
        cv2.putText(frame, estado, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_estado, 2)
        cv2.putText(frame, f"Cooldown OCR: {COOLDOWN_SEGUNDOS}s", (10, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Detector - Moto + OCR Placa + 2 Personas", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()