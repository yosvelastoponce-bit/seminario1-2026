import cv2
import time
import base64
import json
import re
import threading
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
SUPABASE_HEADERS  = {
    "apikey":        SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type":  "application/json",
    "Prefer":        "return=minimal",
}

# ─────────────────────────────────────────────
#  CONFIGURACIÓN DETECTOR
# ─────────────────────────────────────────────
CONFIDENCE_THRESHOLD  = 0.45
IOU_OVERLAP_THRESHOLD = 0.20
COOLDOWN_ENVIO        = 6      # seg entre envios a Supabase
COOLDOWN_OCR          = 2      # seg entre lecturas OCR por moto

CLASS_PERSON     = 0
CLASS_MOTORCYCLE = 3

COLOR_MOTO    = (255, 140,  0)
COLOR_ALERT   = (  0,   0, 255)
COLOR_NORMAL  = (  0, 200,   0)
COLOR_PLACA   = (  0, 255, 255)
COLOR_LEYENDO = (120, 120, 120)

# ─────────────────────────────────────────────
#  PATRONES DE PLACA PERU
# ─────────────────────────────────────────────
PATRON_LN  = re.compile(r'^[A-Z]{2,3}[-\s]?\d{3,4}$',  re.IGNORECASE)
PATRON_NL  = re.compile(r'^\d{3,4}[-\s]?[A-Z]{2,3}$',  re.IGNORECASE)
PATRON_ANY = re.compile(r'[A-Z]{2,3}[-\s]?\d{3,4}|\d{3,4}[-\s]?[A-Z]{2,3}', re.IGNORECASE)
OCR_MIN_CONF = 0.18

# Zonas de busqueda dentro del bbox de la moto
ZONAS_ROI = [
    (0.55, 1.00, 0.05, 0.95),   # tercio inferior
    (0.70, 1.00, 0.05, 0.95),   # cuarto inferior
    (0.50, 0.85, 0.10, 0.90),   # zona media-baja
    (0.00, 0.30, 0.10, 0.90),   # zona superior (placa delantera)
]

# ═════════════════════════════════════════════
#  INICIALIZAR MODELOS
# ═════════════════════════════════════════════
print("Cargando YOLOv8...")
model = YOLO("yolov8n.pt")

print("Cargando EasyOCR...")
ocr_reader = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)
print("Modelos listos.\n")


# ─────────────────────────────────────────────
#  ESTADO COMPARTIDO — resultados OCR entre hilos
# ─────────────────────────────────────────────
class EstadoOCR:
    def __init__(self):
        self._lock      = threading.Lock()
        self.placas     = {}   # {moto_id: texto}
        self.ultimo_ocr = {}   # {moto_id: timestamp}
        self.hilos      = {}   # {moto_id: Thread} — hilo OCR activo

    def obtener(self, mid):
        with self._lock:
            return self.placas.get(mid)

    def actualizar(self, mid, placa):
        with self._lock:
            if placa:
                self.placas[mid] = placa

    def puede_leer(self, mid, ahora):
        return (ahora - self.ultimo_ocr.get(mid, 0)) >= COOLDOWN_OCR

    def marcar(self, mid, ahora, hilo):
        self.ultimo_ocr[mid] = ahora
        with self._lock:
            self.hilos[mid] = hilo

    def esperar_ocr(self, mid, timeout=2.5):
        """Espera a que termine el hilo OCR de esta moto (max timeout seg)."""
        hilo = None
        with self._lock:
            hilo = self.hilos.get(mid)
        if hilo and hilo.is_alive():
            hilo.join(timeout=timeout)

    def limpiar(self, ids_activos):
        with self._lock:
            for k in list(self.placas.keys()):
                if k not in ids_activos:
                    del self.placas[k]
            for k in list(self.ultimo_ocr.keys()):
                if k not in ids_activos:
                    del self.ultimo_ocr[k]
            for k in list(self.hilos.keys()):
                if k not in ids_activos:
                    del self.hilos[k]

estado = EstadoOCR()


# ─────────────────────────────────────────────
#  GEOMETRIA
# ─────────────────────────────────────────────
def box_area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])

def intersection_area(a, b):
    ix1, iy1 = max(a[0],b[0]), max(a[1],b[1])
    ix2, iy2 = min(a[2],b[2]), min(a[3],b[3])
    return max(0,ix2-ix1) * max(0,iy2-iy1)

def overlap_ratio(person_box, moto_box):
    inter  = intersection_area(person_box, moto_box)
    p_area = box_area(person_box)
    return inter / p_area if p_area > 0 else 0.0

def box_to_dict(box):
    return {"x1":box[0],"y1":box[1],"x2":box[2],"y2":box[3]}


# ─────────────────────────────────────────────
#  DIBUJO
# ─────────────────────────────────────────────
def draw_box(frame, box, label, color):
    x1,y1,x2,y2 = box
    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
    (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1,y1-th-10), (x1+tw+4,y1), color, -1)
    cv2.putText(frame, label, (x1+2,y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

def draw_placa(frame, moto_box, texto, encontrada):
    px, py = moto_box[0], moto_box[3]+28
    color  = COLOR_PLACA if encontrada else COLOR_LEYENDO
    (pw,ph),_ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(frame, (px-2,py-ph-8), (px+pw+10,py+4), (0,0,0), -1)
    cv2.putText(frame, texto, (px+4,py), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)


# ─────────────────────────────────────────────
#  OCR HELPERS
# ─────────────────────────────────────────────
def variantes_roi(roi_color):
    h, w = roi_color.shape[:2]
    if h < 10 or w < 10:
        return []
    scale = max(80/h, 1.0)
    roi   = cv2.resize(roi_color, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
    gris  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4,4))
    gcl   = clahe.apply(gris)
    _, ots = cv2.threshold(gcl, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return [roi, gcl, ots, cv2.bitwise_not(ots)]

def limpiar(texto):
    t = re.sub(r'[^A-Z0-9\-]', '', texto.strip().upper())
    m = re.match(r'^(\d{3,4})-?([A-Z]{2,3})$', t)
    if m:
        return f"{m.group(2)}-{m.group(1)}"
    t = re.sub(r'([A-Z]{2,3})([0-9]{3,4})', r'\1-\2', t)
    return t

def puntuar(texto, conf):
    t  = texto.strip().upper()
    tc = re.sub(r'[^A-Z0-9]', '', t)
    p  = conf
    if 5 <= len(tc) <= 6:    p += 0.30
    if PATRON_LN.match(t):   p += 0.60
    if PATRON_NL.match(t):   p += 0.55
    if PATRON_ANY.search(t): p += 0.20
    if re.search(r'\d{3,4}', tc): p += 0.10
    if re.search(r'[A-Z]{2,3}', tc): p += 0.10
    return p


# ─────────────────────────────────────────────
#  HILO OCR — no bloquea el hilo principal
# ─────────────────────────────────────────────
def hilo_ocr(frame_copia, moto_box, moto_id, fh, fw):
    x1,y1,x2,y2 = moto_box
    mh, mw = y2-y1, x2-x1

    mejor_placa   = None
    mejor_puntaje = 0.0

    for (tf,bf,lf,rf) in ZONAS_ROI:
        ry1 = max(0, int(y1+mh*tf));  ry2 = min(fh, int(y1+mh*bf))
        rx1 = max(0, int(x1+mw*lf));  rx2 = min(fw, int(x1+mw*rf))
        if (ry2-ry1) < 10 or (rx2-rx1) < 20:
            continue
        roi = frame_copia[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            continue

        for v in variantes_roi(roi):
            try:
                res = ocr_reader.readtext(
                    v, detail=1, paragraph=False,
                    allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-',
                    min_size=8, text_threshold=0.4, low_text=0.3,
                )
            except Exception:
                continue
            for (_, texto, conf) in res:
                if conf < OCR_MIN_CONF or len(texto.strip()) < 4:
                    continue
                tl = limpiar(texto)
                pt = puntuar(tl, conf)
                if pt > mejor_puntaje:
                    mejor_puntaje = pt
                    mejor_placa   = tl

    if mejor_puntaje >= 0.35 and mejor_placa:
        print(f"  Placa: {mejor_placa}  (puntaje={mejor_puntaje:.2f})")
        estado.actualizar(moto_id, mejor_placa)


# ─────────────────────────────────────────────
#  SUPABASE — tambien asincrono
# ─────────────────────────────────────────────
def frame_to_base64(frame, moto_box, padding=25):
    h,w = frame.shape[:2]
    x1=max(0,moto_box[0]-padding); y1=max(0,moto_box[1]-padding)
    x2=min(w,moto_box[2]+padding); y2=min(h,moto_box[3]+padding)
    _,buf = cv2.imencode(".jpg", frame[y1:y2,x1:x2], [cv2.IMWRITE_JPEG_QUALITY,72])
    return base64.b64encode(buf).decode("utf-8")

def _enviar(frame, moto_box, moto_conf, riders, placa):
    p1_box,p1_conf = riders[0]
    p2_box,p2_conf = riders[1]
    payload = {
        "num_personas":   len(riders),
        "confianza_moto": round(float(moto_conf),4),
        "confianza_p1":   round(float(p1_conf),4),
        "confianza_p2":   round(float(p2_conf),4),
        "bbox_moto":      box_to_dict(moto_box),
        "bbox_persona1":  box_to_dict(p1_box),
        "bbox_persona2":  box_to_dict(p2_box),
        "imagen_base64":  frame_to_base64(frame, moto_box),
        "placa":          placa,
    }
    try:
        r = requests.post(SUPABASE_ENDPOINT, headers=SUPABASE_HEADERS,
                          data=json.dumps(payload), timeout=5)
        tag = "OK" if r.status_code in (200,201) else "ERR"
        print(f"  Supabase {tag} {r.status_code} — placa: {placa or 'sin placa'}")
    except Exception as e:
        print(f"  Supabase error: {e}")

def enviar_async(frame, moto_box, moto_conf, riders, placa):
    threading.Thread(
        target=_enviar,
        args=(frame.copy(), moto_box, moto_conf, riders, placa),
        daemon=True
    ).start()


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("No se pudo abrir la camara.")
        return

    capture.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    print("Detector iniciado. Presiona 'q' para salir.")
    print("OCR y Supabase corren en hilos separados — sin congelamiento\n")

    ultimo_envio = 0.0

    while True:
        ret, frame = capture.read()
        if not ret:
            break

        fh, fw = frame.shape[:2]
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

        ahora = time.time()
        alerta_activa = False
        ids_activos   = set(range(len(motos)))

        for moto_idx, (moto_box, moto_conf) in enumerate(motos):

            riders = [
                (pb,pc) for pb,pc in persons
                if overlap_ratio(pb, moto_box) >= IOU_OVERLAP_THRESHOLD
            ]

            draw_box(frame, moto_box, f"Moto {moto_conf:.2f}", COLOR_MOTO)

            # Lanzar hilo OCR si pasó el cooldown (no bloquea)
            if estado.puede_leer(moto_idx, ahora):
                t_ocr = threading.Thread(
                    target=hilo_ocr,
                    args=(frame.copy(), moto_box, moto_idx, fh, fw),
                    daemon=True
                )
                estado.marcar(moto_idx, ahora, t_ocr)
                t_ocr.start()

            # Mostrar resultado OCR actual (puede ser del frame anterior — no importa)
            placa_actual = estado.obtener(moto_idx)
            if placa_actual:
                draw_placa(frame, moto_box, f"PLACA: {placa_actual}", True)
            else:
                draw_placa(frame, moto_box, "PLACA: leyendo...", False)

            if not riders:
                continue

            color = COLOR_ALERT if len(riders) >= 2 else COLOR_NORMAL
            for pb, pc in riders:
                draw_box(frame, pb, f"Persona {pc:.2f}", color)

            if len(riders) >= 2:
                alerta_activa = True

                txt = f"!!! {len(riders)} PERSONAS EN MOTO"
                (bw,bh),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 0.85, 2)
                mx,my = moto_box[0], max(moto_box[1]-36, 0)
                cv2.rectangle(frame,(mx,my),(mx+bw+10,my+bh+12),(0,0,200),-1)
                cv2.putText(frame,txt,(mx+5,my+bh+4),
                            cv2.FONT_HERSHEY_DUPLEX,0.85,(255,255,255),2)

                if ahora - ultimo_envio >= COOLDOWN_ENVIO:
                    ultimo_envio = ahora
                    # Si el hilo OCR sigue corriendo, esperar hasta 2.5s
                    # para capturar la placa antes de enviar a Supabase
                    estado.esperar_ocr(moto_idx, timeout=2.5)
                    placa_envio = estado.obtener(moto_idx)
                    print(f"  Enviando — placa: {placa_envio or 'sin placa'}")
                    enviar_async(frame, moto_box, moto_conf, riders[:2], placa_envio)

        estado.limpiar(ids_activos)

        # HUD
        txt_hud  = "ALERTA ACTIVA" if alerta_activa else "Monitoreando..."
        col_hud  = (0,0,255) if alerta_activa else (0,220,100)
        cv2.putText(frame, txt_hud, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col_hud, 2)
        cv2.putText(frame, f"Motos:{len(motos)} Personas:{len(persons)}", (10,55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

        cv2.imshow("MotoWatch - Tiempo Real", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()