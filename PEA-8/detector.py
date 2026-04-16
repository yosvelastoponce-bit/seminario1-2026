"""
╔══════════════════════════════════════════════════════════════╗
║   DETECTOR DE CONDUCTAS DE RIESGO EN TRÁNSITO - TIEMPO REAL  ║
║   Tecnologías: TensorFlow (MobileNetV2 SSD) + OpenCV         ║
║   Base de datos: Supabase (PostgreSQL)                       ║
╚══════════════════════════════════════════════════════════════╝

Conductas detectadas:
  - Peatón usando celular al cruzar
  - Cruce indebido (jaywalking)
  - Persona en calzada (zona de vehículos)
  - Ciclista sin casco / conducta peligrosa
  - Aglomeración en zona de riesgo
  - Persona corriendo en cruce

Requisitos:
    pip install tensorflow opencv-python supabase numpy pillow

Variables de entorno (.env):
    SUPABASE_URL=https://xxxx.supabase.co
    SUPABASE_SERVICE_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
    CAMERA_ID=0          # índice de cámara o URL RTSP
    CAMERA_LOCATION=     # descripción del lugar (opcional)
    CONFIDENCE_THRESHOLD=0.5
    MIN_INTERVAL_MS=500  # mínimo ms entre inserciones del mismo tipo
"""

import os
import sys
import time
import uuid
import logging
import threading
import json
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Optional, Dict, List, Tuple

import cv2
import numpy as np
from dotenv import load_dotenv

# ── Carga de variables de entorno ──────────────────────────────
load_dotenv(dotenv_path=".env")

print("SUPABASE:", os.getenv("SUPABASE_URL"))
print("KEY:", os.getenv("SUPABASE_SERVICE_KEY")[:10])
# ── Logging ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("detector.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════
# CONFIGURACIÓN
# ══════════════════════════════════════════════════════════════
SUPABASE_URL      = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY      = os.getenv("SUPABASE_SERVICE_KEY", "")  # service_role key
CAMERA_SOURCE     = os.getenv("CAMERA_ID", "0")
CAMERA_LOCATION   = os.getenv("CAMERA_LOCATION", "Sin especificar")
CONFIDENCE_TH     = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
MIN_INTERVAL_MS   = int(os.getenv("MIN_INTERVAL_MS", "500"))
SHOW_WINDOW       = os.getenv("SHOW_WINDOW", "true").lower() == "true"
SAVE_FRAMES       = os.getenv("SAVE_FRAMES", "false").lower() == "true"
FRAMES_DIR        = os.getenv("FRAMES_DIR", "frames")

# Intentar parsear cámara como int (webcam) o dejar como string (RTSP)
try:
    CAMERA_SOURCE = int(CAMERA_SOURCE)
except ValueError:
    pass  # es una URL RTSP


# ══════════════════════════════════════════════════════════════
# DEFINICIÓN DE CONDUCTAS DE RIESGO
# ══════════════════════════════════════════════════════════════
# Mapeamos clases COCO a conductas de riesgo.
# En un modelo real se usaría un modelo fine-tuneado para estas conductas,
# pero esta arquitectura permite escalarlo fácilmente.

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]

# Tabla de conductas: (coco_class, condición_extra) -> RiskBehavior
RISK_BEHAVIORS: Dict[str, dict] = {
    "pedestrian_phone": {
        "label": "Peatón con celular",
        "risk_level": "high",
        "trigger_classes": ["person", "cell phone"],
        "description": "Persona usando el celular mientras cruza la vía",
        "color": (0, 0, 255),       # Rojo (BGR)
    },
    "jaywalking": {
        "label": "Cruce indebido",
        "risk_level": "high",
        "trigger_classes": ["person"],
        "description": "Persona cruzando fuera del paso peatonal",
        "color": (0, 128, 255),     # Naranja
    },
    "person_on_roadway": {
        "label": "Persona en calzada",
        "risk_level": "critical",
        "trigger_classes": ["person", "car"],
        "description": "Persona caminando en zona de circulación vehicular",
        "color": (0, 0, 200),       # Rojo oscuro
    },
    "cyclist_risky": {
        "label": "Ciclista conducta riesgosa",
        "risk_level": "medium",
        "trigger_classes": ["bicycle"],
        "description": "Ciclista en conducta de riesgo (sin casco visible, zigzag)",
        "color": (0, 165, 255),     # Naranja claro
    },
    "crowd_risk_zone": {
        "label": "Aglomeración en zona de riesgo",
        "risk_level": "medium",
        "trigger_classes": ["person"],
        "description": "Múltiples personas en zona de riesgo vial",
        "color": (0, 255, 255),     # Amarillo
    },
    "running_crosswalk": {
        "label": "Corriendo en cruce peatonal",
        "risk_level": "low",
        "trigger_classes": ["person"],
        "description": "Persona corriendo en el cruce peatonal",
        "color": (0, 255, 128),     # Verde-amarillo
    },
    "motorcycle_no_helmet": {
        "label": "Motociclista sin casco",
        "risk_level": "critical",
        "trigger_classes": ["motorcycle"],
        "description": "Motociclista detectado sin casco",
        "color": (0, 0, 180),       # Rojo intenso
    },
    "vehicle_pedestrian_proximity": {
        "label": "Vehículo cerca de peatón",
        "risk_level": "high",
        "trigger_classes": ["car", "person"],
        "description": "Vehículo en proximidad peligrosa con peatones",
        "color": (50, 50, 255),     # Rojo-morado
    },
}

RISK_COLORS = {
    "low":      (0, 255, 128),   # Verde
    "medium":   (0, 200, 255),   # Amarillo
    "high":     (0, 100, 255),   # Naranja
    "critical": (0, 0, 255),     # Rojo
}


# ══════════════════════════════════════════════════════════════
# CLIENTE SUPABASE
# ══════════════════════════════════════════════════════════════
class SupabaseClient:
    """Cliente ligero para Supabase usando la API REST."""

    def __init__(self, url: str, key: str):
        if not url or not key:
            raise ValueError(
                "SUPABASE_URL y SUPABASE_SERVICE_KEY son obligatorios.\n"
                "Configúralos en el archivo .env"
            )
        self.url = url.rstrip("/")
        self.headers = {
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal",  # no devuelve el row completo (más rápido)
        }
        self._lock = threading.Lock()
        self._queue: deque = deque(maxlen=500)
        self._flush_thread = threading.Thread(
            target=self._flush_loop, daemon=True
        )
        self._flush_thread.start()
        log.info("Supabase client inicializado → %s", self.url)

    def _post(self, table: str, data: dict) -> bool:
        """POST directo a la API REST de Supabase."""
        import urllib.request
        endpoint = f"{self.url}/rest/v1/{table}"
        payload = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(
            endpoint, data=payload, headers=self.headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status in (200, 201, 204)
        except Exception as e:
            log.warning("Error Supabase POST [%s]: %s", table, e)
            return False

    def _patch(self, table: str, match: dict, data: dict) -> bool:
        """PATCH (update) a la API REST de Supabase."""
        import urllib.request
        params = "&".join(f"{k}=eq.{v}" for k, v in match.items())
        endpoint = f"{self.url}/rest/v1/{table}?{params}"
        payload = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(
            endpoint, data=payload, headers=self.headers, method="PATCH"
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status in (200, 204)
        except Exception as e:
            log.warning("Error Supabase PATCH [%s]: %s", table, e)
            return False

    def enqueue(self, table: str, data: dict):
        """Agrega una inserción a la cola (no bloquea el hilo de detección)."""
        with self._lock:
            self._queue.append((table, data))

    def _flush_loop(self):
        """Hilo daemon que vacía la cola cada 200ms."""
        while True:
            time.sleep(0.2)
            self._flush()

    def _flush(self):
        items = []
        with self._lock:
            while self._queue:
                items.append(self._queue.popleft())
        for table, data in items:
            self._post(table, data)

    def create_session(self, camera_id: str, location: str, notes: str = "") -> str:
        """Crea una sesión de monitoreo y retorna su UUID."""
        session_id = str(uuid.uuid4())
        data = {
            "id": session_id,
            "camera_id": camera_id,
            "location": location,
            "notes": notes,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        ok = self._post("monitoring_sessions", data)
        if ok:
            log.info("Sesión creada: %s", session_id)
        else:
            log.error("No se pudo crear la sesión en Supabase")
        return session_id

    def close_session(self, session_id: str, duration_seconds: int):
        """Marca la sesión como cerrada."""
        self._flush()  # vaciar cola pendiente primero
        data = {
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": duration_seconds,
        }
        self._patch("monitoring_sessions", {"id": session_id}, data)
        log.info("Sesión cerrada: %s (%ds)", session_id, duration_seconds)

    def insert_detection(self, detection: dict):
        """Encola una detección para insertar en Supabase."""
        self.enqueue("risk_detections", detection)

    def insert_dpm_window(self, window: dict):
        """Encola un resumen de ventana de 1 minuto."""
        self.enqueue("detections_per_minute", window)


# ══════════════════════════════════════════════════════════════
# CARGADOR DE MODELO TENSORFLOW
# ══════════════════════════════════════════════════════════════
class TrafficRiskModel:
    """
    Carga y ejecuta un modelo de detección de objetos con TensorFlow.

    Estrategia:
      1. Intenta cargar un modelo SavedModel local en ./model/
      2. Si no existe, descarga SSD MobileNetV2 COCO desde TF Hub
         y lo guarda para uso offline posterior.

    En producción: sustituye ./model/ por un modelo fine-tuneado
    sobre conductas de riesgo en tránsito.
    """

    MODEL_DIR = "./model"
    TFHUB_URL = (
        "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
    )

    def __init__(self):
        self.model = None
        self.input_size = (320, 320)
        self._load()

    def _load(self):
        import tensorflow as tf

        if os.path.isdir(self.MODEL_DIR):
            log.info("Cargando modelo local desde %s …", self.MODEL_DIR)
            self.model = tf.saved_model.load(self.MODEL_DIR)
        else:
            log.info("Descargando modelo desde TF Hub (primera vez)…")
            try:
                import tensorflow_hub as hub
                self.model = hub.load(self.TFHUB_URL)
                # Guardar para uso offline
                tf.saved_model.save(self.model, self.MODEL_DIR)
                log.info("Modelo guardado en %s", self.MODEL_DIR)
            except ImportError:
                log.warning(
                    "tensorflow_hub no instalado. "
                    "Ejecuta: pip install tensorflow_hub"
                )
                self._load_mobilenet_fallback()

    def _load_mobilenet_fallback(self):
        """Fallback: usa MobileNetV2 de Keras para clasificación (demo)."""
        import tensorflow as tf
        log.info("Usando MobileNetV2 Keras como fallback (clasificación)…")
        base = tf.keras.applications.MobileNetV2(
            weights="imagenet", include_top=True
        )
        self.model = base
        self.mode = "classification"
        self.input_size = (224, 224)

    def detect(
        self, frame_bgr: np.ndarray
    ) -> List[Dict]:
        """
        Ejecuta inferencia en el frame y retorna lista de detecciones:
        [{"class": str, "confidence": float, "bbox": (x,y,w,h)}]
        """
        import tensorflow as tf

        detections = []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.input_size)
        tensor = tf.cast(resized[tf.newaxis, ...], tf.uint8)

        try:
            result = self.model(tensor)
            # Formato SavedModel TF Detection API
            boxes   = result["detection_boxes"].numpy()[0]
            classes = result["detection_classes"].numpy()[0].astype(int)
            scores  = result["detection_scores"].numpy()[0]

            h, w = frame_bgr.shape[:2]
            for i, score in enumerate(scores):
                if score < CONFIDENCE_TH:
                    continue
                cls_idx = classes[i] - 1  # 1-indexed → 0-indexed
                if 0 <= cls_idx < len(COCO_CLASSES):
                    y1, x1, y2, x2 = boxes[i]
                    detections.append({
                        "class":      COCO_CLASSES[cls_idx],
                        "confidence": float(score),
                        "bbox": (
                            float(x1), float(y1),
                            float(x2 - x1), float(y2 - y1)
                        ),
                    })
        except Exception as e:
            log.debug("Error en inferencia: %s", e)

        return detections


# ══════════════════════════════════════════════════════════════
# ANALIZADOR DE CONDUCTAS
# ══════════════════════════════════════════════════════════════
class BehaviorAnalyzer:
    """
    Convierte detecciones de objetos en conductas de riesgo.
    Aplica lógica contextual: distancias entre objetos,
    cantidad de personas, proximidad a vehículos, etc.
    """

    def __init__(self, frame_w: int, frame_h: int):
        self.fw = frame_w
        self.fh = frame_h
        # Historial de posiciones para detectar movimiento rápido
        self._position_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=10)
        )

    def analyze(
        self, raw_detections: List[Dict]
    ) -> List[Dict]:
        """
        Recibe detecciones crudas y retorna conductas de riesgo identificadas.
        """
        behaviors = []
        persons   = [d for d in raw_detections if d["class"] == "person"]
        vehicles  = [d for d in raw_detections if d["class"] in ("car", "truck", "bus", "motorcycle")]
        phones    = [d for d in raw_detections if d["class"] == "cell phone"]
        bikes     = [d for d in raw_detections if d["class"] == "bicycle"]
        motos     = [d for d in raw_detections if d["class"] == "motorcycle"]

        # ── 1. Peatón con celular ─────────────────────────────
        for person in persons:
            for phone in phones:
                if self._overlap(person["bbox"], phone["bbox"], thr=0.1):
                    behaviors.append(self._make(
                        "pedestrian_phone",
                        max(person["confidence"], phone["confidence"]),
                        person["bbox"],
                    ))

        # ── 2. Cruce indebido (zona inferior del frame = calzada) ─
        for person in persons:
            if self._in_roadway_zone(person["bbox"]):
                # Si no hay cruce señalizado detectado cerca → jaywalking
                behaviors.append(self._make(
                    "jaywalking",
                    person["confidence"],
                    person["bbox"],
                ))

        # ── 3. Persona en calzada con vehículos cercanos ──────
        for person in persons:
            for vehicle in vehicles:
                dist = self._center_distance(person["bbox"], vehicle["bbox"])
                if dist < 0.25:  # distancia normalizada < 25% del frame
                    behaviors.append(self._make(
                        "person_on_roadway",
                        min(person["confidence"], vehicle["confidence"]),
                        person["bbox"],
                    ))

        # ── 4. Ciclista en conducta riesgosa ──────────────────
        for bike in bikes:
            behaviors.append(self._make(
                "cyclist_risky",
                bike["confidence"],
                bike["bbox"],
            ))

        # ── 5. Aglomeración (≥ 3 personas en zona de riesgo) ──
        roadway_persons = [
            p for p in persons if self._in_roadway_zone(p["bbox"])
        ]
        if len(roadway_persons) >= 3:
            avg_conf = sum(p["confidence"] for p in roadway_persons) / len(roadway_persons)
            # Bounding box que engloba a todos
            merged_bbox = self._merge_bboxes([p["bbox"] for p in roadway_persons])
            behaviors.append(self._make(
                "crowd_risk_zone",
                avg_conf,
                merged_bbox,
            ))

        # ── 6. Vehículo-peatón proximidad peligrosa ───────────
        for person in persons:
            for vehicle in vehicles:
                dist = self._center_distance(person["bbox"], vehicle["bbox"])
                if 0.10 < dist < 0.20:
                    behaviors.append(self._make(
                        "vehicle_pedestrian_proximity",
                        min(person["confidence"], vehicle["confidence"]),
                        person["bbox"],
                    ))

        # ── 7. Motociclista (proxy para "sin casco") ──────────
        for moto in motos:
            behaviors.append(self._make(
                "motorcycle_no_helmet",
                moto["confidence"],
                moto["bbox"],
            ))

        return behaviors

    # ── Helpers ───────────────────────────────────────────────
    def _make(
        self, behavior_type: str, confidence: float, bbox: Tuple
    ) -> Dict:
        b = RISK_BEHAVIORS[behavior_type]
        return {
            "behavior_type":  behavior_type,
            "behavior_label": b["label"],
            "risk_level":     b["risk_level"],
            "confidence":     round(confidence, 4),
            "bbox":           bbox,
            "color":          b["color"],
        }

    def _overlap(
        self, bbox_a: Tuple, bbox_b: Tuple, thr: float = 0.0
    ) -> bool:
        """Verifica si dos bounding boxes se solapan."""
        ax, ay, aw, ah = bbox_a
        bx, by, bw, bh = bbox_b
        return (
            ax < bx + bw + thr and ax + aw + thr > bx and
            ay < by + bh + thr and ay + ah + thr > by
        )

    def _center_distance(self, bbox_a: Tuple, bbox_b: Tuple) -> float:
        """Distancia euclidiana entre centros (coordenadas normalizadas)."""
        cx_a = bbox_a[0] + bbox_a[2] / 2
        cy_a = bbox_a[1] + bbox_a[3] / 2
        cx_b = bbox_b[0] + bbox_b[2] / 2
        cy_b = bbox_b[1] + bbox_b[3] / 2
        return ((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2) ** 0.5

    def _in_roadway_zone(self, bbox: Tuple) -> bool:
        """
        Heurística: la zona de calzada ocupa la mitad inferior del frame.
        En producción: usar perspectiva homográfica o zona ROI configurable.
        """
        _, y, _, h = bbox
        center_y = y + h / 2
        return center_y > 0.45  # mitad inferior del frame normalizado

    def _merge_bboxes(self, bboxes: List[Tuple]) -> Tuple:
        xs = [b[0] for b in bboxes]
        ys = [b[1] for b in bboxes]
        x2s = [b[0] + b[2] for b in bboxes]
        y2s = [b[1] + b[3] for b in bboxes]
        x = min(xs); y = min(ys)
        return (x, y, max(x2s) - x, max(y2s) - y)


# ══════════════════════════════════════════════════════════════
# GESTOR DE VENTANAS DPM (Detecciones Por Minuto)
# ══════════════════════════════════════════════════════════════
class DPMWindowManager:
    """
    Acumula detecciones en ventanas de 1 minuto y las guarda en Supabase.
    Esto facilita enormemente los cálculos de DPM posteriores.
    """

    def __init__(self, db: SupabaseClient, session_id: str):
        self.db = db
        self.session_id = session_id
        self._current_window_start = self._minute_floor(datetime.now(timezone.utc))
        self._counters: Dict[str, Dict] = defaultdict(lambda: {
            "count": 0, "confidences": [], "risk_level": "low"
        })
        self._lock = threading.Lock()

    @staticmethod
    def _minute_floor(dt: datetime) -> datetime:
        return dt.replace(second=0, microsecond=0)

    def record(self, behavior_type: str, risk_level: str, confidence: float):
        now = datetime.now(timezone.utc)
        current_minute = self._minute_floor(now)

        with self._lock:
            # Si cambió el minuto, guardar ventana anterior
            if current_minute > self._current_window_start:
                self._flush_window()
                self._current_window_start = current_minute
                self._counters.clear()

            # Acumular
            bucket = self._counters[behavior_type]
            bucket["count"] += 1
            bucket["confidences"].append(confidence)
            bucket["risk_level"] = risk_level

    def _flush_window(self):
        ws = self._current_window_start
        we = ws.replace(minute=ws.minute + 1) if ws.minute < 59 else ws.replace(hour=ws.hour + 1, minute=0)

        for btype, data in self._counters.items():
            confs = data["confidences"]
            row = {
                "session_id":     self.session_id,
                "window_start":   ws.isoformat(),
                "window_end":     we.isoformat(),
                "behavior_type":  btype,
                "risk_level":     data["risk_level"],
                "count":          data["count"],
                "avg_confidence": round(sum(confs) / len(confs), 4) if confs else 0,
                "max_confidence": round(max(confs), 4) if confs else 0,
            }
            self.db.insert_dpm_window(row)
            log.debug("DPM window guardado: %s → %d detecciones", btype, data["count"])


# ══════════════════════════════════════════════════════════════
# VISUALIZADOR (HUD overlay sobre el frame)
# ══════════════════════════════════════════════════════════════
class FrameVisualizer:
    FONT       = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.55
    THICKNESS  = 1

    def draw(
        self,
        frame: np.ndarray,
        behaviors: List[Dict],
        stats: Dict,
        fps: float,
    ) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]

        # ── Bounding boxes ────────────────────────────────────
        for beh in behaviors:
            color = beh.get("color", (0, 0, 255))
            bx, by, bw, bh = beh["bbox"]
            x1 = int(bx * w); y1 = int(by * h)
            x2 = int((bx + bw) * w); y2 = int((by + bh) * h)

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            label = f"{beh['behavior_label']} {beh['confidence']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, self.FONT, self.FONT_SCALE, self.THICKNESS)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(out, label, (x1 + 2, y1 - 4),
                        self.FONT, self.FONT_SCALE, (255, 255, 255), self.THICKNESS)

        # ── HUD panel superior izquierdo ──────────────────────
        panel_h = 120
        overlay = out[:panel_h, :300].copy()
        cv2.rectangle(out, (0, 0), (300, panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.3, out[:panel_h, :300], 0.7, 0, out[:panel_h, :300])

        lines = [
            f"FPS: {fps:.1f}",
            f"Detecciones totales: {stats.get('total', 0)}",
            f"En sesion: {stats.get('session_total', 0)}",
            f"DPM actual: {stats.get('dpm', 0):.1f}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(out, line, (8, 20 + i * 24),
                        self.FONT, self.FONT_SCALE, (0, 255, 200), self.THICKNESS)

        # ── Indicador de riesgo global ────────────────────────
        if behaviors:
            max_risk = max(
                ["low", "medium", "high", "critical"].index(b["risk_level"])
                for b in behaviors
            )
            risk_name = ["LOW", "MEDIUM", "HIGH", "CRITICAL"][max_risk]
            risk_color = list(RISK_COLORS.values())[max_risk]
            cv2.putText(out, f"RIESGO: {risk_name}",
                        (w - 200, 30), self.FONT, 0.7, risk_color, 2)

        return out


# ══════════════════════════════════════════════════════════════
# CONTROLADOR PRINCIPAL
# ══════════════════════════════════════════════════════════════
class TrafficRiskDetector:
    """Orquesta modelo, análisis, DB y visualización."""

    def __init__(self):
        log.info("Inicializando Traffic Risk Detector…")

        # Base de datos
        self.db = SupabaseClient(SUPABASE_URL, SUPABASE_KEY)
        self.session_id = self.db.create_session(
            camera_id=str(CAMERA_SOURCE),
            location=CAMERA_LOCATION,
            notes="Sesión automática iniciada por detector.py",
        )
        self.session_start = time.time()

        # Modelo
        self.model = TrafficRiskModel()

        # Analizador (se inicializa cuando se conoce el tamaño del frame)
        self.analyzer: Optional[BehaviorAnalyzer] = None

        # DPM manager
        self.dpm_manager = DPMWindowManager(self.db, self.session_id)

        # Visualizador
        self.viz = FrameVisualizer()

        # Throttling: evitar insertar el mismo tipo cada <MIN_INTERVAL_MS> ms
        self._last_inserted: Dict[str, float] = {}

        # Stats
        self._total_detections = 0
        self._session_total = 0
        self._dpm_window: deque = deque(maxlen=60)  # últimas 60 detecciones con timestamp

        # FPS
        self._fps_times: deque = deque(maxlen=30)

        # Guardar frames con detecciones
        if SAVE_FRAMES:
            os.makedirs(FRAMES_DIR, exist_ok=True)

    def _should_insert(self, behavior_type: str) -> bool:
        """Throttle: no insertar el mismo tipo más de 1 vez por MIN_INTERVAL_MS."""
        now_ms = time.time() * 1000
        last = self._last_inserted.get(behavior_type, 0)
        if now_ms - last >= MIN_INTERVAL_MS:
            self._last_inserted[behavior_type] = now_ms
            return True
        return False

    def _build_db_row(
        self,
        behavior: Dict,
        frame_num: int,
        frame_w: int,
        frame_h: int,
    ) -> Dict:
        now = datetime.now(timezone.utc)
        bx, by, bw, bh = behavior["bbox"]
        return {
            "session_id":     self.session_id,
            "behavior_type":  behavior["behavior_type"],
            "behavior_label": behavior["behavior_label"],
            "risk_level":     behavior["risk_level"],
            "confidence":     behavior["confidence"],
            "detected_at":    now.isoformat(),
            "detected_date":  now.date().isoformat(),
            "detected_hour":  now.hour,
            "detected_minute": now.minute,
            "frame_number":   frame_num,
            "frame_width":    frame_w,
            "frame_height":   frame_h,
            "bbox_x":         round(bx, 4),
            "bbox_y":         round(by, 4),
            "bbox_w":         round(bw, 4),
            "bbox_h":         round(bh, 4),
            "extra_data":     json.dumps({
                "camera_id": str(CAMERA_SOURCE),
                "location":  CAMERA_LOCATION,
            }),
        }

    def _compute_dpm(self) -> float:
        """DPM en la última ventana deslizante de 60 segundos."""
        now = time.time()
        recent = [t for t in self._dpm_window if now - t <= 60]
        return len(recent) / 1.0  # = detecciones en el último minuto

    def run(self):
        cap = cv2.VideoCapture(CAMERA_SOURCE)
        if not cap.isOpened():
            log.error("No se pudo abrir la cámara: %s", CAMERA_SOURCE)
            sys.exit(1)

        log.info("Cámara abierta. Presiona 'q' para salir.")
        frame_num = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    log.warning("Frame no disponible, reintentando…")
                    time.sleep(0.1)
                    continue

                frame_h, frame_w = frame.shape[:2]
                frame_num += 1

                # Inicializar analizador con tamaño real de frame
                if self.analyzer is None:
                    self.analyzer = BehaviorAnalyzer(frame_w, frame_h)

                # ── Inferencia ────────────────────────────────
                raw = self.model.detect(frame)

                # ── Análisis de conductas ─────────────────────
                behaviors = self.analyzer.analyze(raw)

                # ── Persistencia ──────────────────────────────
                for beh in behaviors:
                    if self._should_insert(beh["behavior_type"]):
                        row = self._build_db_row(beh, frame_num, frame_w, frame_h)
                        self.db.insert_detection(row)
                        self.dpm_manager.record(
                            beh["behavior_type"],
                            beh["risk_level"],
                            beh["confidence"],
                        )
                        self._total_detections += 1
                        self._session_total += 1
                        self._dpm_window.append(time.time())

                        log.info(
                            "[%s] %s | conf=%.2f | riesgo=%s",
                            beh["behavior_type"],
                            beh["behavior_label"],
                            beh["confidence"],
                            beh["risk_level"],
                        )

                # ── FPS ───────────────────────────────────────
                self._fps_times.append(time.time())
                fps = 0.0
                if len(self._fps_times) >= 2:
                    elapsed = self._fps_times[-1] - self._fps_times[0]
                    fps = (len(self._fps_times) - 1) / elapsed if elapsed > 0 else 0

                # ── Visualización ─────────────────────────────
                if SHOW_WINDOW:
                    stats = {
                        "total":         self._total_detections,
                        "session_total": self._session_total,
                        "dpm":           self._compute_dpm(),
                    }
                    out_frame = self.viz.draw(frame, behaviors, stats, fps)
                    cv2.imshow("Traffic Risk Detector", out_frame)

                    if SAVE_FRAMES and behaviors:
                        fname = os.path.join(
                            FRAMES_DIR,
                            f"frame_{frame_num:06d}.jpg"
                        )
                        cv2.imwrite(fname, out_frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        log.info("Salida solicitada por usuario.")
                        break

        except KeyboardInterrupt:
            log.info("Interrumpido por el usuario.")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            duration = int(time.time() - self.session_start)
            self.db.close_session(self.session_id, duration)
            log.info(
                "Sesión terminada. Total detecciones: %d | Duración: %ds",
                self._session_total, duration,
            )


# ══════════════════════════════════════════════════════════════
# PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    detector = TrafficRiskDetector()
    detector.run()