"""
Control de Tráfico Marítimo — OBB + Tracker de Centroides + Supabase
=====================================================================

CÓMO FUNCIONA LA DETECCIÓN DE DIRECCIÓN:
  El ángulo del OBB (xywhr[4]) indica la ORIENTACIÓN del casco del barco,
  NO su dirección de movimiento. Un barco orientado a 45° puede ir al Norte
  o al Sur según cómo se mueva.

  La dirección real se determina rastreando el centroide de cada barco
  entre frames consecutivos:
    - Si el centroide se mueve hacia ARRIBA  en pantalla (dy < 0) → NORTE
    - Si el centroide se mueve hacia ABAJO   en pantalla (dy > 0) → SUR
    - Si el desplazamiento es mínimo (<umbral)               → ESTÁTICO

  El tracker usa distancia euclidiana + asignación óptima (Hungarian)
  para asociar detecciones entre frames.

INSTALACIÓN:
  pip install ultralytics supabase opencv-python scipy

USO:
  python trafico_maritimo.py
"""

import cv2
import time
import uuid
import math
import numpy as np
from collections import deque
from ultralytics import YOLO
from supabase import create_client, Client
from datetime import datetime, timezone
from scipy.optimize import linear_sum_assignment

# ==================== CONFIGURACIÓN ====================
MODEL_PATH        = "yolov8n-obb.pt"   # yolov8n-obb.pt | yolo11n-obb.pt
CAMERA_ID         = 0                  # 0 = webcam | "barcos.mp4" = video
CONFIDENCE_THRESH = 0.35

# Clases del dataset DOTAv1 (modelo preentrenado)
# 0:plane 1:ship 2:storage-tank 3:baseball-diamond 4:tennis-court
# 5:basketball-court 6:ground-track-field 7:harbor 8:bridge 9:large-vehicle
# 10:small-vehicle 11:helicopter 12:roundabout 13:soccer-ball-field 14:swimming-pool
SHIP_CLASSES      = [1]                # 1 = 'ship' en DOTAv1

# Tracker
MAX_DESAPARICION  = 30    # frames antes de eliminar un track perdido
MIN_MOVIMIENTO_PX = 5     # píxeles mínimos para considerar movimiento real
HISTORIAL_FRAMES  = 15    # posiciones guardadas por barco
MAX_DIST_ASOC     = 150   # distancia máxima (px) para asociar detección a track

# Supabase
SUPABASE_URL      = "https://vvsbwpjxwdpzuepwccug.supabase.co"
SUPABASE_KEY      = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ2c2J3cGp4d2RwenVlcHdjY3VnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzI3NDQ0MTksImV4cCI6MjA4ODMyMDQxOX0.Jp5Eig_KtEkl5U-pFJMbTp1Eo55d-45OZi6j0Wr_GCI"
DB_INSERT_EVERY_N = 30    # frames entre inserciones en lote
# =======================================================


def get_supabase_client() -> Client:
    return create_client(SUPABASE_URL, SUPABASE_KEY)


# ======================================================================
#  TRACKER DE CENTROIDES
# ======================================================================
class CentroidTracker:
    """
    Asocia detecciones OBB entre frames mediante asignación húngara.
    Calcula la dirección de movimiento real (Norte/Sur/Este-Oeste/Estático)
    a partir del desplazamiento acumulado del centroide en los últimos N frames.
    """

    def __init__(self):
        self.next_id        = 0
        self.historiales:   dict[int, deque]      = {}
        self.desaparecidos: dict[int, int]         = {}
        self.corners_map:   dict[int, np.ndarray]  = {}
        self.confs_map:     dict[int, float]       = {}

    # ------------------------------------------------------------------
    def update(self, detecciones: list[dict]) -> dict[int, dict]:
        """
        detecciones: lista de {cx, cy, corners (4,2), conf}
        Retorna:     {track_id: {cx, cy, corners, conf, direction, trail}}
        """
        # Sin detecciones → incrementar desaparición de todos
        if not detecciones:
            for tid in list(self.desaparecidos):
                self.desaparecidos[tid] += 1
                if self.desaparecidos[tid] > MAX_DESAPARICION:
                    self._eliminar(tid)
            return {}

        # Sin tracks previos → registrar todos como nuevos
        if not self.historiales:
            for det in detecciones:
                self._nuevo_track(det)
            return self._construir_salida()

        # ── Asignación óptima (Hungarian algorithm) ───────────────────
        ids_prev   = list(self.historiales.keys())
        pts_prev   = np.array([list(self.historiales[tid])[-1] for tid in ids_prev])
        pts_new    = np.array([[d["cx"], d["cy"]] for d in detecciones])

        # Matriz de costos: distancia euclidiana (filas=tracks, cols=detecciones)
        cost = np.linalg.norm(pts_prev[:, None, :] - pts_new[None, :, :], axis=2)
        filas, cols = linear_sum_assignment(cost)

        matched_tracks = set()
        matched_dets   = set()

        for r, c in zip(filas, cols):
            if cost[r, c] > MAX_DIST_ASOC:
                continue   # demasiado lejos → no asociar
            tid = ids_prev[r]
            self.historiales[tid].append((detecciones[c]["cx"], detecciones[c]["cy"]))
            self.corners_map[tid]     = detecciones[c]["corners"]
            self.confs_map[tid]       = detecciones[c]["conf"]
            self.desaparecidos[tid]   = 0
            matched_tracks.add(r)
            matched_dets.add(c)

        # Tracks sin asociación → incrementar desaparición
        for r, tid in enumerate(ids_prev):
            if r not in matched_tracks:
                self.desaparecidos[tid] += 1
                if self.desaparecidos[tid] > MAX_DESAPARICION:
                    self._eliminar(tid)

        # Detecciones sin track → nuevos tracks
        for c, det in enumerate(detecciones):
            if c not in matched_dets:
                self._nuevo_track(det)

        return self._construir_salida()

    # ------------------------------------------------------------------
    def _nuevo_track(self, det: dict):
        tid = self.next_id
        self.next_id += 1
        self.historiales[tid]   = deque(maxlen=HISTORIAL_FRAMES)
        self.historiales[tid].append((det["cx"], det["cy"]))
        self.corners_map[tid]   = det["corners"]
        self.confs_map[tid]     = det["conf"]
        self.desaparecidos[tid] = 0

    def _eliminar(self, tid: int):
        self.historiales.pop(tid, None)
        self.desaparecidos.pop(tid, None)
        self.corners_map.pop(tid, None)
        self.confs_map.pop(tid, None)

    def _construir_salida(self) -> dict[int, dict]:
        salida = {}
        for tid, hist in self.historiales.items():
            if self.desaparecidos.get(tid, 0) > 0:
                continue   # no mostrar tracks perdidos
            cx, cy = hist[-1]
            salida[tid] = {
                "cx":        cx,
                "cy":        cy,
                "corners":   self.corners_map[tid],
                "conf":      self.confs_map[tid],
                "direction": self._calcular_direccion(hist),
                "trail":     list(hist),
            }
        return salida

    def _calcular_direccion(self, hist: deque) -> str:
        """
        Dirección basada en el desplazamiento real del centroide.

        Convenio (coordenadas de imagen, Y crece hacia abajo):
          dy_total < -umbral  →  barco se movió hacia arriba  → NORTE
          dy_total > +umbral  →  barco se movió hacia abajo   → SUR
          |dx| >> |dy|        →  movimiento lateral            → Este/Oeste
          desplazamiento < umbral → ESTÁTICO
        """
        puntos = list(hist)
        if len(puntos) < 3:
            return "Calculando..."

        x0, y0 = puntos[0]
        x1, y1 = puntos[-1]
        dx = x1 - x0
        dy = y1 - y0
        distancia = math.hypot(dx, dy)

        if distancia < MIN_MOVIMIENTO_PX:
            return "Estático"

        # Si la componente vertical supera el 50% del movimiento total
        if abs(dy) >= abs(dx) * 0.5:
            return "Norte" if dy < 0 else "Sur"
        else:
            return "Este/Oeste"


# ======================================================================
#  CLASE PRINCIPAL
# ======================================================================
class TraficoMaritimo:
    COLOR = {
        "Norte":         (0,   255,  0),
        "Sur":           (0,   0,    255),
        "Este/Oeste":    (0,   165,  255),
        "Estático":      (160, 160,  160),
        "Calculando...": (200, 200,  200),
    }

    def __init__(self):
        self.model   = YOLO(MODEL_PATH)
        self.tracker = CentroidTracker()

        self.cap = cv2.VideoCapture(CAMERA_ID)
        if not self.cap.isOpened():
            raise Exception(f"❌ No se pudo abrir la fuente: {CAMERA_ID}")
        self.source = "video" if isinstance(CAMERA_ID, str) else "camera"

        # Supabase
        self.db: Client = get_supabase_client()
        print("✅ Conexión a Supabase establecida.")

        self.session_id    = str(uuid.uuid4())[:8]
        self._init_session()

        self.total_north   = 0
        self.total_south   = 0
        self.frame_number  = 0
        self.insert_buffer = []

        self.prev_time = time.time()
        self.fps       = 0

        self.window_name = "Control de Tráfico Marítimo (OBB)"
        cv2.namedWindow(self.window_name)

    # ------------------------------------------------------------------
    # Supabase
    # ------------------------------------------------------------------
    def _init_session(self):
        try:
            self.db.table("maritime_sessions").insert({
                "session_id": self.session_id,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "source":     self.source,
            }).execute()
            print(f"📋 Sesión iniciada: {self.session_id}")
        except Exception as e:
            print(f"⚠️  Error al iniciar sesión en BD: {e}")

    def _close_session(self):
        try:
            self._flush_buffer()
            self.db.table("maritime_sessions").update({
                "ended_at":     datetime.now(timezone.utc).isoformat(),
                "total_north":  self.total_north,
                "total_south":  self.total_south,
                "total_frames": self.frame_number,
            }).eq("session_id", self.session_id).execute()
            print(f"✅ Sesión {self.session_id} cerrada en BD.")
        except Exception as e:
            print(f"⚠️  Error al cerrar sesión: {e}")

    def _buffer_frame(self, north: int, south: int, total: int):
        self.insert_buffer.append({
            "session_id":   self.session_id,
            "frame_number": self.frame_number,
            "ships_north":  north,
            "ships_south":  south,
            "total_ships":  total,
            "source":       self.source,
            "timestamp":    datetime.now(timezone.utc).isoformat(),
        })

    def _flush_buffer(self):
        if not self.insert_buffer:
            return
        try:
            self.db.table("maritime_traffic").insert(self.insert_buffer).execute()
            self.insert_buffer = []
        except Exception as e:
            print(f"⚠️  Error al insertar en BD: {e}")

    def query_session_summary(self):
        try:
            res = (self.db.table("maritime_traffic")
                   .select("ships_north, ships_south, total_ships")
                   .eq("session_id", self.session_id).execute())
            rows = res.data
            if rows:
                n = sum(r["ships_north"] for r in rows)
                s = sum(r["ships_south"] for r in rows)
                print(f"\n📊 Sesión {self.session_id}"
                      f"  Norte:{n}  Sur:{s}  Frames:{len(rows)}")
        except Exception as e:
            print(f"⚠️  Error en consulta: {e}")

    # ------------------------------------------------------------------
    # Dibujo
    # ------------------------------------------------------------------
    def draw_track(self, frame, tid: int, info: dict):
        corners   = info["corners"].astype(np.int32)
        direction = info["direction"]
        conf      = info["conf"]
        cx, cy    = int(info["cx"]), int(info["cy"])
        trail     = info["trail"]
        color     = self.COLOR.get(direction, (200, 200, 200))

        # OBB rotado
        pts = corners.reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

        # Estela del centroide (degradado de opacidad)
        for j in range(1, len(trail)):
            p1 = (int(trail[j-1][0]), int(trail[j-1][1]))
            p2 = (int(trail[j][0]),   int(trail[j][1]))
            alpha = j / len(trail)
            c = tuple(int(v * alpha) for v in color)
            cv2.line(frame, p1, p2, c, 2)

        # Flecha indicando dirección de movimiento
        arrow_len = 45
        if direction == "Norte":
            end = (cx, cy - arrow_len)
        elif direction == "Sur":
            end = (cx, cy + arrow_len)
        elif direction == "Este/Oeste":
            end = (cx + arrow_len, cy)
        else:
            end = None

        if end:
            cv2.arrowedLine(frame, (cx, cy), end, color, 2, tipLength=0.3)

        # Etiqueta
        label = f"#{tid} {direction} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        lx = cx - tw // 2
        ly = cy - 16
        cv2.rectangle(frame, (lx - 3, ly - th - 3), (lx + tw + 3, ly + 3),
                      (0, 0, 0), -1)
        cv2.putText(frame, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    def draw_hud(self, frame, frame_north: int, frame_south: int):
        h, _ = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (320, 145), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        lines = [
            (f"Sesion : {self.session_id}",                             (200, 200, 200)),
            (f"Frame  : {self.frame_number}   FPS: {self.fps:.1f}",     (200, 200, 200)),
            ("",                                                          (0, 0, 0)),
            (f"NORTE  frame:{frame_north:3d}  total:{self.total_north}", (0, 255, 0)),
            (f"SUR    frame:{frame_south:3d}  total:{self.total_south}", (0, 0, 255)),
        ]
        y = 22
        for txt, col in lines:
            cv2.putText(frame, txt, (8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.49, col, 1)
            y += 24

        cv2.putText(frame, "'q' salir  |  's' resumen BD",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 130, 130), 1)

    # ------------------------------------------------------------------
    # Bucle principal
    # ------------------------------------------------------------------
    def run(self):
        print("=" * 62)
        print("  CONTROL DE TRÁFICO MARÍTIMO — OBB + Tracker + Supabase")
        print("=" * 62)
        print("  🟢 Verde   = barcos al NORTE (centroide sube en pantalla)")
        print("  🔴 Rojo    = barcos al SUR   (centroide baja en pantalla)")
        print("  🟠 Naranja = barcos Este/Oeste")
        print("  ⬛ Gris    = Estático o calculando...")
        print("  La dirección usa MOVIMIENTO REAL del centroide, no el ángulo OBB.")
        print("=" * 62)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("🏁 Fin del video o error de cámara.")
                break

            self.frame_number += 1
            now = time.time()
            self.fps = 1.0 / max(now - self.prev_time, 1e-6)
            self.prev_time = now

            # ── Inferencia OBB ────────────────────────────────────────
            results = self.model(
                frame,
                conf=CONFIDENCE_THRESH,
                classes=SHIP_CLASSES,
                verbose=False,
            )
            obbs = results[0].obb

            # ── Preparar detecciones ──────────────────────────────────
            detecciones = []
            if obbs is not None and obbs.xyxyxyxy is not None:
                for i in range(len(obbs)):
                    corners = obbs.xyxyxyxy[i].cpu().numpy().reshape(4, 2)
                    cx, cy  = corners.mean(axis=0)
                    conf    = float(obbs.conf[i].cpu().numpy())
                    detecciones.append({
                        "cx":      float(cx),
                        "cy":      float(cy),
                        "corners": corners,
                        "conf":    conf,
                    })

            # ── Actualizar tracker y obtener tracks ───────────────────
            tracks = self.tracker.update(detecciones)

            # ── Contar y dibujar ──────────────────────────────────────
            frame_north = 0
            frame_south = 0
            for tid, info in tracks.items():
                if info["direction"] == "Norte":
                    frame_north += 1
                elif info["direction"] == "Sur":
                    frame_south += 1
                self.draw_track(frame, tid, info)

            self.total_north += frame_north
            self.total_south += frame_south

            # ── Guardar en BD cada N frames ───────────────────────────
            self._buffer_frame(frame_north, frame_south, len(tracks))
            if self.frame_number % DB_INSERT_EVERY_N == 0:
                self._flush_buffer()

            # ── HUD y display ─────────────────────────────────────────
            self.draw_hud(frame, frame_north, frame_south)
            cv2.imshow(self.window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.query_session_summary()

        self._close_session()
        self.cap.release()
        cv2.destroyAllWindows()
        print("✅ Programa finalizado.")
        print(f"   Total Norte  : {self.total_north}")
        print(f"   Total Sur    : {self.total_south}")
        print(f"   Frames proc. : {self.frame_number}")


# ======================================================================
#  CONSULTAS INDEPENDIENTES (consola / notebook)
# ======================================================================
def consultar_resumen_global():
    db   = get_supabase_client()
    res  = db.table("maritime_traffic").select(
        "ships_north, ships_south, total_ships, session_id"
    ).execute()
    rows = res.data
    if not rows:
        print("Sin datos en la base de datos.")
        return
    sessions = {r["session_id"] for r in rows}
    print(f"\n📊 Resumen Global")
    print(f"   Sesiones    : {len(sessions)}")
    print(f"   Total Norte : {sum(r['ships_north'] for r in rows)}")
    print(f"   Total Sur   : {sum(r['ships_south'] for r in rows)}")
    print(f"   Total barcos: {sum(r['total_ships']  for r in rows)}")


def consultar_sesiones():
    db  = get_supabase_client()
    res = db.table("maritime_sessions").select("*").order(
        "started_at", desc=True
    ).execute()
    for s in res.data:
        print(f"  [{s['session_id']}] {s['started_at'][:19]}"
              f"  N:{s['total_north']}  S:{s['total_south']}"
              f"  frames:{s['total_frames']}")


if __name__ == "__main__":
    app = TraficoMaritimo()
    app.run()