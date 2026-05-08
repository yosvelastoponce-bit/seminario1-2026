import cv2
import time
import uuid
import math
import numpy as np
from ultralytics import YOLO
from supabase import create_client, Client
from datetime import datetime, timezone

# ==================== CONFIGURACIÓN ====================
MODEL_PATH      = "yolov8n-obb.pt"   # Modelo OBB (Oriented Bounding Box)
CAMERA_ID       = 0                  # 0 = webcam | ruta de video p.ej: "barcos.mp4"
CONFIDENCE_THRESH = 0.35
SHIP_CLASSES    = [8]                # clase 8 = 'ship' en DOTA (dataset OBB)

# Supabase — (solo si SAVE_TO_DB = True)
SAVE_TO_DB      = False              # Cambia a True para guardar en Supabase
SUPABASE_URL    = "https://vvsbwpjxwdpzuepwccug.supabase.co"
SUPABASE_KEY    = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ2c2J3cGp4d2RwenVlcHdjY3VnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzI3NDQ0MTksImV4cCI6MjA4ODMyMDQxOX0.Jp5Eig_KtEkl5U-pFJMbTp1Eo55d-45OZi6j0Wr_GCI"

# Control de guardado en BD (solo si SAVE_TO_DB es True)
DB_INSERT_EVERY_N_FRAMES = 30        # Insertar en Supabase cada N frames
# =======================================================

def get_supabase_client() -> Client | None:
    """Crea y retorna el cliente de Supabase solo si SAVE_TO_DB es True."""
    if not SAVE_TO_DB:
        return None
    return create_client(SUPABASE_URL, SUPABASE_KEY)

def get_ship_direction(angle_deg: float) -> str:
    """
    Determina la dirección del barco a partir del ángulo OBB.
    Retorna 'Norte', 'Sur' o 'Indefinido'.
    """
    angle = angle_deg % 180
    rad = math.radians(angle)
    dy = math.sin(rad)
    if abs(dy) < 0.3:
        return "Indefinido"
    return "Sur" if dy > 0 else "Norte"

class TraficoMaritimo:
    def __init__(self):
        self.model = YOLO(MODEL_PATH)

        self.cap = cv2.VideoCapture(CAMERA_ID)
        if not self.cap.isOpened():
            raise Exception(f"❌ No se pudo abrir la fuente: {CAMERA_ID}")
        self.source = "video" if isinstance(CAMERA_ID, str) else "camera"

        # Supabase (solo si está habilitado)
        self.db: Client | None = get_supabase_client()
        if SAVE_TO_DB and self.db:
            print("✅ Conectado a Supabase (modo guardado activado)")
        elif SAVE_TO_DB:
            print("⚠️ No se pudo conectar a Supabase – revisa credenciales")
        else:
            print("ℹ️ Modo demo: No se guardarán datos en Supabase")

        # Sesión (solo si guardamos)
        self.session_id = None
        if SAVE_TO_DB and self.db:
            self.session_id = str(uuid.uuid4())[:8]
            self._init_session()

        # Contadores acumulados
        self.total_north   = 0
        self.total_south   = 0
        self.frame_number  = 0
        self.insert_buffer = []

        # FPS
        self.prev_time = time.time()
        self.fps = 0

        self.window_name = "Control de Tráfico Marítimo (OBB)"
        cv2.namedWindow(self.window_name)

    def _init_session(self):
        """Registra el inicio de sesión en maritime_sessions (solo si guardamos)."""
        if not self.db or not SAVE_TO_DB:
            return
        try:
            self.db.table("maritime_sessions").insert({
                "session_id": self.session_id,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "source":     self.source,
            }).execute()
            print(f"📋 Sesión iniciada: {self.session_id}")
        except Exception as e:
            print(f"⚠️ Error al iniciar sesión en BD: {e}")

    def _close_session(self):
        """Actualiza ended_at y totales al finalizar (solo si guardamos)."""
        if not self.db or not SAVE_TO_DB or not self.session_id:
            return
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
            print(f"⚠️ Error al cerrar sesión en BD: {e}")

    def _buffer_frame(self, north: int, south: int, total: int):
        """Agrega un registro al buffer (solo si guardamos)."""
        if not self.db or not SAVE_TO_DB or not self.session_id:
            return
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
        """Inserta el buffer acumulado en Supabase (solo si guardamos)."""
        if not self.db or not SAVE_TO_DB or not self.insert_buffer:
            return
        try:
            self.db.table("maritime_traffic").insert(self.insert_buffer).execute()
            self.insert_buffer = []
        except Exception as e:
            print(f"⚠️ Error al insertar en BD: {e}")

    def query_session_summary(self):
        """Imprime el resumen de la sesión actual desde Supabase (solo si guardamos)."""
        if not self.db or not SAVE_TO_DB or not self.session_id:
            print("⚠️ No se puede consultar: el guardado en BD está desactivado.")
            return
        try:
            res = (self.db.table("maritime_traffic")
                   .select("ships_north, ships_south, total_ships")
                   .eq("session_id", self.session_id)
                   .execute())
            rows = res.data
            if rows:
                n = sum(r["ships_north"] for r in rows)
                s = sum(r["ships_south"] for r in rows)
                t = sum(r["total_ships"] for r in rows)
                print(f"\n📊 Resumen sesión {self.session_id}:")
                print(f"   Norte  : {n}")
                print(f"   Sur    : {s}")
                print(f"   Total  : {t}")
                print(f"   Frames : {len(rows)}")
        except Exception as e:
            print(f"⚠️ Error en consulta: {e}")

    def draw_obb(self, frame, obb_points, direction: str, conf: float):
        """Dibuja el OBB rotado (cuadrilátero de 4 puntos) con color según dirección."""
        color_map = {
            "Norte":     (0, 255, 0),
            "Sur":       (0, 0, 255),
            "Indefinido":(0, 165, 255),
        }
        color = color_map.get(direction, (200, 200, 200))
        pts = obb_points.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

        cx, cy = obb_points.mean(axis=0).astype(int)
        label = f"{direction} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (cx - 4, cy - th - 6), (cx + tw + 4, cy + 2), color, -1)
        cv2.putText(frame, label, (cx, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        top_pt = obb_points[np.argmin(obb_points[:, 1])]
        bot_pt = obb_points[np.argmax(obb_points[:, 1])]
        if direction == "Norte":
            start, end = (int(bot_pt[0]), int(bot_pt[1])), (int(top_pt[0]), int(top_pt[1]))
        elif direction == "Sur":
            start, end = (int(top_pt[0]), int(top_pt[1])), (int(bot_pt[0]), int(bot_pt[1]))
        else:
            start = end = (cx, cy)
        if start != end:
            cv2.arrowedLine(frame, start, end, color, 2, tipLength=0.3)

    def draw_hud(self, frame, frame_north: int, frame_south: int):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (300, 130), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        y = 22
        id_text = self.session_id if self.session_id else "DEMO"
        cv2.putText(frame, f"Sesion: {id_text}", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        y += 22
        cv2.putText(frame, f"Frame : {self.frame_number}", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        y += 22
        cv2.putText(frame, f"FPS   : {self.fps:.1f}", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        y += 24
        cv2.putText(frame, f"NORTE : {frame_north:3d}  (total: {self.total_north})",
                    (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        y += 22
        cv2.putText(frame, f"SUR   : {frame_south:3d}  (total: {self.total_south})",
                    (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        cv2.putText(frame, "'q' salir  |  's' resumen BD" if SAVE_TO_DB else "'q' salir",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

    def run(self):
        print("=" * 58)
        print("  CONTROL DE TRÁFICO MARÍTIMO — OBB")
        print("=" * 58)
        print("  Verde  = barcos hacia el NORTE")
        print("  Rojo   = barcos hacia el SUR")
        if SAVE_TO_DB:
            print("  Modo: guardando datos en Supabase")
        else:
            print("  Modo: SOLO DETECCIÓN (sin guardado en BD)")
        print("  'q'    = salir")
        if SAVE_TO_DB:
            print("  's'    = consultar resumen BD")
        print("=" * 58)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("🏁 Fin del video o error de cámara.")
                break

            self.frame_number += 1
            now = time.time()
            self.fps = 1.0 / max(now - self.prev_time, 1e-6)
            self.prev_time = now

            results = self.model(frame, conf=CONFIDENCE_THRESH, classes=SHIP_CLASSES, verbose=False)
            obbs = results[0].obb

            frame_north = 0
            frame_south = 0

            if obbs is not None and obbs.xyxyxyxy is not None:
                for i in range(len(obbs)):
                    corners = obbs.xyxyxyxy[i].cpu().numpy().reshape(4, 2)
                    angle_deg = float(obbs.xywhr[i][4].cpu().numpy())
                    angle_deg = math.degrees(angle_deg)
                    conf = float(obbs.conf[i].cpu().numpy())
                    direction = get_ship_direction(angle_deg)

                    if direction == "Norte":
                        frame_north += 1
                    elif direction == "Sur":
                        frame_south += 1

                    self.draw_obb(frame, corners, direction, conf)

            self.total_north += frame_north
            self.total_south += frame_south

            if SAVE_TO_DB:
                self._buffer_frame(frame_north, frame_south, frame_north + frame_south)
                if self.frame_number % DB_INSERT_EVERY_N_FRAMES == 0:
                    self._flush_buffer()

            self.draw_hud(frame, frame_north, frame_south)
            cv2.imshow(self.window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s') and SAVE_TO_DB:
                self.query_session_summary()

        self._close_session()
        self.cap.release()
        cv2.destroyAllWindows()
        print("✅ Programa finalizado.")
        print(f"   Total Norte : {self.total_north}")
        print(f"   Total Sur   : {self.total_south}")
        print(f"   Frames proc.: {self.frame_number}")

def consultar_resumen_global():
    """Solo si SAVE_TO_DB está activado, consulta global."""
    if not SAVE_TO_DB:
        print("Modo sin BD activado – no se puede consultar resumen global.")
        return
    db = get_supabase_client()
    if not db:
        return
    res = db.table("maritime_traffic").select(
        "ships_north, ships_south, total_ships, session_id"
    ).execute()
    rows = res.data
    if not rows:
        print("Sin datos en la base de datos.")
        return
    sessions = {r["session_id"] for r in rows}
    north = sum(r["ships_north"] for r in rows)
    south = sum(r["ships_south"] for r in rows)
    total = sum(r["total_ships"] for r in rows)
    print(f"\n📊 Resumen Global")
    print(f"   Sesiones     : {len(sessions)}")
    print(f"   Total Norte  : {north}")
    print(f"   Total Sur    : {south}")
    print(f"   Total barcos : {total}")

def consultar_sesiones():
    """Lista todas las sesiones guardadas (solo si SAVE_TO_DB)."""
    if not SAVE_TO_DB:
        print("Modo sin BD activado – no se puede consultar sesiones.")
        return
    db = get_supabase_client()
    if not db:
        return
    res = db.table("maritime_sessions").select("*").order("started_at", desc=True).execute()
    for s in res.data:
        print(f"  [{s['session_id']}] {s['started_at'][:19]}  "
              f"N:{s['total_north']}  S:{s['total_south']}  "
              f"frames:{s['total_frames']}")

if __name__ == "__main__":
    app = TraficoMaritimo()
    app.run()