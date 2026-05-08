import cv2
import time
from datetime import datetime, date
from collections import defaultdict
from ultralytics import YOLO
from supabase import create_client, Client

# ==================== CONFIGURACIÓN ====================
MODEL_PATH = "yolov8n.pt"
CAMERA_ID = 0
CONFIDENCE_THRESH = 0.5

# Línea virtual (coordenada Y, None para usar la mitad de la altura)
LINE_Y = None          # Si es None, se calculará automáticamente como height//2

# === VEHÍCULOS QUE NOS INTERESAN (clases COCO) ===
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}
# =======================================================

# === CONFIGURACIÓN SUPABASE (CAMBIA AQUÍ) ===
SUPABASE_URL = "https://vvsbwpjxwdpzuepwccug.supabase.co"
SUPABASE_ANON_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ2c2J3cGp4d2RwenVlcHdjY3VnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzI3NDQ0MTksImV4cCI6MjA4ODMyMDQxOX0.Jp5Eig_KtEkl5U-pFJMbTp1Eo55d-45OZi6j0Wr_GCI"

supabase: Client = None
if SUPABASE_URL and "TU_PROYECTO" not in SUPABASE_URL:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
        print("✅ Conectado a Supabase")
    except Exception as e:
        print(f"❌ Error conectando a Supabase: {e}")
else:
    print("⚠️ Configura SUPABASE_URL y SUPABASE_ANON_KEY en el código.")

class TrafficCounter:
    def __init__(self):
        self.model = YOLO(MODEL_PATH)
        self.cap = cv2.VideoCapture(CAMERA_ID)
        if not self.cap.isOpened():
            raise Exception("No se pudo abrir la cámara")

        # Obtener altura del frame (se actualizará en el primer frame)
        self.frame_height = None
        self.line_y = None

        # Contadores diarios
        self.current_day = date.today()
        self.total_crossings = 0           # número total de cruces (flujo)
        self.class_counts = defaultdict(int)  # cruces por tipo de vehículo

        # Para el seguimiento de cruce (lado en el que estaba)
        self.last_side = {}                 # track_id -> 'above' o 'below'

        # FPS y guardado
        self.prev_time = time.time()
        self.fps = 0
        self.last_save_time = time.time()
        self.save_interval = 5

        # Cargar resumen diario desde Supabase (si existe)
        self.load_daily_summary()

        print("Sistema de conteo de CRUCES (flujo vehicular) con línea central iniciado.")
        print("Presiona 'q' para salir.")

    def load_daily_summary(self):
        """Carga los contadores del día actual desde Supabase (si ya existen)."""
        if supabase is None:
            return
        today_str = self.current_day.isoformat()
        try:
            resp = supabase.table("traffic_daily_summary").select("*").eq("date", today_str).execute()
            if resp.data and len(resp.data) > 0:
                row = resp.data[0]
                # Nota: la columna 'total_unique_vehicles' se usará ahora para almacenar el total de cruces
                self.total_crossings = row.get('total_unique_vehicles', 0)
                self.class_counts["car"] = row.get('total_cars', 0)
                self.class_counts["truck"] = row.get('total_trucks', 0)
                self.class_counts["bus"] = row.get('total_buses', 0)
                self.class_counts["motorcycle"] = row.get('total_motorcycles', 0)
                print(f"Resumen cargado para {today_str}: {self.total_crossings} cruces registrados.")
        except Exception as e:
            print(f"No se pudo cargar resumen diario: {e}")

    def update_crossing(self, track_id, vehicle_class, center_y):
        """Registra el cruce si el vehículo pasa de un lado a otro de la línea."""
        if self.line_y is None:
            return

        # Determinar lado actual
        current_side = "above" if center_y < self.line_y else "below"

        # Primera vez que vemos este track_id: solo guardamos su lado inicial
        if track_id not in self.last_side:
            self.last_side[track_id] = current_side
            return

        # Si el lado actual es diferente al anterior → ha cruzado la línea
        if self.last_side[track_id] != current_side:
            # CRUCE DETECTADO: contar este cruce (sin importar si ya cruzó antes)
            self.total_crossings += 1
            self.class_counts[vehicle_class] += 1
            print(f"Cruces: +1 ({vehicle_class}) | Total hoy: {self.total_crossings}")
            # Actualizar el lado registrado
            self.last_side[track_id] = current_side

    def save_to_supabase(self):
        """Guarda el resumen diario (total de cruces) en Supabase (UPSERT)."""
        if supabase is None:
            return
        today_str = self.current_day.isoformat()
        data = {
            "date": today_str,
            "total_unique_vehicles": self.total_crossings,   # usado ahora para cruces totales
            "total_cars": self.class_counts.get("car", 0),
            "total_trucks": self.class_counts.get("truck", 0),
            "total_buses": self.class_counts.get("bus", 0),
            "total_motorcycles": self.class_counts.get("motorcycle", 0),
            "updated_at": datetime.now().isoformat()
        }
        try:
            supabase.table("traffic_daily_summary").upsert(data, on_conflict="date").execute()
            print(f"✅ Resumen guardado en Supabase: {self.total_crossings} cruces hoy")
        except Exception as e:
            print(f"❌ Error guardando resumen: {e}")

    def check_day_change(self):
        today = date.today()
        if today != self.current_day:
            # Guardar el resumen del día que termina
            self.save_to_supabase()
            # Reiniciar contadores
            self.current_day = today
            self.total_crossings = 0
            self.class_counts.clear()
            self.last_side.clear()
            print(f"--- NUEVO DÍA: {today} --- Contadores reiniciados.")

    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # Configurar línea central al primer frame
            if self.frame_height is None:
                self.frame_height = frame.shape[0]
                self.line_y = LINE_Y if LINE_Y is not None else self.frame_height // 2
                print(f"Línea central fijada en Y = {self.line_y}")

            # Detección y seguimiento (tracking) para vehículos
            results = self.model.track(
                frame,
                conf=CONFIDENCE_THRESH,
                classes=list(VEHICLE_CLASSES.keys()),
                persist=True,
                tracker="bytetrack.yaml"
            )

            # Procesar detecciones
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes
                track_ids = boxes.id.int().tolist()
                class_ids = boxes.cls.int().tolist()
                xyxy = boxes.xyxy.cpu().numpy()

                for track_id, cls_id, box in zip(track_ids, class_ids, xyxy):
                    x1, y1, x2, y2 = map(int, box)
                    vehicle_type = VEHICLE_CLASSES[cls_id]
                    center_y = (y1 + y2) // 2
                    # Verificar cruce de línea
                    self.update_crossing(track_id, vehicle_type, center_y)

            # Dibujar frame anotado (bounding boxes y etiquetas)
            annotated = results[0].plot()

            # Dibujar línea central en rojo
            cv2.line(annotated, (0, self.line_y), (annotated.shape[1], self.line_y), (0, 0, 255), 3)
            cv2.putText(annotated, "LINEA DE CONTEO (CRUCE)", (10, self.line_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Mostrar contadores en pantalla
            cv2.putText(annotated, f"Cruces totales hoy: {self.total_crossings}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            y = 60
            for cls, cnt in self.class_counts.items():
                cv2.putText(annotated, f"{cls}: {cnt}", (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                y += 25

            # FPS
            now = time.time()
            self.fps = 1.0 / max(now - self.prev_time, 1e-6)
            self.prev_time = now
            cv2.putText(annotated, f"FPS: {self.fps:.1f}", (10, annotated.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("Traffic Counter - Conteo de Cruces", annotated)

            # Guardar en Supabase periódicamente
            if now - self.last_save_time >= self.save_interval:
                self.save_to_supabase()
                self.last_save_time = now

            self.check_day_change()

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        self.save_to_supabase()
        self.cap.release()
        cv2.destroyAllWindows()
        print("Programa finalizado.")

if __name__ == "__main__":
    app = TrafficCounter()
    app.run()