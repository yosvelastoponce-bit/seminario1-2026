import cv2
import time
import csv
from datetime import datetime
from ultralytics import YOLO
from supabase import create_client, Client

# ==================== CONFIGURACIÓN DIRECTA (cambia aquí tus credenciales) ====================
SUPABASE_URL = "https://vvsbwpjxwdpzuepwccug.supabase.co"      # <-- REEMPLAZAR
SUPABASE_ANON_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ2c2J3cGp4d2RwenVlcHdjY3VnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzI3NDQ0MTksImV4cCI6MjA4ODMyMDQxOX0.Jp5Eig_KtEkl5U-pFJMbTp1Eo55d-45OZi6j0Wr_GCI"               # <-- REEMPLAZAR
HABITACION = "oficina_principal"                       # Puedes cambiar el nombre de la sala

MODEL_PATH = "yolov8n.pt"
MAX_CAPACITY = 10
CAMERA_ID = 0
SAVE_CSV_LOCAL = True
LOG_FILE = "aforo_log.csv"
FREQ_LOG_SEC = 5          # Registrar en Supabase/CSV cada 5 segundos
CONFIDENCE_THRESH = 0.5
# =============================================================================================

# Inicializar cliente de Supabase (solo si se proporcionaron credenciales válidas)
supabase: Client = None
if SUPABASE_URL and SUPABASE_ANON_KEY and SUPABASE_URL != "https://tusubdominio.supabase.co":
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
        print("✅ Conectado a Supabase")
    except Exception as e:
        print(f"❌ Error conectando a Supabase: {e}")
else:
    print("⚠️ Credenciales de Supabase no configuradas correctamente. No se registrará en la nube.")

def registrar_en_supabase(personas, aforo_max, supera_limite):
    """Inserta un registro en la tabla aforo_registros"""
    if supabase is None:
        return False
    try:
        data = {
            "personas_detectadas": personas,
            "aforo_maximo": aforo_max,
            "supera_limite": supera_limite,
            "habitacion": HABITACION
        }
        supabase.table("aforo_registros").insert(data).execute()
        return True
    except Exception as e:
        print(f"❌ Error insertando en Supabase: {e}")
        return False

def main():
    # Cargar modelo YOLO
    print(f"Cargando modelo {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)
    
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("Error: No se pudo acceder a la cámara/video.")
        return

    prev_time = time.time()
    last_log_time = time.time()
    
    # Crear archivo CSV local si corresponde
    if SAVE_CSV_LOCAL:
        with open(LOG_FILE, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "personas_detectadas", "aforo_maximo", "supera_limite", "habitacion"])
        print(f"📁 Registro local en {LOG_FILE}")

    print(f"Sistema iniciado. Aforo máximo: {MAX_CAPACITY}. Presiona 'q' para salir.\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Fin del flujo de video.")
            break
        
        # Detección de personas (clase 0 en COCO)
        results = model(frame, conf=CONFIDENCE_THRESH, classes=[0])
        annotated_frame = results[0].plot()
        num_personas = len(results[0].boxes) if results[0].boxes is not None else 0
        
        # Cálculo de FPS (opcional)
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        
        # Indicador visual de aforo
        color = (0, 255, 0) if num_personas <= MAX_CAPACITY else (0, 0, 255)
        status_text = f"Aforo: {num_personas}/{MAX_CAPACITY}"
        if num_personas > MAX_CAPACITY:
            status_text += " ¡EXCEDIDO!"
        
        cv2.putText(annotated_frame, status_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Control de Aforo - YOLO + Supabase", annotated_frame)
        
        # Registro periódico (cada FREQ_LOG_SEC segundos)
        if (curr_time - last_log_time) >= FREQ_LOG_SEC:
            supera = num_personas > MAX_CAPACITY
            timestamp_str = datetime.now().isoformat()
            
            # Guardar en CSV local
            if SAVE_CSV_LOCAL:
                with open(LOG_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([timestamp_str, num_personas, MAX_CAPACITY, supera, HABITACION])
                print(f"📝 {timestamp_str} -> CSV: {num_personas} personas")
            
            # Enviar a Supabase
            if supabase:
                exito = registrar_en_supabase(num_personas, MAX_CAPACITY, supera)
                if exito:
                    print(f"☁️  {timestamp_str} -> Supabase: {num_personas}/{MAX_CAPACITY}")
                else:
                    print(f"⚠️ Fallo en envío a Supabase ({timestamp_str})")
            else:
                print(f"ℹ️ {timestamp_str} -> Solo guardado en CSV (sin Supabase)")
            
            last_log_time = curr_time
        
        # Salir con tecla 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nSistema finalizado.")

if __name__ == "__main__":
    main()