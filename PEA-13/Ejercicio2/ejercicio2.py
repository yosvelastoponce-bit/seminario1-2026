import cv2
import time
from datetime import datetime
from ultralytics import YOLO
from supabase import create_client, Client

# ==================== CONFIGURACIÓN ====================
MODEL_PATH = "yolov8n.pt"
CAMERA_ID = 0
CONFIDENCE_THRESH = 0.6            # Aumentado para evitar falsos positivos
SHOW_FPS = True
REGISTER_INTERVAL = 5              # Segundos entre registros en Supabase
# =======================================================

# Lista de animales que queremos detectar (nombres en inglés según COCO)
ANIMALES_DESEADOS = ["cat", "dog", "horse", "sheep", "cow"]

# TRADUCCIÓN al español para mostrar en pantalla
TRADUCCION = {
    "cat": "gato",
    "dog": "perro",
    "horse": "caballo",
    "sheep": "oveja",
    "cow": "vaca"
}

# === CONFIGURACIÓN DE SUPABASE (CAMBIA AQUÍ) ===
SUPABASE_URL = "https://vvsbwpjxwdpzuepwccug.supabase.co"      # <-- REEMPLAZAR
SUPABASE_ANON_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ2c2J3cGp4d2RwenVlcHdjY3VnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzI3NDQ0MTksImV4cCI6MjA4ODMyMDQxOX0.Jp5Eig_KtEkl5U-pFJMbTp1Eo55d-45OZi6j0Wr_GCI"                    # <-- REEMPLAZAR

supabase: Client = None
if SUPABASE_URL and "TU_PROYECTO" not in SUPABASE_URL:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
        print("✅ Conectado a Supabase")
    except Exception as e:
        print(f"❌ Error conectando a Supabase: {e}")
else:
    print("⚠️ Configura primero SUPABASE_URL y SUPABASE_ANON_KEY en el código")

def registrar_conteo(supabase_client, conteo_por_especie, total_animales, confianza_prom):
    """Inserta un registro por cada especie presente en Supabase"""
    if supabase_client is None:
        return
    timestamp_actual = datetime.now().isoformat()
    for especie, cantidad in conteo_por_especie.items():
        data = {
            "timestamp": timestamp_actual,
            "especie": especie,          # guardamos en inglés (cat, dog, etc.)
            "cantidad": cantidad,
            "total_animales": total_animales,
            "confianza_promedio": confianza_prom
        }
        try:
            supabase_client.table("animal_counts").insert(data).execute()
        except Exception as e:
            print(f"Error al insertar {especie}: {e}")
    if total_animales > 0:
        print(f"📤 Registro enviado: {conteo_por_especie} (total {total_animales})")

def main():
    print("Cargando modelo YOLO...")
    model = YOLO(MODEL_PATH)
    # Obtener el mapeo real de IDs a nombres del modelo
    model_names = model.names  # ej: {0: 'person', 1: 'bicycle', ..., 16: 'bird', 17: 'cat', ...}
    
    # Crear lista de IDs de los animales deseados
    animal_ids = []
    for idx, name in model_names.items():
        if name in ANIMALES_DESEADOS:
            animal_ids.append(idx)
            print(f"✓ ID {idx} -> {name}")
    
    if not animal_ids:
        print("⚠️ El modelo no tiene las clases esperadas. Verifica los nombres.")
        return

    print("Iniciando cámara...")
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara.")
        return

    prev_time = time.time()
    last_reg_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Fin del flujo de video.")
            break

        # Detectar SOLO los animales deseados (más eficiente)
        results = model(frame, conf=CONFIDENCE_THRESH, classes=animal_ids)
        annotated_frame = results[0].plot()  # dibuja bounding boxes

        boxes = results[0].boxes
        conteo = {}
        confianzas = []
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                nombre_ingles = model_names[cls_id]  # nombre real del modelo
                if nombre_ingles in ANIMALES_DESEADOS:
                    conteo[nombre_ingles] = conteo.get(nombre_ingles, 0) + 1
                    confianzas.append(conf)

        total = sum(conteo.values())
        conf_prom = sum(confianzas)/len(confianzas) if confianzas else 0.0

        # Preparar texto para pantalla (en español)
        lineas = []
        if total > 0:
            lineas.append(f"Total animales: {total}")
            for especie_ing, cantidad in conteo.items():
                nombre_esp = TRADUCCION.get(especie_ing, especie_ing)
                lineas.append(f"  {nombre_esp}: {cantidad}")
        else:
            lineas.append("No se detectan animales")

        # Mostrar FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        if SHOW_FPS:
            lineas.append(f"FPS: {fps:.1f}")

        # Dibujar texto en el frame
        y = 30
        for texto in lineas:
            cv2.putText(annotated_frame, texto, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 25

        cv2.imshow("Clasificador de Animales - YOLO + Supabase", annotated_frame)

        # Registrar en Supabase cada cierto tiempo (solo si hay animales)
        if supabase and (curr_time - last_reg_time) >= REGISTER_INTERVAL:
            if total > 0:
                registrar_conteo(supabase, conteo, total, conf_prom)
            last_reg_time = curr_time

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Programa finalizado.")

if __name__ == "__main__":
    main()