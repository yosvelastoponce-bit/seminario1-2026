#!/usr/bin/env python3
"""
==================================================================
  DETECTOR DE ENFERMEDADES DE PAPA - CON SUPABASE
==================================================================
  - Detección con recuadro central para enfocar la hoja
  - Solo guarda en Supabase si confianza >= 75%
  - "papa sana" NO se guarda en la base de datos
  - Resumen de sesión al salir
==================================================================
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from datetime import datetime
import time
from collections import deque

# ─── CONFIGURACIÓN ─────────────────────────────────────────────
IMG_SIZE = 128
MODEL_PATH = 'potato_disease_model.h5'
UMBRAL_CONF_GUARDAR = 75.0   # Solo guardar si confianza >= 75%
UMBRAL_CONF_MOSTRAR = 60.0   # Mostrar predicción si >= 60%
SUAVIZADO_N = 5              # Frames para suavizar predicción

# Clases (ajústalo según tu modelo entrenado)
CLASS_NAMES = ['enrrollamiento', 'oidio', 'platanero', 'rancha', 'papa_sana']

# Colores BGR para cada clase
COLORS = {
    'enrrollamiento': (0, 0, 255),      # Rojo
    'oidio': (0, 165, 255),             # Naranja
    'platanero': (0, 255, 0),           # Verde
    'rancha': (255, 0, 0),              # Azul
    'papa_sana': (0, 255, 255)          # Amarillo
}

# Dimensiones de la ventana
ANCHO_FRAME = 900
ALTO_FRAME = 600
TAMANO_CAJA = 300   # Recuadro central donde se enfoca la hoja

# ─── SUPABASE ────────────────────────────────────────────────────
# Instalar: pip install supabase
from supabase import create_client, Client

SUPABASE_URL = "https://vvsbwpjxwdpzuepwccug.supabase.co"           # ← CAMBIA ESTO
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ2c2J3cGp4d2RwenVlcHdjY3VnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzI3NDQ0MTksImV4cCI6MjA4ODMyMDQxOX0.Jp5Eig_KtEkl5U-pFJMbTp1Eo55d-45OZi6j0Wr_GCI"                      # ← CAMBIA ESTO

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ─── SQL PARA CREAR LA TABLA EN SUPABASE ───────────────────────
"""
Ejecutar esto en el SQL Editor de Supabase:

-- Crear tabla de detecciones
CREATE TABLE detecciones_enfermedades (
    id SERIAL PRIMARY KEY,
    enfermedad VARCHAR(50) NOT NULL,
    confianza DECIMAL(5,2) NOT NULL,
    fecha_hora TIMESTAMPTZ DEFAULT NOW(),
    imagen_path TEXT,
    notas TEXT
);

-- Crear índice para consultas por fecha
CREATE INDEX idx_detecciones_fecha ON detecciones_enfermedades(fecha_hora DESC);

-- Política RLS (Row Level Security) - Permitir insertar desde Python
ALTER TABLE detecciones_enfermedades ENABLE ROW LEVEL SECURITY;

-- Política para insertar (servicio/anónimo con key correcta)
CREATE POLICY "Permitir insertar detecciones" ON detecciones_enfermedades
    FOR INSERT TO anon, authenticated
    WITH CHECK (true);

-- Política para consultar (servicio/anónimo con key correcta)
CREATE POLICY "Permitir consultar detecciones" ON detecciones_enfermedades
    FOR SELECT TO anon, authenticated
    USING (true);
"""

# ─── CARGAR MODELO ─────────────────────────────────────────────
print("=" * 60)
print("  DETECTOR DE ENFERMEDADES DE PAPA")
print("=" * 60)
print("\n📦 Cargando modelo...")
try:
    model = load_model(MODEL_PATH)
    print(f"✅ Modelo cargado: {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error al cargar modelo: {e}")
    print("Asegúrate de que el archivo .h5 existe en la ruta correcta.")
    exit(1)

# ─── FUNCIONES ─────────────────────────────────────────────────

def preprocess_region(region_bgr: np.ndarray) -> np.ndarray:
    """
    Preprocesa la región de interés (ROI) para el modelo.
    - Redimensiona a IMG_SIZE x IMG_SIZE
    - Normaliza píxeles a [0,1]
    """
    resized = cv2.resize(region_bgr, (IMG_SIZE, IMG_SIZE))
    normalized = resized / 255.0
    return normalized

def guardar_deteccion(enfermedad: str, confianza: float, imagen_path: str = None):
    """
    Guarda la detección en Supabase.
    NO guarda si la clase es 'papa_sana'.
    """
    if enfermedad == 'papa_sana':
        return False, "Papa sana - no se guarda en base de datos"
    
    try:
        data = {
            'enfermedad': enfermedad,
            'confianza': round(float(confianza), 2),
            'fecha_hora': datetime.now().isoformat(),
            'imagen_path': imagen_path or '',
            'notas': f'Detección automática - confianza {confianza:.1f}%'
        }
        
        result = supabase.table('detecciones_enfermedades').insert(data).execute()
        
        if hasattr(result, 'data') and result.data:
            return True, f"Guardado en Supabase (ID: {result.data[0].get('id', 'N/A')})"
        else:
            return False, "Error en respuesta de Supabase"
            
    except Exception as e:
        return False, f"Error al guardar: {str(e)}"

def consultar_detecciones(limite: int = 10):
    """
    Consulta las últimas detecciones guardadas en Supabase.
    """
    try:
        result = supabase.table('detecciones_enfermedades')\
            .select('*')\
            .order('fecha_hora', desc=True)\
            .limit(limite)\
            .execute()
        
        return result.data if hasattr(result, 'data') else []
    except Exception as e:
        print(f"❌ Error al consultar: {e}")
        return []

def dibujar_barras_confianza(frame, predictions, x, y, ancho, alto):
    """
    Dibuja barras de confianza para todas las clases.
    """
    bar_h = alto // len(CLASS_NAMES)
    max_w = ancho - 100
    
    for i, (cls, prob) in enumerate(zip(CLASS_NAMES, predictions)):
        y_pos = y + i * bar_h
        color = COLORS.get(cls, (200, 200, 200))
        
        # Fondo de la barra
        cv2.rectangle(frame, (x + 80, y_pos), (x + 80 + max_w, y_pos + bar_h - 2), (40, 40, 40), -1)
        
        # Barra de progreso
        w_bar = int(prob * max_w)
        if w_bar > 0:
            cv2.rectangle(frame, (x + 80, y_pos), (x + 80 + w_bar, y_pos + bar_h - 2), color, -1)
        
        # Texto
        nombre = cls.replace('_', ' ').title()
        cv2.putText(frame, nombre[:12], (x, y_pos + bar_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)
        cv2.putText(frame, f"{prob*100:.1f}%", (x + 80 + max_w + 3, y_pos + bar_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)

# ─── MAIN ──────────────────────────────────────────────────────

def main():
    # Inicializar cámara
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: No se pudo acceder a la cámara.")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO_FRAME)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_FRAME)
    
    print("\n✅ Cámara lista.")
    print("Controles:")
    print("  q → salir")
    print("  s → guardar captura")
    print("  p → pausar/reanudar")
    print("  g → forzar guardar en Supabase (si confianza >= 75%)")
    print("  c → consultar últimas detecciones en consola")
    print("\n📌 El recuadro central es la zona de detección.")
    print("   Centra la hoja de papa dentro del recuadro.\n")
    
    # Variables de estado
    historial_preds = deque(maxlen=SUAVIZADO_N)
    pausado = False
    capturas = 0
    detecciones_guardadas = 0
    latencias = deque(maxlen=30)
    ultima_deteccion_guardada = None  # Evitar duplicados consecutivos
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.resize(frame, (ANCHO_FRAME, ALTO_FRAME))
        h, w = frame.shape[:2]
        
        # ─── ZONA DE DETECCIÓN (recuadro central) ─────────────
        cx, cy = w // 2, h // 2
        x1 = cx - TAMANO_CAJA // 2
        y1 = cy - TAMANO_CAJA // 2
        x2 = cx + TAMANO_CAJA // 2
        y2 = cy + TAMANO_CAJA // 2
        
        # Extraer ROI
        roi = frame[y1:y2, x1:x2].copy()
        
        # ─── PREDICCIÓN ───────────────────────────────────────
        enfermedad = "Ninguna"
        confianza = 0.0
        color_resultado = (100, 100, 100)
        probs_suavizadas = np.zeros(len(CLASS_NAMES))
        lat_ms = 0.0
        fps = 0.0
        
        if not pausado and roi.size > 0:
            t_ini = time.perf_counter()
            
            # Preprocesar y predecir
            processed = preprocess_region(roi)
            input_tensor = np.expand_dims(processed, axis=0)
            predictions = model.predict(input_tensor, verbose=0)[0]
            
            lat_ms = (time.perf_counter() - t_ini) * 1000
            latencias.append(lat_ms)
            
            # Suavizar predicciones
            historial_preds.append(predictions)
            probs_suavizadas = np.mean(historial_preds, axis=0)
            
            class_idx = np.argmax(probs_suavizadas)
            confianza = probs_suavizadas[class_idx] * 100
            enfermedad = CLASS_NAMES[class_idx]
            color_resultado = COLORS.get(enfermedad, (255, 255, 255))
            
            # FPS
            if latencias:
                fps = 1000 / np.mean(latencias)
            
            # ─── GUARDADO AUTOMÁTICO EN SUPABASE ────────────────
            # Solo si confianza >= umbral, no es papa_sana, y no es duplicado inmediato
            if (confianza >= UMBRAL_CONF_GUARDAR and 
                enfermedad != 'papa_sana' and
                ultima_deteccion_guardada != enfermedad):
                
                ok, msg = guardar_deteccion(enfermedad, confianza)
                if ok:
                    detecciones_guardadas += 1
                    ultima_deteccion_guardada = enfermedad
                    print(f"💾 {msg} | {enfermedad} ({confianza:.1f}%)")
                else:
                    print(f"⚠️ {msg}")
        
        # ─── DIBUJAR INTERFAZ ─────────────────────────────────
        
        # Barra superior
        cv2.rectangle(frame, (0, 0), (w, 65), (20, 20, 25), -1)
        cv2.putText(frame, "DETECTOR DE ENFERMEDADES DE PAPA", (12, 28),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 100), 2)
        cv2.putText(frame, "q=salir  s=captura  p=pausa  g=guardar  c=consultar", (12, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        
        # Recuadro central (zona de detección)
        if confianza >= UMBRAL_CONF_MOSTRAR:
            color_caja = color_resultado
            grosor = 3
        else:
            color_caja = (80, 80, 80)
            grosor = 2
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color_caja, grosor)
        cv2.putText(frame, "ZONA DE DETECCION", (x1 + 5, y1 - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, color_caja, 1)
        
        # Panel izquierdo: barras de confianza
        panel_x, panel_y = 5, 85
        panel_w = max(x1 - 15, 120)
        panel_h = len(CLASS_NAMES) * 28
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x - 3, panel_y - 5),
                      (panel_x + panel_w, panel_y + panel_h + 5), (25, 25, 30), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        
        if len(historial_preds) > 0:
            dibujar_barras_confianza(frame, probs_suavizadas, panel_x, panel_y, panel_w, panel_h)
        
        cv2.putText(frame, "Confianza por clase:", (panel_x, panel_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        
        # Panel inferior: resultado principal
        if len(historial_preds) > 0:
            ov = frame.copy()
            cv2.rectangle(ov, (x1, y2 + 5), (x2, y2 + 100), (20, 20, 25), -1)
            cv2.addWeighted(ov, 0.8, frame, 0.2, 0, frame)
            
            # Nombre de la enfermedad
            nombre_mostrar = enfermedad.replace('_', ' ').upper()
            cv2.putText(frame, nombre_mostrar, (x1 + 10, y2 + 40),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, color_resultado, 2)
            
            # Porcentaje de confianza
            cv2.putText(frame, f"Confianza: {confianza:.1f}%", (x1 + 10, y2 + 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_resultado, 1)
            
            # Estado de guardado
            if enfermedad == 'papa_sana':
                estado = "PAPA SANA - No se guarda"
                color_estado = (0, 255, 255)
            elif confianza >= UMBRAL_CONF_GUARDAR:
                estado = "GUARDADO EN SUPABASE" if ultima_deteccion_guardada == enfermedad else "LISTO PARA GUARDAR"
                color_estado = (0, 255, 0)
            else:
                estado = f"Confianza baja (< {UMBRAL_CONF_GUARDAR}%)"
                color_estado = (0, 0, 255)
            
            cv2.putText(frame, estado, (x1 + 10, y2 + 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_estado, 1)
            
            # FPS y latencia
            cv2.putText(frame, f"Lat: {lat_ms:.1f}ms | FPS: {fps:.1f}",
                        (x1 + 10, y2 + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        
        # Indicador de pausa
        if pausado:
            cv2.putText(frame, "  PAUSADO  ", (cx - 100, cy),
                        cv2.FONT_HERSHEY_DUPLEX, 1.3, (0, 0, 255), 3)
        
        # Miniatura de entrada al modelo (esquina superior derecha)
        if roi.size > 0:
            mini = cv2.resize(roi, (120, 120), interpolation=cv2.INTER_NEAREST)
            x_mini = w - 130
            y_mini = 70
            frame[y_mini:y_mini+120, x_mini:x_mini+120] = mini
            cv2.rectangle(frame, (x_mini-1, y_mini-1), (x_mini+120, y_mini+120), (100, 100, 100), 1)
            cv2.putText(frame, "Entrada modelo", (x_mini, y_mini - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        
        # Mostrar frame
        cv2.imshow('Detector de Enfermedades de Papa', frame)
        
        # ─── CONTROLES ─────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        
        elif key == ord('p'):
            pausado = not pausado
            print("  PAUSADO" if pausado else "  REANUDADO")
        
        elif key == ord('s'):
            capturas += 1
            fname = f"captura_{capturas:03d}_{datetime.now().strftime('%H%M%S')}.png"
            cv2.imwrite(fname, frame)
            print(f"📸 Captura guardada: {fname}")
        
        elif key == ord('g'):
            # Forzar guardado manual (si hay predicción válida)
            if (len(historial_preds) > 0 and 
                confianza >= UMBRAL_CONF_GUARDAR and 
                enfermedad != 'papa_sana'):
                
                ok, msg = guardar_deteccion(enfermedad, confianza, f"captura_manual_{int(time.time())}.png")
                if ok:
                    detecciones_guardadas += 1
                    print(f"💾 Guardado manual: {msg}")
                else:
                    print(f"⚠️ {msg}")
            else:
                print("⚠️ No se puede guardar: confianza baja o papa sana")
        
        elif key == ord('c'):
            # Consultar últimas detecciones
            print("\n" + "=" * 50)
            print("  ÚLTIMAS DETECCIONES EN SUPABASE")
            print("=" * 50)
            datos = consultar_detecciones(5)
            if datos:
                for d in datos:
                    print(f"  [{d.get('fecha_hora', 'N/A')}] "
                          f"{d.get('enfermedad', 'N/A')} - "
                          f"{d.get('confianza', 0)}%")
            else:
                print("  No hay detecciones registradas.")
            print("=" * 50 + "\n")
    
    # ─── LIMPIEZA ─────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 60)
    print("  RESUMEN DE LA SESIÓN")
    print("=" * 60)
    print(f"  Detecciones guardadas en Supabase: {detecciones_guardadas}")
    print(f"  Capturas locales guardadas: {capturas}")
    if latencias:
        print(f"  Latencia promedio: {np.mean(latencias):.1f} ms")
        print(f"  FPS promedio: {1000/np.mean(latencias):.1f}")
    print("=" * 60)

if __name__ == "__main__":
    main()