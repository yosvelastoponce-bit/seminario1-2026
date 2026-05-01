#!/usr/bin/env python3
"""
==================================================================
  FASHION MNIST - CATEGORÍAS AMPLIADAS (Mapeo de clases)
==================================================================
  - Entrena la red neuronal desde cero.
  - Agrupa las 10 clases originales en 6 categorías más amplias.
  - Muestra en pantalla "Zapatos", "Parte superior", etc.
  - No guarda ningún modelo, entrena en cada ejecución.
==================================================================
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import numpy as np
import tensorflow as tf
import time
from collections import deque

# -------------------------------
#  CONFIGURACIÓN
# -------------------------------
ANCHO_FRAME   = 900
ALTO_FRAME    = 600
TAMANO_CAJA   = 260
SUAVIZADO_N   = 5
UMBRAL_CONF   = 70.0

# Clases originales de Fashion MNIST
CLASS_NAMES_ORIG = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal',      'Shirt',   'Sneaker',  'Bag',   'Ankle boot'
]

# Mapeo a categorías ampliadas (índice original -> categoría mostrada)
MAPEO_CATEGORIAS = {
    0: "Parte superior",   # T-shirt/top
    1: "Pantalón",         # Trouser
    2: "Parte superior",   # Pullover
    3: "Vestido",          # Dress
    4: "Parte superior",   # Coat
    5: "Zapatos",          # Sandal
    6: "Parte superior",   # Shirt
    7: "Zapatos",          # Sneaker
    8: "Bolso",            # Bag
    9: "Zapatos"           # Ankle boot
}

# Colores para cada categoría ampliada (BGR)
COLORES_CATEGORIAS = {
    "Parte superior": (255, 100, 50),   # azul
    "Pantalón":       (50, 200, 100),   # verde
    "Vestido":        (255, 200, 0),    # cyan
    "Zapatos":        (0, 150, 255),    # naranja
    "Bolso":          (255, 0, 100),    # rosa
    "Otra prenda":    (120, 120, 120)   # gris
}

TEXTO_NINGUNO = "Ninguna prenda"

# -------------------------------
#  ENTRENAMIENTO (siempre desde cero)
# -------------------------------
def entrenar_modelo():
    print("\n📦 Cargando Fashion MNIST...")
    (train_images, train_labels), (test_images, test_labels) = \
        tf.keras.datasets.fashion_mnist.load_data()
    train_images = train_images.astype("float32") / 255.0
    test_images  = test_images.astype("float32")  / 255.0

    print("🏗️  Construyendo red neuronal (siempre desde cero)...")
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(512),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(256),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10)
    ])
    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])
    print("🚀 Entrenando (esto tomará ~2-3 minutos)...")
    model.fit(train_images, train_labels, epochs=15, batch_size=64,
              validation_split=0.15, verbose=1)
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
    print(f"✅ Precisión en test: {test_acc*100:.2f}%")
    return model

# -------------------------------
#  PREPROCESADO PARA CÁMARA
# -------------------------------
def preprocesar_region(region_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    resized = cv2.resize(thresh, (28, 28), interpolation=cv2.INTER_AREA)
    return resized.astype("float32") / 255.0

# -------------------------------
#  DIBUJAR BARRAS (usando nombres originales para claridad)
# -------------------------------
def dibujar_barras(frame, probs, x0, y0, ancho, alto):
    barra_h = alto // 10
    max_ancho = ancho - 110
    for i, p in enumerate(probs):
        y_top = y0 + i * barra_h
        y_bot = y_top + barra_h - 2
        cv2.rectangle(frame, (x0 + 105, y_top), (x0 + 105 + max_ancho, y_bot), (50,50,55), -1)
        w_bar = int(p * max_ancho)
        if w_bar > 0:
            # Usamos un color genérico para las barras (según categoría ampliada)
            categoria = MAPEO_CATEGORIAS.get(i, "Otra prenda")
            color = COLORES_CATEGORIAS.get(categoria, (200,200,200))
            cv2.rectangle(frame, (x0 + 105, y_top), (x0 + 105 + w_bar, y_bot), color, -1)
        # Mostramos nombre original (abreviado)
        cv2.putText(frame, CLASS_NAMES_ORIG[i][:10], (x0 + 2, y_bot - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220,220,220), 1)
        cv2.putText(frame, f"{p*100:.1f}%", (x0 + 105 + max_ancho + 3, y_bot - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)

# -------------------------------
#  MAIN
# -------------------------------
def main():
    print("="*60)
    print("  FASHION MNIST - CATEGORÍAS AMPLIADAS (Zapatos, Parte superior, ...)")
    print("="*60)

    # Entrenar la red (siempre desde cero)
    modelo_base = entrenar_modelo()
    prob_model = tf.keras.Sequential([modelo_base, tf.keras.layers.Softmax()])

    # Abrir cámara
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: No se pudo acceder a la cámara.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO_FRAME)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_FRAME)

    print("\n✅ Cámara lista. Controles:")
    print("  q → salir")
    print("  s → guardar captura")
    print("  p → pausar/reanudar")
    print("  d → guardar ROI para depuración")
    print("\n✨ CATEGORÍAS DETECTABLES:")
    print("   • Parte superior (camisetas, jerseys, camisas, abrigos)")
    print("   • Pantalón")
    print("   • Vestido")
    print("   • Zapatos (sandalias, zapatillas, botines)")
    print("   • Bolso")
    print("\n📌 Recomendaciones: fondo oscuro, buena iluminación, centrar la prenda.\n")

    historial_probs = deque(maxlen=SUAVIZADO_N)
    pausado = False
    capturas = 0
    latencias = deque(maxlen=30)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (ANCHO_FRAME, ALTO_FRAME))
        h, w = frame.shape[:2]

        # Recuadro central
        cx, cy = w//2, h//2
        x1 = cx - TAMANO_CAJA//2
        y1 = cy - TAMANO_CAJA//2
        x2 = cx + TAMANO_CAJA//2
        y2 = cy + TAMANO_CAJA//2
        roi = frame[y1:y2, x1:x2].copy()

        mostrar_texto = TEXTO_NINGUNO
        color_resultado = (120,120,120)
        confianza = 0.0
        lat_ms = 0.0
        fps_prom = 0.0
        probs_suav = np.zeros(10)
        imagen_procesada = None
        categoria_mostrada = ""

        if not pausado and roi.size > 0:
            t_ini = time.perf_counter()
            img_proc = preprocesar_region(roi)   # (28,28) float32
            imagen_procesada = (img_proc * 255).astype(np.uint8)
            input_tensor = img_proc.reshape(1, 28, 28)
            probs = prob_model.predict(input_tensor, verbose=0)[0]
            lat_ms = (time.perf_counter() - t_ini) * 1000
            latencias.append(lat_ms)

            historial_probs.append(probs)
            probs_suav = np.mean(historial_probs, axis=0)
            pred_label = np.argmax(probs_suav)
            confianza = probs_suav[pred_label] * 100
            fps_prom = 1000 / np.mean(latencias) if latencias else 0

            # Obtener categoría ampliada
            categoria = MAPEO_CATEGORIAS.get(pred_label, "Otra prenda")
            categoria_mostrada = categoria

            if confianza >= UMBRAL_CONF:
                mostrar_texto = categoria
                color_resultado = COLORES_CATEGORIAS.get(categoria, (120,120,120))
            else:
                mostrar_texto = TEXTO_NINGUNO
                color_resultado = (120,120,120)

        # --- Panel izquierdo (probabilidades) ---
        panel_x, panel_y = 5, 80
        panel_w = max(x1 - 15, 100)
        panel_h = 10 * 28
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x-3, panel_y-5), (panel_x+panel_w, panel_y+panel_h+5), (25,25,30), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        if historial_probs:
            dibujar_barras(frame, probs_suav, panel_x, panel_y, panel_w, panel_h)
        cv2.putText(frame, "Probabilidades (clases originales)", (panel_x, panel_y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

        # --- Barra superior ---
        cv2.rectangle(frame, (0,0), (w,65), (20,20,28), -1)
        cv2.putText(frame, "FASHION MNIST - CATEGORIAS AMPLIADAS (Zapatos, Parte superior, ...)", (12,30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255,215,0), 2)
        cv2.putText(frame, "q=salir  s=captura  p=pausa  d=debug ROI", (12,55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

        # --- Recuadro central ---
        if not historial_probs or confianza < UMBRAL_CONF:
            color_caja = (100,100,100)
        else:
            color_caja = color_resultado
        cv2.rectangle(frame, (x1,y1), (x2,y2), color_caja, 3)
        cv2.putText(frame, "APUNTA AQUI", (x1+5, y1-10), cv2.FONT_HERSHEY_DUPLEX, 0.55, color_caja, 1)

        if pausado:
            cv2.putText(frame, "  PAUSADO  ", (cx-90, cy), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0,0,255), 3)

        # --- Panel inferior resultado ---
        if historial_probs:
            ov = frame.copy()
            cv2.rectangle(ov, (x1, y2+5), (x2, y2+85), (20,20,28), -1)
            cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame, mostrar_texto, (x1+8, y2+35),
                        cv2.FONT_HERSHEY_DUPLEX, 1.1, color_resultado, 2)
            cv2.putText(frame, f"Confianza: {confianza:.1f}%", (x1+8, y2+60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_resultado, 1)
            cv2.putText(frame, f"Lat: {lat_ms:.1f}ms  FPS: {fps_prom:.1f}", (x1+8, y2+80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

        # --- Miniatura: SOLO entrada al modelo (pixeles) ---
        if imagen_procesada is not None:
            mini_w, mini_h = 112, 112
            mini_proc = cv2.resize(imagen_procesada, (mini_w, mini_h), interpolation=cv2.INTER_NEAREST)
            mini_proc_rgb = cv2.cvtColor(mini_proc, cv2.COLOR_GRAY2BGR)
            x_mini = w - mini_w - 10
            y_mini = 10
            if x_mini > 0 and y_mini + mini_h < h:
                frame[y_mini:y_mini+mini_h, x_mini:x_mini+mini_w] = mini_proc_rgb
                cv2.rectangle(frame, (x_mini-1, y_mini-1), (x_mini+mini_w, y_mini+mini_h), (100,100,100), 1)
                cv2.putText(frame, "Entrada al modelo", (x_mini-5, y_mini-5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150,150,150), 1)

        cv2.imshow("Fashion MNIST - Categorías ampliadas", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            pausado = not pausado
            print("  PAUSADO" if pausado else "  REANUDADO")
        elif key == ord('s'):
            capturas += 1
            fname = f"captura_{capturas:03d}.png"
            cv2.imwrite(fname, frame)
            print(f"  Captura guardada: {fname}")
        elif key == ord('d') and roi.size > 0:
            fname = f"debug_roi_{int(time.time())}.png"
            cv2.imwrite(fname, roi)
            if imagen_procesada is not None:
                fname2 = f"debug_proc_{int(time.time())}.png"
                cv2.imwrite(fname2, imagen_procesada)
                print(f"  ROI guardada: {fname} y {fname2}")
            else:
                print(f"  ROI guardada: {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n📊 Resumen de la sesión:")
    if latencias:
        print(f"   Latencia promedio: {np.mean(latencias):.1f} ms")
        print(f"   FPS promedio     : {1000/np.mean(latencias):.1f}")
    print(f"   Capturas tomadas  : {capturas}")
    print("="*60)

if __name__ == "__main__":
    main()