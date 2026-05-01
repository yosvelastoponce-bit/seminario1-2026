"""
=============================================================
  FASHION MNIST - Clasificación Optimizada con Detección
  Automática en Tiempo Real
  
  INSTRUCCIONES PARA EJECUTAR EN TU PC:
  1. Instala dependencias:
     pip install tensorflow numpy matplotlib
  2. Ejecuta:
     python fashion_mnist_optimizado.py
=============================================================
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
import numpy as np
import matplotlib
matplotlib.use('TkAgg')   # Cambia a 'Agg' si no tienes pantalla
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time
import random

# ─────────────────────────────────────────
#  CONFIGURACIÓN
# ─────────────────────────────────────────
EPOCHS        = 15
BATCH_SIZE    = 64
LEARNING_RATE = 0.001
N_AUTO_DETECT = 20   # imágenes a detectar automáticamente al final

CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal',      'Shirt',   'Sneaker',  'Bag',   'Ankle boot'
]
EMOJIS = ['👕','👖','🧥','👗','🧣','👡','👔','👟','👜','👢']

print("=" * 60)
print("  FASHION MNIST — Entrenamiento Optimizado + Detección RT")
print("=" * 60)
print(f"  TensorFlow: {tf.__version__}")

# ─────────────────────────────────────────
#  1. CARGA Y PREPROCESAMIENTO
# ─────────────────────────────────────────
print("\n📦 Cargando Fashion MNIST desde TensorFlow...")
(train_images, train_labels), (test_images, test_labels) = \
    tf.keras.datasets.fashion_mnist.load_data()

# Normalizar píxeles a rango [0, 1]
train_images = train_images.astype("float32") / 255.0
test_images  = test_images.astype("float32")  / 255.0

print(f"   ✅ Entrenamiento : {train_images.shape[0]:,} imágenes  {train_images.shape[1]}×{train_images.shape[2]} px")
print(f"   ✅ Prueba        : {test_images.shape[0]:,}  imágenes")

# ─────────────────────────────────────────
#  2. VISUALIZAR MUESTRA DEL DATASET
# ─────────────────────────────────────────
print("\n🖼️  Mostrando muestra del dataset...")
plt.figure(figsize=(12, 5))
plt.suptitle("Muestra del Dataset Fashion MNIST (25 imágenes)", fontsize=13, fontweight='bold')
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.xticks([]); plt.yticks([]); plt.grid(False)
    plt.imshow(train_images[i], cmap=plt.cm.binary)
    plt.xlabel(CLASS_NAMES[train_labels[i]], fontsize=7)
plt.tight_layout()
plt.savefig("00_muestra_dataset.png", dpi=130, bbox_inches='tight')
plt.show()
print("   💾 Guardado: 00_muestra_dataset.png")

# ─────────────────────────────────────────
#  3. ARQUITECTURA OPTIMIZADA
#     Flatten → Dense(512,ReLU+BN+Drop0.3)
#             → Dense(256,ReLU+BN+Drop0.3)
#             → Dense(128,ReLU+Drop0.2)
#             → Dense(10)  [logits]
#
#  Por qué es la mejor combinación:
#   • ReLU: sin vanishing-gradient, convergencia rápida
#   • BatchNorm: estabiliza y acelera el entrenamiento
#   • Dropout: regulariza y reduce sobreajuste
#   • Adam lr=0.001: optimizador adaptativo ideal
# ─────────────────────────────────────────
print("\n🏗️  Construyendo arquitectura optimizada...")

model = tf.keras.Sequential([
    # Entrada: aplana imagen 28×28 → vector 784
    tf.keras.layers.Flatten(input_shape=(28, 28), name="entrada"),

    # Bloque 1 — 512 neuronas
    tf.keras.layers.Dense(512, name="dense_512"),
    tf.keras.layers.BatchNormalization(name="bn_1"),
    tf.keras.layers.Activation('relu', name="relu_1"),
    tf.keras.layers.Dropout(0.3, name="dropout_1"),

    # Bloque 2 — 256 neuronas
    tf.keras.layers.Dense(256, name="dense_256"),
    tf.keras.layers.BatchNormalization(name="bn_2"),
    tf.keras.layers.Activation('relu', name="relu_2"),
    tf.keras.layers.Dropout(0.3, name="dropout_2"),

    # Bloque 3 — 128 neuronas
    tf.keras.layers.Dense(128, activation='relu', name="dense_128"),
    tf.keras.layers.Dropout(0.2, name="dropout_3"),

    # Salida — 10 clases (logits, sin activación)
    tf.keras.layers.Dense(10, name="salida")
], name="FashionMNIST_Optimizado")                                                                                                                                                                                                           

model.summary()

# ─────────────────────────────────────────
#  4. COMPILACIÓN
# ─────────────────────────────────────────
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy', patience=4,
        restore_best_weights=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=2, verbose=1
    )
]

# ─────────────────────────────────────────
#  5. ENTRENAMIENTO
# ─────────────────────────────────────────
print("\n🚀 Iniciando entrenamiento...\n")
t0 = time.time()

history = model.fit(
    train_images, train_labels,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.15,
    callbacks=callbacks,
    verbose=1
)

t_train = time.time() - t0
epocas_reales = len(history.history['accuracy'])
print(f"\n⏱  Entrenamiento completado en {t_train:.1f} s ({epocas_reales} épocas)")

# ─────────────────────────────────────────
#  6. EVALUACIÓN EN CONJUNTO DE PRUEBA
# ─────────────────────────────────────────
print("\n📊 Evaluando en conjunto de prueba...")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"   🎯 Precisión en prueba : {test_acc * 100:.2f}%")
print(f"   📉 Pérdida en prueba   : {test_loss:.4f}")

# ─────────────────────────────────────────
#  7. MODELO CON SOFTMAX PARA PROBABILIDADES
# ─────────────────────────────────────────
prob_model = tf.keras.Sequential([model, tf.keras.layers.Softmax()])

# ─────────────────────────────────────────
#  8. DETECCIÓN AUTOMÁTICA EN TIEMPO REAL
#     Selecciona N imágenes aleatorias del
#     conjunto de prueba y las clasifica
#     imagen por imagen, midiendo latencia.
# ─────────────────────────────────────────
# ... (todo el código anterior: carga, entrenamiento, gráficas hasta la sección 7)
# Después de obtener prob_model (Softmax)

# -------------------------------
# 8. DETECCIÓN EN TIEMPO REAL CON CÁMARA
# -------------------------------
print("\n" + "=" * 60)
print("  🎥 DETECCIÓN EN TIEMPO REAL CON CÁMARA")
print("  Presiona 'q' para salir")
print("=" * 60)

import cv2

def procesar_region(region_bgr):
    """Convierte la región de la cámara al formato que espera el modelo"""
    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (28, 28))
    inverted = 255 - resized  # Fashion MNIST tiene fondo negro, dígito blanco
    normalized = inverted / 255.0
    input_tensor = np.expand_dims(normalized, axis=0)  # (1,28,28)
    return input_tensor

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: No se pudo abrir la cámara.")
    exit()

# Variables para medir latencia y fps
frame_count = 0
latency_sum = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 600))
    h, w = frame.shape[:2]

    # Área de interés (cuadro central)
    box_size = 240
    x1 = w//2 - box_size//2
    y1 = h//2 - box_size//2
    x2 = w//2 + box_size//2
    y2 = h//2 + box_size//2

    roi = frame[y1:y2, x1:x2]
    if roi.size > 0:
        t_start = time.perf_counter()
        input_tensor = procesar_region(roi)
        probs = prob_model.predict(input_tensor, verbose=0)[0]
        latency_ms = (time.perf_counter() - t_start) * 1000

        pred_label = np.argmax(probs)
        confidence = probs[pred_label] * 100
        nombre = CLASS_NAMES[pred_label]
        emoji = EMOJIS[pred_label]

        # Actualizar estadísticas de latencia
        frame_count += 1
        latency_sum += latency_ms
        avg_latency = latency_sum / frame_count

        # --- Interfaz visual estilo moda ---
        # Barra superior
        cv2.rectangle(frame, (0, 0), (w, 70), (30, 30, 40), -1)
        cv2.putText(frame, "FASHION MNIST - DETECTOR EN VIVO", (15, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 215, 0), 2)
        cv2.putText(frame, f"Presiona 'q' para salir", (15, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Cuadro de detección
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
        cv2.putText(frame, "COLOCA AQUI LA PRENDA", (x1+5, y1-8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 255), 1)

        # Resultado
        if confidence > 60:
            color_texto = (0, 255, 0)   # verde
        else:
            color_texto = (0, 0, 255)   # rojo (poca confianza)

        texto_principal = f"{emoji} {nombre}   {confidence:.1f}%"
        cv2.putText(frame, texto_principal, (20, h-80),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, color_texto, 2)
        cv2.putText(frame, f"Latencia: {latency_ms:.1f} ms   (prom: {avg_latency:.1f} ms)",
                    (20, h-40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    # Mostrar en ventana
    cv2.imshow("Deteccion de Moda en Tiempo Real", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n✅ Sesión de cámara finalizada.")
# ─────────────────────────────────────────
#  9. GRÁFICA — HISTORIAL DE ENTRENAMIENTO
# ─────────────────────────────────────────
ep = range(1, epocas_reales + 1)

fig1, axes = plt.subplots(1, 2, figsize=(14, 5))
fig1.suptitle("Historial de Entrenamiento — Fashion MNIST Optimizado",
              fontsize=14, fontweight='bold')

axes[0].plot(ep, history.history['accuracy'],     'b-o', label='Entrenamiento')
axes[0].plot(ep, history.history['val_accuracy'], 'r-s', label='Validación')
axes[0].set_title("Precisión por Época")
axes[0].set_xlabel("Época"); axes[0].set_ylabel("Accuracy")
axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[0].set_ylim([0.6, 1.0])

axes[1].plot(ep, history.history['loss'],     'b-o', label='Entrenamiento')
axes[1].plot(ep, history.history['val_loss'], 'r-s', label='Validación')
axes[1].set_title("Pérdida por Época")
axes[1].set_xlabel("Época"); axes[1].set_ylabel("Loss")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("01_historial_entrenamiento.png", dpi=150, bbox_inches='tight')
plt.show()
print("\n💾 Guardado: 01_historial_entrenamiento.png")

# ─────────────────────────────────────────
#  10. GRÁFICA — DETECCIONES AUTOMÁTICAS
# ─────────────────────────────────────────
fig2, axes2 = plt.subplots(4, 5, figsize=(18, 14))
fig2.suptitle(
    f"Detecciones Automáticas en Tiempo Real\n"
    f"Acc RT: {acc_rt:.1f}%  |  Latencia prom: {lat_pr:.1f} ms/img  |  "
    f"Acc Test global: {test_acc * 100:.2f}%",
    fontsize=13, fontweight='bold'
)

for ax, r in zip(axes2.flat, resultados):
    ax.imshow(test_images[r["idx"]], cmap='gray')
    ax.set_xticks([]); ax.set_yticks([])
    color  = '#2196F3' if r["ok"] else '#F44336'
    borde  = '#1565C0' if r["ok"] else '#B71C1C'
    for sp in ax.spines.values():
        sp.set_edgecolor(borde); sp.set_linewidth(3)
    titulo = (f"{'✅' if r['ok'] else '❌'} {CLASS_NAMES[r['pred']]}\n"
              f"{r['conf']:.1f}%  {r['lat']:.0f}ms")
    if not r["ok"]:
        titulo += f"\n(Real: {CLASS_NAMES[r['true']]})"
    ax.set_title(titulo, fontsize=8.5, color=color, fontweight='bold', pad=3)

plt.tight_layout()
plt.savefig("02_detecciones_automaticas.png", dpi=150, bbox_inches='tight')
plt.show()
print("💾 Guardado: 02_detecciones_automaticas.png")

# ─────────────────────────────────────────
#  11. GRÁFICA — BARRAS DE PROBABILIDAD
# ─────────────────────────────────────────
fig3, axes3 = plt.subplots(4, 5, figsize=(20, 13))
fig3.suptitle("Distribución de Probabilidades por Detección",
              fontsize=13, fontweight='bold')

for ax, r in zip(axes3.flat, resultados):
    cols = ['#9E9E9E'] * 10
    cols[r["true"]] = '#4CAF50'                          # verde = clase real
    cols[r["pred"]] = '#F44336' if not r["ok"] else '#2196F3'  # rojo/azul = predicho

    ax.bar(range(10), r["probs"], color=cols, edgecolor='white', linewidth=0.5)
    ax.set_xticks(range(10))
    ax.set_xticklabels([c[:4] for c in CLASS_NAMES], rotation=45, fontsize=6, ha='right')
    ax.set_ylim([0, 1]); ax.set_yticks([0, 0.5, 1])
    ax.tick_params(axis='y', labelsize=7)
    ax.set_title(f"{'✅' if r['ok'] else '❌'} {CLASS_NAMES[r['pred']][:10]}",
                 fontsize=8, fontweight='bold',
                 color='#2196F3' if r["ok"] else '#F44336')
    ax.grid(axis='y', alpha=0.3)
    # Leyenda mini
    p_v = mpatches.Patch(color='#4CAF50', label='Real')
    p_p = mpatches.Patch(color='#2196F3', label='Pred')
    ax.legend(handles=[p_v, p_p], fontsize=5, loc='upper right')

plt.tight_layout()
plt.savefig("03_probabilidades_deteccion.png", dpi=150, bbox_inches='tight')
plt.show()
print("💾 Guardado: 03_probabilidades_deteccion.png")

# ─────────────────────────────────────────
#  12. TABLA RESUMEN FINAL
# ─────────────────────────────────────────
fig4, ax4 = plt.subplots(figsize=(11, 5))
ax4.axis('off')

filas = [
    ["Arquitectura", "Flatten → 512(ReLU+BN+Drop0.3) → 256(ReLU+BN+Drop0.3) → 128(ReLU+Drop0.2) → 10"],
    ["Activación capas ocultas", "ReLU  (sin vanishing-gradient, convergencia rápida)"],
    ["Activación salida",        "Softmax  (probabilidades normalizadas)"],
    ["Regularización",           "Dropout 0.30 / 0.20  +  BatchNormalization"],
    ["Optimizador",              f"Adam  lr={LEARNING_RATE}  +  ReduceLROnPlateau"],
    ["Épocas entrenadas",        str(epocas_reales)],
    ["Acc. entrenamiento",       f"{history.history['accuracy'][-1] * 100:.2f}%"],
    ["Acc. validación",          f"{history.history['val_accuracy'][-1] * 100:.2f}%"],
    ["Acc. test global",         f"{test_acc * 100:.2f}%"],
    ["Acc. detección RT",        f"{acc_rt:.1f}%  ({n_ok}/{len(resultados)} correctas)"],
    ["Latencia prom./imagen",    f"{lat_pr:.2f} ms"],
    ["Throughput",               f"{1000 / lat_pr:.0f} imágenes/segundo"],
    ["Tiempo de entrenamiento",  f"{t_train:.1f} s"],
]

tbl = ax4.table(
    cellText=filas,
    colLabels=["Parámetro", "Valor"],
    cellLoc='left', loc='center',
    colWidths=[0.32, 0.65]
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 1.6)

for (row, col), cell in tbl.get_celld().items():
    if row == 0:
        cell.set_facecolor('#1565C0')
        cell.set_text_props(color='white', fontweight='bold')
    elif row % 2 == 0:
        cell.set_facecolor('#E3F2FD')
    else:
        cell.set_facecolor('#FFFFFF')

ax4.set_title("📊 Resumen Completo — Modelo Optimizado Fashion MNIST",
              fontsize=13, fontweight='bold', pad=20)
fig4.tight_layout()
plt.savefig("04_resumen_modelo.png", dpi=150, bbox_inches='tight')
plt.show()
print("💾 Guardado: 04_resumen_modelo.png")

# ─────────────────────────────────────────
#  RESUMEN FINAL EN CONSOLA
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  ✅  PROCESO COMPLETADO EXITOSAMENTE")
print("=" * 60)
print(f"  🎯 Precisión test global  : {test_acc * 100:.2f}%")
print(f"  🤖 Precisión detección RT : {acc_rt:.1f}%")
print(f"  ⚡ Latencia por imagen    : {lat_pr:.2f} ms")
print(f"  🏎️  Throughput            : {1000 / lat_pr:.0f} imgs/s")
print(f"  ⏱  Tiempo entrenamiento   : {t_train:.1f} s")
print("=" * 60)
print("\n  Archivos generados:")
print("    📄 00_muestra_dataset.png")
print("    📄 01_historial_entrenamiento.png")
print("    📄 02_detecciones_automaticas.png")
print("    📄 03_probabilidades_deteccion.png")
print("    📄 04_resumen_modelo.png")
print("    📄 04_resumen_modelo.png")