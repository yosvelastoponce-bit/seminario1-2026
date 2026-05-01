"""
=============================================================
  ARCHIVO 1: ENTRENAR Y GUARDAR EL MODELO
  
  Ejecutar PRIMERO:
      python 01_entrenar_modelo.py
      
  Genera:
      - modelo_fashion.keras   (modelo entrenado)
      - 00_muestra_dataset.png
      - 01_historial_entrenamiento.png
      - 02_detecciones_test.png
      - 03_probabilidades.png
      - 04_resumen_modelo.png
=============================================================
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Sin ventana emergente; usa 'TkAgg' si quieres verlas
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time
import random

# ──────────────────────────────────────────────────────────
#  CONFIGURACIÓN
# ──────────────────────────────────────────────────────────
EPOCHS        = 15
BATCH_SIZE    = 64
LEARNING_RATE = 0.001
N_DETECT      = 20          # imágenes aleatorias para evaluar al final
MODELO_PATH   = "modelo_fashion.keras"

CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal',      'Shirt',   'Sneaker',  'Bag',   'Ankle boot'
]

print("=" * 60)
print("  FASHION MNIST — Entrenamiento Optimizado")
print("=" * 60)
print(f"  TensorFlow : {tf.__version__}")

# ──────────────────────────────────────────────────────────
#  1. CARGA Y PREPROCESAMIENTO
# ──────────────────────────────────────────────────────────
print("\n📦 Cargando Fashion MNIST...")
(train_images, train_labels), (test_images, test_labels) = \
    tf.keras.datasets.fashion_mnist.load_data()

train_images = train_images.astype("float32") / 255.0
test_images  = test_images.astype("float32")  / 255.0

print(f"   Entrenamiento : {train_images.shape[0]:,} imágenes  {train_images.shape[1]}x{train_images.shape[2]} px")
print(f"   Prueba        : {test_images.shape[0]:,}  imágenes")

# ──────────────────────────────────────────────────────────
#  2. MUESTRA DEL DATASET
# ──────────────────────────────────────────────────────────
print("\n Guardando muestra del dataset...")
fig, axes = plt.subplots(5, 5, figsize=(10, 10))
fig.suptitle("Muestra Fashion MNIST — 25 imágenes de entrenamiento",
             fontsize=13, fontweight='bold')
for i, ax in enumerate(axes.flat):
    ax.imshow(train_images[i], cmap='binary')
    ax.set_title(CLASS_NAMES[train_labels[i]], fontsize=8)
    ax.axis('off')
plt.tight_layout()
plt.savefig("00_muestra_dataset.png", dpi=130, bbox_inches='tight')
plt.close()
print("   Guardado: 00_muestra_dataset.png")

# ──────────────────────────────────────────────────────────
#  3. ARQUITECTURA OPTIMIZADA
#
#  Flatten → Dense(512) + BN + ReLU + Dropout(0.3)
#          → Dense(256) + BN + ReLU + Dropout(0.3)
#          → Dense(128)        + ReLU + Dropout(0.2)
#          → Dense(10)  [logits → Softmax en predicción]
#
#  Razones de esta combinación:
#    ReLU      → sin vanishing-gradient, rápido
#    BatchNorm → estabiliza y acelera el entrenamiento
#    Dropout   → regulariza, reduce sobreajuste
#    Adam      → optimizador adaptativo, ideal para clasificación
# ──────────────────────────────────────────────────────────
print("\n Construyendo modelo...")

model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28), name="entrada"),

    # Bloque 1
    tf.keras.layers.Dense(512, name="dense_512"),
    tf.keras.layers.BatchNormalization(name="bn_1"),
    tf.keras.layers.Activation('relu', name="relu_1"),
    tf.keras.layers.Dropout(0.3, name="dropout_1"),

    # Bloque 2
    tf.keras.layers.Dense(256, name="dense_256"),
    tf.keras.layers.BatchNormalization(name="bn_2"),
    tf.keras.layers.Activation('relu', name="relu_2"),
    tf.keras.layers.Dropout(0.3, name="dropout_2"),

    # Bloque 3
    tf.keras.layers.Dense(128, activation='relu', name="dense_128"),
    tf.keras.layers.Dropout(0.2, name="dropout_3"),

    # Salida (logits)
    tf.keras.layers.Dense(10, name="salida")
], name="FashionMNIST_Opt")

model.summary()

# ──────────────────────────────────────────────────────────
#  4. COMPILACIÓN
# ──────────────────────────────────────────────────────────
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
        monitor='val_loss', factor=0.5, patience=2, verbose=1
    )
]

# ──────────────────────────────────────────────────────────
#  5. ENTRENAMIENTO
# ──────────────────────────────────────────────────────────
print("\n Iniciando entrenamiento...\n")
t0 = time.time()

history = model.fit(
    train_images, train_labels,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.15,
    callbacks=callbacks,
    verbose=1
)

t_train   = time.time() - t0
n_epocas  = len(history.history['accuracy'])
print(f"\n Entrenamiento listo en {t_train:.1f}s  ({n_epocas} epocas)")

# ──────────────────────────────────────────────────────────
#  6. EVALUACIÓN EN TEST
# ──────────────────────────────────────────────────────────
print("\n Evaluando en conjunto de prueba...")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"   Precision test : {test_acc * 100:.2f}%")
print(f"   Perdida test   : {test_loss:.4f}")

# ──────────────────────────────────────────────────────────
#  7. GUARDAR MODELO
# ──────────────────────────────────────────────────────────
model.save(MODELO_PATH)
print(f"\n Modelo guardado en: {MODELO_PATH}")

# ──────────────────────────────────────────────────────────
#  8. DETECCIONES ALEATORIAS DEL TEST
# ──────────────────────────────────────────────────────────
print(f"\n Detectando {N_DETECT} imágenes aleatorias del test...")

prob_model = tf.keras.Sequential([model, tf.keras.layers.Softmax()])
indices    = random.sample(range(len(test_images)), N_DETECT)
resultados = []

print(f"\n  {'#':<4} {'Real':<15} {'Predicho':<15} {'Conf':>7} {'Lat(ms)':>9} OK?")
print("  " + "-" * 58)

for rank, idx in enumerate(indices, 1):
    img_s = np.expand_dims(test_images[idx], 0)
    t1    = time.perf_counter()
    probs = prob_model.predict(img_s, verbose=0)[0]
    lat   = (time.perf_counter() - t1) * 1000

    pl  = np.argmax(probs)
    tl  = test_labels[idx]
    ok  = pl == tl
    resultados.append({"idx": idx, "true": tl, "pred": pl,
                       "conf": probs[pl] * 100, "lat": lat,
                       "ok": ok, "probs": probs})

    print(f"  {rank:<4} {CLASS_NAMES[tl]:<15} {CLASS_NAMES[pl]:<15} "
          f"{probs[pl]*100:>6.1f}% {lat:>7.1f}ms  {'OK' if ok else 'X'}")

n_ok   = sum(r["ok"] for r in resultados)
acc_rt = n_ok / N_DETECT * 100
lat_pr = np.mean([r["lat"] for r in resultados])
print(f"\n  Precision : {n_ok}/{N_DETECT} = {acc_rt:.1f}%")
print(f"  Latencia  : {lat_pr:.1f} ms/imagen  |  {1000/lat_pr:.0f} imgs/s")

# ──────────────────────────────────────────────────────────
#  9. GRÁFICA — HISTORIAL
# ──────────────────────────────────────────────────────────
ep = range(1, n_epocas + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Historial de Entrenamiento — Fashion MNIST",
             fontsize=14, fontweight='bold')

axes[0].plot(ep, history.history['accuracy'],     'b-o', label='Entrena.')
axes[0].plot(ep, history.history['val_accuracy'], 'r-s', label='Valida.')
axes[0].set_title("Precision por Epoca")
axes[0].set_xlabel("Epoca"); axes[0].set_ylabel("Accuracy")
axes[0].legend(); axes[0].grid(alpha=0.3); axes[0].set_ylim([0.6, 1.0])

axes[1].plot(ep, history.history['loss'],     'b-o', label='Entrena.')
axes[1].plot(ep, history.history['val_loss'], 'r-s', label='Valida.')
axes[1].set_title("Perdida por Epoca")
axes[1].set_xlabel("Epoca"); axes[1].set_ylabel("Loss")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("01_historial_entrenamiento.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n Guardado: 01_historial_entrenamiento.png")

# ──────────────────────────────────────────────────────────
#  10. GRÁFICA — DETECCIONES GRID
# ──────────────────────────────────────────────────────────
fig, axes2 = plt.subplots(4, 5, figsize=(18, 14))
fig.suptitle(f"Detecciones Aleatorias del Test — Acc: {acc_rt:.1f}%  |  "
             f"Test global: {test_acc*100:.2f}%  |  Lat: {lat_pr:.1f}ms/img",
             fontsize=12, fontweight='bold')

for ax, r in zip(axes2.flat, resultados):
    ax.imshow(test_images[r["idx"]], cmap='gray')
    ax.set_xticks([]); ax.set_yticks([])
    color = '#2196F3' if r["ok"] else '#F44336'
    for sp in ax.spines.values():
        sp.set_edgecolor('#1565C0' if r["ok"] else '#B71C1C')
        sp.set_linewidth(3)
    titulo = f"{'OK' if r['ok'] else 'X'} {CLASS_NAMES[r['pred']]}\n{r['conf']:.1f}%  {r['lat']:.0f}ms"
    if not r["ok"]:
        titulo += f"\nReal: {CLASS_NAMES[r['true']]}"
    ax.set_title(titulo, fontsize=8.5, color=color, fontweight='bold', pad=3)

plt.tight_layout()
plt.savefig("02_detecciones_test.png", dpi=150, bbox_inches='tight')
plt.close()
print(" Guardado: 02_detecciones_test.png")

# ──────────────────────────────────────────────────────────
#  11. GRÁFICA — BARRAS DE PROBABILIDAD
# ──────────────────────────────────────────────────────────
fig, axes3 = plt.subplots(4, 5, figsize=(20, 13))
fig.suptitle("Probabilidades por Clase — cada deteccion",
             fontsize=13, fontweight='bold')

for ax, r in zip(axes3.flat, resultados):
    cols = ['#9E9E9E'] * 10
    cols[r["true"]] = '#4CAF50'
    cols[r["pred"]] = '#F44336' if not r["ok"] else '#2196F3'
    ax.bar(range(10), r["probs"], color=cols, edgecolor='white', lw=0.5)
    ax.set_xticks(range(10))
    ax.set_xticklabels([c[:4] for c in CLASS_NAMES],
                       rotation=45, fontsize=6, ha='right')
    ax.set_ylim([0, 1]); ax.set_yticks([0, 0.5, 1])
    ax.tick_params(axis='y', labelsize=7)
    ax.set_title(f"{'OK' if r['ok'] else 'X'} {CLASS_NAMES[r['pred']][:10]}",
                 fontsize=8, fontweight='bold',
                 color='#2196F3' if r["ok"] else '#F44336')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(handles=[
        mpatches.Patch(color='#4CAF50', label='Real'),
        mpatches.Patch(color='#2196F3', label='Pred')
    ], fontsize=5, loc='upper right')

plt.tight_layout()
plt.savefig("03_probabilidades.png", dpi=150, bbox_inches='tight')
plt.close()
print(" Guardado: 03_probabilidades.png")

# ──────────────────────────────────────────────────────────
#  12. GRÁFICA — TABLA RESUMEN
# ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
ax.axis('off')

filas = [
    ["Arquitectura",           "Flatten→512(ReLU+BN+Drop0.3)→256(ReLU+BN+Drop0.3)→128(ReLU+Drop0.2)→10"],
    ["Activacion ocultas",     "ReLU — sin vanishing-gradient, convergencia rapida"],
    ["Activacion salida",      "Softmax — probabilidades normalizadas"],
    ["Regularizacion",         "Dropout 0.30/0.20 + BatchNormalization"],
    ["Optimizador",            f"Adam lr={LEARNING_RATE} + ReduceLROnPlateau"],
    ["Epocas entrenadas",      str(n_epocas)],
    ["Acc. entrenamiento",     f"{history.history['accuracy'][-1]*100:.2f}%"],
    ["Acc. validacion",        f"{history.history['val_accuracy'][-1]*100:.2f}%"],
    ["Acc. test global",       f"{test_acc*100:.2f}%"],
    ["Acc. deteccion aleatoria", f"{acc_rt:.1f}%  ({n_ok}/{N_DETECT})"],
    ["Latencia prom/imagen",   f"{lat_pr:.2f} ms"],
    ["Throughput",             f"{1000/lat_pr:.0f} imagenes/segundo"],
    ["Tiempo entrenamiento",   f"{t_train:.1f} s"],
]

tbl = ax.table(cellText=filas,
               colLabels=["Parametro", "Valor"],
               cellLoc='left', loc='center',
               colWidths=[0.32, 0.65])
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

ax.set_title("Resumen — Modelo Optimizado Fashion MNIST",
             fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("04_resumen_modelo.png", dpi=150, bbox_inches='tight')
plt.close()
print(" Guardado: 04_resumen_modelo.png")

# ──────────────────────────────────────────────────────────
#  RESUMEN FINAL
# ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  PROCESO COMPLETADO")
print("=" * 60)
print(f"  Precision test global    : {test_acc*100:.2f}%")
print(f"  Precision deteccion test : {acc_rt:.1f}%")
print(f"  Latencia por imagen      : {lat_pr:.2f} ms")
print(f"  Throughput               : {1000/lat_pr:.0f} imgs/s")
print(f"  Tiempo entrenamiento     : {t_train:.1f} s")
print("=" * 60)
print("\n  Archivos generados:")
print(f"    modelo_fashion.keras")
print(f"    00_muestra_dataset.png")
print(f"    01_historial_entrenamiento.png")
print(f"    02_detecciones_test.png")
print(f"    03_probabilidades.png")
print(f"    04_resumen_modelo.png")
print("\n  Ahora ejecuta:  python 02_camara_tiempo_real.py")