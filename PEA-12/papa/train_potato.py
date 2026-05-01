import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import matplotlib.pyplot as plt

# Parámetros
IMG_SIZE = 128          # Tamaño de las imágenes (alto, ancho)
BATCH_SIZE = 32
EPOCHS = 30
NUM_CLASSES = 5         # 4 enfermedades/características
TRAIN_DIR = 'dataset/train'
VAL_DIR = 'dataset/val'
MODEL_SAVE_PATH = 'potato_disease_model.h5'

# Data Augmentation para entrenamiento (mejora generalización)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Solo reescalado para validación
val_datagen = ImageDataGenerator(rescale=1./255)

# Cargar imágenes desde las carpetas
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Obtener nombres de las clases
class_names = list(train_generator.class_indices.keys())
print("Clases:", class_names)

# Construcción de la red neuronal convolucional (CNN)
model = models.Sequential([
    # Bloque convolucional 1
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.MaxPooling2D(2, 2),
    
    # Bloque convolucional 2
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Bloque convolucional 3
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Bloque convolucional 4 (para mayor extracción)
    layers.Conv2D(256, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Capa de aplanamiento y capas densas
    layers.Flatten(),
    layers.Dropout(0.5),               # Regularización para evitar overfitting
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation='softmax')   # Salida multiclase
])

# Compilación del modelo
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Callbacks: detención temprana y reducción de learning rate
early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=3,
    min_lr=1e-6
)

# Entrenamiento
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=[early_stop, reduce_lr]
)

# Guardar el modelo entrenado
model.save(MODEL_SAVE_PATH)
print(f"Modelo guardado como {MODEL_SAVE_PATH}")

# Graficar pérdida y exactitud
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.title('Pérdida')
plt.xlabel('Épocas')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Exactitud')
plt.xlabel('Épocas')
plt.legend()

plt.tight_layout()
plt.savefig('training_history.png')
plt.show()

# Evaluación final
loss, acc = model.evaluate(val_generator)
print(f"Precisión en validación: {acc:.4f}")