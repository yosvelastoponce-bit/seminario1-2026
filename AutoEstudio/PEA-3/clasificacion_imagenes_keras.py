# --------- clasificacion de imagenes -------------
# instalar: pip install tensorflow
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

#cargar dataet
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# normalizar datos
x_train = x_train / 255
x_test = x_test / 255

# crear red neuronal para vision artificial

model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# #Entrenar modelo
# model.compile(
#     optimizer='adam',
#     loss='sparse_categorical_crossentropy',
#     metrics=['accuracy']
# )

# model.fit(x_train, y_train, epochs=10)

# Probar el modelo
# model.evaluate(x_test, y_test)


from PIL import Image
import numpy as np

img = Image.open("perro.jpg")
img = img.resize((32,32))

img_array = np.array(img)/255
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

print(prediction)