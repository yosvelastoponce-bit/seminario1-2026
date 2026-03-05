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
