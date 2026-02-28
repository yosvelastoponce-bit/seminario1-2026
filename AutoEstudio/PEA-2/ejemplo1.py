import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

#Datos de ejemplo
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])

X = x.reshape(-1, 1)

#ENtrenando modelo
modelo = LinearRegression()
modelo.fit(X, y)

#Predecir valores para graficar

y_pred = modelo.predict(X) #Calcula valores de la recta

#Graficar
plt.scatter(x, y, label="Datos reales") #Puntos reales
plt.plot(x, y_pred, label="Recta ajustada") #Funcion lineal aprendida
plt.legend()
plt.grid(True)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Regresión lineal básica")
plt.show()