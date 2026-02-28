import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from sklearn.metrics import r2_score

# 🟢 Ejercicio 1 — Recta simple

# Grafica la función:
# y = 3x + 2
# para x desde 0 hasta 10
X = np.array([[0], [1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y= 3* X.flatten() + 2

# Entrenando modelo
modelo = LinearRegression()
modelo.fit(X, y)


#Predecir valores
X_futuro= np.linspace(0, 20, 100).reshape(-1, 1)
y_futuro= modelo.predict(X_futuro)

#Graficar
plt.scatter(X, y, label="Datos reales")
plt.plot(X_futuro, y_futuro, label="Prediccion futura")
plt.legend()
plt.grid(True)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Prediccion con regresion lineal")
plt.show()

print("Pendiente:", modelo.coef_[0])
print("Intercepto:", modelo.intercept_)
print("R2:", r2_score(y, modelo.predict(X)))
