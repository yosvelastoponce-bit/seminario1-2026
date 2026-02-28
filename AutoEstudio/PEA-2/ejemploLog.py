import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

#X debe ser > 0
x = np.linspace(1, 50, 30)
y = 5*np.log(x) + 2

X = x.reshape(-1, 1)
X_log = np.log(X)

#Entrenar modelo
modelo = LinearRegression()
modelo.fit(X_log, y)

#Dibujar curva
X_dibujo = np.linspace(1, 60, 200).reshape(-1, 1)
y_pred = modelo.predict(np.log(X_dibujo))

plt.scatter(x, y, label="Datos")
plt.plot(X_dibujo, y_pred, label="Modelo logaritmico")
plt.legend()
plt.grid(True)
plt.show()