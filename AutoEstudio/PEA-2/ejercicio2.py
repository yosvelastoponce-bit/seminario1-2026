import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


#Datos 
x = np.array([2, 3, 4])
y = np.array([0, 1, 2])

X = x.reshape(-1, 1)

#Entrenamiento
modelo = LinearRegression()
modelo.fit(X, y)

#Predicciones

X_pred= np.linspace(1, 7, 100).reshape(-1, 1)
y_pred = modelo.predict(X_pred)
#Graficar
plt.scatter(x, y)
plt.plot(X_pred, y_pred)

ax=plt.gca()

ax.spines["left"].set_position("zero")
ax.spines["bottom"].set_position("zero")

ax.spines["right"].set_color("none")
ax.spines["top"].set_color("none")

plt.grid(True)
plt.legend()
plt.show()