import numpy as np 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

#Datos
x = np.array([0, 5, 10, 15, 20])
y = np.array([100, 90, 80, 70, 60])

X = x.reshape(-1, 1)

modelo = LinearRegression()
modelo.fit(X, y)

y_pred = modelo.predict(X)

plt.scatter(x, y)
plt.plot(x, y_pred)
plt.xlabel("Tiempo de vuelo")
plt.ylabel("Bateria (%)")
plt.title("Consumo de bateria del dron")
plt.show(34)