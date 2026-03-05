import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

#Datos
ruta_csv='desarrollo_software.csv'

df = pd.read_csv(ruta_csv)

X = df[["Numero_Desarrolladores"]] # doble corchete porque debe ser matriz
y = df["Proyectos_Entregados"]

# Dividir datos entre entrenamiento y prueba 
# 80% entrenamiento
# 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Crear y entrenar modelo 
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# Ver la ecuacion de la recta
pendiente = modelo.coef_[0]
intercepto = modelo.intercept_

# y=pendiente∗X+intercepto
print("Pendiente:", pendiente)
print("Intercepto:", intercepto)

# Evaluar modelo
y_pred = modelo.predict(X_test)

# R² cercano a 1 → modelo bueno
# R² cercano a 0 → modelo malo
print("Error cuadrático medio:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# Graficar 
plt.scatter(X_test, y_test)
plt.plot(X_test, y_pred)
plt.xlabel("Numero de Desarrolladores")
plt.ylabel("Proyectos Entregados")
plt.title("Regresión Lineal")
plt.show()