import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ===== 1. Leer CSV =====
df = pd.read_csv("hiperbola_horizontal.csv")

x = df["x"].values
y = df["y"].values.reshape(-1, 1)

# ===== 2. Usamos solo rama derecha para entrenar =====
mask = x > 0
x_train = x[mask]
y_train = y[mask]

# ===== 3. Transformación matemática =====
# x ≈ a * sqrt(1 + (y^2)/b^2)
X_transformado = np.sqrt(1 + y_train**2)

# ===== 4. Entrenar modelo =====
modelo = LinearRegression()
modelo.fit(X_transformado, x_train)

a = modelo.coef_[0]
b = modelo.intercept_

print("Modelo aprendido:")
print(f"x = {a:.4f} * sqrt(1 + y^2) + {b:.4f}")

# ===== 5. Graficar ambas ramas =====
y_graf = np.linspace(-6, 6, 400).reshape(-1, 1)
X_graf = np.sqrt(1 + y_graf**2)

x_derecha = modelo.predict(X_graf)
x_izquierda = -x_derecha

plt.scatter(x, y)
plt.plot(x_derecha, y_graf)
plt.plot(x_izquierda, y_graf)

# ===== Ejes tipo plano cartesiano =====
plt.axhline(0)
plt.axvline(0)

plt.title("Ajuste de hipérbola horizontal")
plt.xlabel("x")
plt.ylabel("y")
plt.show()