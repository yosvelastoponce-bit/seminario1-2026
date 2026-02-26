# #funcion logaritmica
# import pandas as pd
# import numpy as np 

# # parametros
# base = 2

# # x debe ser > 0 para log
# x = np.linspace(0.1, 10, 100)
# y = np.log(x) / np.log(base)

# df = pd.DataFrame({
#     "x": x,
#     "y": y
# })

# df.to_csv("logaritmo.csv", index=False)
# print("CSV generado ✔")

# import pandas as pd
# import matplotlib.pyplot as plt

# df = pd.read_csv("logaritmo.csv")

# plt.plot(df["x"], df["y"])
# plt.axhline(0)
# plt.axvline(0)

# plt.title("Funcion logaritmica")
# plt.xlabel("x")
# plt.ylabel("y")
# plt.show()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_csv("logaritmo.csv")

X = np.log(df["x"].values).reshape(-1, 1)
y = df["y"].values

modelo = LinearRegression()
modelo.fit(X, y)

a = modelo.coef_[0]
b = modelo.intercept_

print("Modelo aprendido:")
print(f"y = {a:.4f} ln(x) + {b:.4f}")

# graficar ajuste
x_graf = np.linspace(0.1, 10, 400)
y_pred = modelo.predict(np.log(x_graf).reshape(-1, 1))

plt.scatter(df["x"], df["y"])
plt.plot(x_graf, y_pred)
plt.axhline(0)
plt.axvline(0)
plt.show()