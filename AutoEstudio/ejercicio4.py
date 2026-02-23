import pandas as pd

data = {
    "Nombre": ["Ana", "Luis", "Carlos", "Marta", "Jose"],
    "Edad": [18, 20, 19, 21, 17],
    "Nota": [15, 12, 18, 10, 14]
}

df = pd.DataFrame(data)
# 🔴 Ejercicio 4 — Nivel análisis real (como tu CSV)

# 1 Crear rangos de edad en 4 grupos
df["rango_edad"] = pd.qcut(
    df["Edad"],
    q=4,
    labels=["Grupo 1", "Grupo 2", "Grupo 3", "Grupo 4"]
)
resume= df.groupby("rango_edad")["Nota"].agg(["mean", "count"])
print(resume)

# Otra forma de crear rangos de edad definidas por mi
# df["rango_edad"] = pd.cut(
#     df["edad"],
#     bins=4   # divide el rango total de edades en 4 intervalos iguales
# )

# promedios = df.groupby("rango_edad")["nota"].mean()
# print(promedios)

#----------integrantes por grupo
# for grupo, datos in df.groupby("rango_edad"):
#     print("\nGrupo:", grupo)
#     print(datos)

#----------edad y nota por grupo
# for grupo, datos in df.groupby("rango_edad"):
#     print("\nGrupo:", grupo)
#     print(datos[["edad", "nota"]])
# 2 Promedio de nota por rango
promedio = df.groupby("rango_edad")["Nota"].mean()
print("\nPromedio de nota por rango de edad: ")
print(promedio)
# 3 Exportar resultado a CSV
resume.to_csv("promedio_por_rango_edad.csv", index=True)