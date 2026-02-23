import pandas as pd

data={
    "Nombre": ["Ana", "Luis", "Carlos", "Marta", "Jose"],
    "Edad": [18, 20, 19, 21, 17],
    "Nota": [15, 12, 18, 10, 14]
}
df=pd.DataFrame(data)

# 🟠 Ejercicio 3 — Nivel entrevista

# 1 Promedio de nota de aprobados y desaprobados
# print("\nPromedio de notas: ")
# df["Aprobado"] = df["Nota"] >= 13

# promedios= df.groupby("Aprobado")["Nota"].mean()

# print("Promedio desaprobados: ", promedios[False])
# print("Promedio aprobados: ", promedios[True])

#sin crear la columna "Aprobado"
prom_aprobados = df.loc[df["Nota"] >= 13, "Nota"].mean()
prom_desaprobados = df.loc[df["Nota"] <13, "Nota"].mean()

print("Promedio aprobados: ", prom_aprobados)
print("Promedio desaprobados: ", prom_desaprobados)
# 2 Alumno con mayor nota
print("\nAlumno con mayor nota: ")
nota_mayor= df.loc[df["Nota"].idxmax(), "Nombre"]
print(nota_mayor)

# 3 Porcentaje de aprobados
porc_aprobados = df.loc[df["Nota"] >= 13].shape[0] / df.shape[0] * 100
print("\nPorcentaje de aprobados: ", porc_aprobados)
# a=df["Aprobado"].mean() * 100

# print(a)