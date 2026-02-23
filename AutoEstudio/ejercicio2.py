import pandas as pd

data = {
    "Nombre": ["Ana", "Luis", "Carlos", "Marta", "Jose"],
    "Edad": [18, 20, 19, 21, 17],
    "Nota": [15, 12, 18, 10, 14]
}

df = pd.DataFrame(data)

# 🟡 Ejercicio 2 — Intermedio

# 1 Crear columna "Aprobado"
df["Aprobado"] = df["Nota"] >= 13
print(df)
# 2 Mostrar solo aprobados
print("\nAlumnos aprobados")
aprobados= df[df["Nota"] >=13]
print(aprobados)

# 3 Ordenar por nota descendente
print("\nAlumnos ordenados por nota descendente")
df_dec = df.sort_values(by="Nota", ascending=False)
print(df_dec)

