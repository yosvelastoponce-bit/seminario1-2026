import pandas as pd

# 🟢 Ejercicio 1 — Básico

# 1 Mostrar solo nombres

# 2 Mostrar alumnos con nota ≥ 13

# 3 Calcular promedio de notas

data ={
    "Nombre": ["Ana", "Luis", "Carlos", "Marta", "Jose"],
    "Edad": [18, 20, 19, 21, 1],
    "Nota": [15, 12, 18, 10, 14]
}

df = pd.DataFrame(data)

# 1
print(df["Nombre"]) 

# 2
print("\nAlumnos con nota mayor o igual a 13")
print(df[df["Nota"] >= 13])

# 3
print("\nPromedio de notas")
print(df["Nota"].mean())