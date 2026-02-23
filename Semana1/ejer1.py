import pandas as pd

# Separar por rangos estadísticos según el peso
# 1. Cargar datos
df = pd.read_csv('DATOS.csv')

# 2. Crear rango por percentil de peso
df["rango_peso"] = pd.qcut(
    df["Peso_kg"],
    5,
    labels=["Min", "25%", "50%", "75%", "Max"]
)
print(df.head())
# Separar por percentils de peso
for rango, datos in df.groupby("rango_peso"):
    print(f"\n== Rango {rango} ==")
    print(datos[["Nombre", "Peso_kg"]].to_string(index=True))