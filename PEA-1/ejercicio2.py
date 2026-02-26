import pandas as pd

ruta_csv='DATOS.csv'

df= pd.read_csv(ruta_csv)

print(df.describe())

peso_min=df['Peso_kg'].min()
print(f"El peso mínimo es: {peso_min} kg")