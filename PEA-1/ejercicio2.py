import pandas as pd

# Definir la ruta del archivo csv
ruta_csv='DATOS.csv'
# Leer el archivo con pandas 
df= pd.read_csv(ruta_csv)
# Describir los datos leidos 
print(df.describe())
# Mostrar el peso minimo
peso_min=df['Peso_kg'].min()
print(f"El peso mínimo es: {peso_min} kg")