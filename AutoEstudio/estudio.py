import pandas as pd

df = pd.read_csv('DATOS.csv')

#Guardar el resultado en un nuevo archivo CSV
df.to_csv("resultado.csv", index=False)

#explorar los datos
# print(df.head())  #primeras filas del DataFrame
# print(df.tail())  #últimas filas del DataFrame
# print(df.info())  # tipos de datos
# print(df.shape)   #filas y columnas
# print(df.columns) #nombres de columnas
# print(df.describe()) # resumen estadistico

# seleccionar datos
# print(df["Nota"]) #seleccionar una columna
# print(df[["Nombre", "Nota"]]) #seleccionar varias columnas

# print(df.iloc[0]) #seleccionar la primera fila
# print(df.iloc[0:2]) #seleccionar las filas 0 y 1

# print(df.loc[0]) #seleccionar por etiqueta

# 5 FILTRAR DATOS
# print("\nFiltrar por nota mayor o igual a 13")
# print(df[df["Nota"] >= 13]) #seleccionar filas donde la nota es mayor o igual a 13

# #condiciones multiples
# print("\nFiltrar por nota mayor o igual a 13 y edad mayor o igual a 18")
# print(df[(df["Nota"] >= 13) & (df["Edad"] >= 18)]) #seleccionar filas donde la nota es mayor o igual a 13 y la edad es mayor o igual a 18

# #guardar resultado

# aprobados= df[df["Nota"] >= 13]
# aprobados.to_csv("aprobados.csv", index=False)

# 6 CREAR Y MODIFICAR COLUMNAS
# print("\nCrear una nueva columna 'Aprobado' que indica si la nota es mayor o igual a 13")

# df["Aprobado"] = df["Nota"] >= 13 #crear una nueva columna "Aprobado" que indica si la nota es mayor o igual a 13
# df["Edad_x_2"] = df["Edad"] * 2 #crear una nueva columna "Edad_x_2" que es el doble de la edad

# #aplicando formula
# df["NotaFinal"] = df["Nota"] * 1.1 
# print(df.head())

# 7 Estadisticas rapidas
print("\nEstadisticas")
print("Promedio: ", df["Nota"].mean()) #promedio de la columna "Nota"
print("Maxima: ", df["Nota"].max()) #valor máximo de la columna "Nota"
print("Minima: ", df["Nota"].min()) #valor mínimo de la columna "Nota"
print("Desviacion estandar: ", df["Nota"].std()) #desviación estándar de la columna "Nota"

#conteos
# print("\nConteo de aprobados y reprobados")
# print(df["Aprobado"].value_counts()) #conteo de valores únicos en la columna "Aprobado"

# 8 AGRUPAR DATOS 
df.groupby("Aprobado")["Nota"].mean() #calcular el promedio de la columna "Nota" agrupado por la columna "Aprobado"

#varias metricas
df.groupby("Aprobado")["Nota"].agg(["mean", "max", "count"])

# 9 DATOS FALTANTES
#Detectar 
df.isna().sum()

#Eliminar filas vacias
df.dropna()

# Rellenar valores
df.fillna(0)

# 10 ORDENAR DATOS
df.sort_values("Nota", ascending=False) #ordenar el DataFrame por la columna "Nota" de mayor a menor