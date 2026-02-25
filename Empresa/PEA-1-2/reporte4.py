import pandas as pd

ruta_csv='registro_salida4.csv'

df=pd.read_csv(ruta_csv)

#Imprimir el total de registros
print(f"Total de registros de salida: {len(df)}")

#Imprimir la cantidad de motivos registrados
print(f"N° de motivos registrados: {df["motivo"].nunique()}")

#Imprimir numero de salidas por cada motivo
motivo_frecuente=df["motivo"].value_counts()
print(f"\nNumero de salidas registradas: {len(df)}\n{motivo_frecuente}")

#Imprimir los 10 motivos mas frecuentes
print(f"\n10 Motivos mas frecuentes de salida:\n{motivo_frecuente.head(10)}")

#Imprimir las 10 personas con mas salidas registradas
personasTop_salidas=df["nombre"].value_counts()
print(f"\nLas 10 personas con mas salidas:\n{personasTop_salidas.head(10)}")