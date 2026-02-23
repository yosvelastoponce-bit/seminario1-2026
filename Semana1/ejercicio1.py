import pandas as pd

#ejercicio de separar por rangos estadisticos segun el peso
# 1. Cargar datos
df = pd.read_csv('DATOS.csv')
print(df.describe())

#Crear rango por percentil
df["rango_peso"]= pd.qcut(
    df["Peso_kg"],
    5, 
    labels=["Min", "25%", "50%", "75%", "Max"]
)
print(df)

#Reporte estadistico
for rango, datos in df.groupby("rango_peso"):
    print(f"\n== Rango {rango} ==")
    print(datos[["Nombre", "Peso_kg"]].values.tolist())
    

# # 2. Renombrar columna 'Peso' a 'Peso_kg'
# df.rename(columns={'Peso': 'Peso_kg'}, inplace=True)

# # 3. Mostrar estadísticas descriptivas
# stats = df['Peso_kg'].describe()

# # 4. Asignar rangos estadísticos
# def asignar_rango(valor):
#     if valor <= stats['25%']: 
#         return 'Min - 25%'
#     elif valor <= stats['50%']: 
#         return '25% - 50%'
#     elif valor <= stats['75%']: 
#         return '50% - 75%'
#     else: 
#         return '75% - Max'

# # Mostrar resultados
# print(df.describe())

# # Asignar rangos estadísticos a cada registro
# df['Rango_Estadistico'] = df['Peso_kg'].apply(asignar_rango)

# # Mostrar reporte de pesos por rangos estadísticos
# print("\n=== REPORTE DE PESOS (KG) POR RANGOS ESTATÍSTICOS ===")

# print(df[['Nombre', 'Peso_kg', 'Rango_Estadistico']].sort_values(by='Peso_kg').to_string(index=False))

# print(f"\nNota: Se han procesado {len(df)} registros.")