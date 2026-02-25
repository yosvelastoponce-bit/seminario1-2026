import pandas as pd

ruta_csv='documentos_persona2.csv'

df = pd.read_csv(ruta_csv)

# print(pd.DataFrame(df))
# Imprimir el total de datos
print(f"Total de documentos: {len(df)}")

#Imprimir asuntos de documentos
asunto_frecuentes=df["asunto"].value_counts()
print(f"\nAsuntos mas frecuentes de documentos:\n{asunto_frecuentes}")

# Imprimir la cantidad de personas registradas
cantidad_personas= df["nombre"].nunique()

print(f"\nCantidad de personas: {cantidad_personas}")

# Iprimir la cantidad registros por persona
cantidad_registro_persona= df.groupby("nombre").size().sort_values(ascending=False).reset_index(name="TotalDocumentos")
print(f"\nCantidad de registro por persona:\n{cantidad_registro_persona}")

#Imprimir la persona con mas registros
ranking_registro= df.groupby("nombre").size()
nombre= ranking_registro.idxmax()
cantidad = ranking_registro.max()
print(f"\nPersona con mas registros: {nombre} con {cantidad} registros")

#Imprimir los tipos de registros de la persona con mas registros
persona_top= df.groupby("nombre").size().idxmax()
tipos_registro_ranking= df[df["nombre"] == persona_top][
    ["nombre", "asunto"]
    ]
print(tipos_registro_ranking.to_string(index=False))
