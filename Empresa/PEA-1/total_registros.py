import pandas as pd

ruta_csv='datos_empresas_multisector.csv'

df = pd.read_csv(ruta_csv)

# 1. Panorama general de la empresa ---------------------------
# total de registros
print(f"Total de registros: {len(df)}")

#cuántas empresas únicas hay
print(f"Numero de empresas únicas: {df["Empresa"].nunique()}")

#cuántos sectores distintos
sectores_unicos=df["Sector Empresa"].nunique()
print(f"Sectores distintas: {sectores_unicos}")

#Cargos mas comunes
cargos_comunes=df["Cargo"].value_counts()
print(f"\nCargos mas comunes \n{cargos_comunes}")

#Areas de trabajo mas frecuentes
areas_frecuentes= df["Area de Trabajo"].value_counts()
print(f"\nAreas de trabajo mas frecuentes\n{areas_frecuentes}")

# 2. Análisis por sector económico ---------------------------------
# número de registros por sector
sector= df["Sector Empresa"].value_counts()
print(f"\nNumero de registros por sector: \n{sector}")

# top 5 sectores con más empresas
# df.groupby("Sector Empresa")["Empresa"].nunique().sort_values(ascending=False)
top5 = df["Sector Empresa"].value_counts().head(5)
print(f"\nTop 5 sectores con mas empresas\n{top5}")

# distribución porcentual por sector
distribucion_sector= df.groupby("Sector Empresa")["Empresa"].nunique()
print(distribucion_sector)