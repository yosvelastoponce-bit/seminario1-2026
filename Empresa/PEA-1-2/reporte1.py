import pandas as pd

ruta_csv='Estructura_organizativa1.csv'

df = pd.read_csv(ruta_csv)

# pd.DataFrame(df, columns=12, index=True)

dataFrame= pd.DataFrame(df)
print(df.head())