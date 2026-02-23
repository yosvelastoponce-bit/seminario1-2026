import pandas as pd
import numpy as np

#---------------Formula para calcular la probabilidad, simulacion de montecarlo----------------
# media=14
# desviacion=2

# simulacion=np.random.normal(media,desviacion,10000)

# prob=np.mean(simulacion>11)

# print(prob*100)

ruta_csv='DATOS.csv'

df = pd.read_csv(ruta_csv)

#Calcular la probabilidad de aprobar de cada rango de percentil de edad
#1 agrupar por percentil de edad

df["PercentilEdad"] = pd.qcut(
    df["Edad"],
    5,
    labels=["Min", "25%", "50%", "75%", "Max"]
)
# print(df)

#2 calcular la probabilidad de aprobar por cada rango de percentil de edad
#Rango Min
print("\n=== RANGO MIN ===")
percen_edad_min= df[df["PercentilEdad"] == "Min"]
print(percen_edad_min.describe())
media_min=percen_edad_min["Nota"].mean()
desviacion_min=percen_edad_min["Nota"].std()
simulacion_min=np.random.normal(media_min, desviacion_min, 10000)
prob_min=np.mean(simulacion_min>11)
print(f"Probabilidad de aprobar en el rango Min: {prob_min*100:.2f}%")

#Rango 25%
print("\n=== RANGO 25% ===")
percen_edad_25= df[df["PercentilEdad"] == "25%"]
print(percen_edad_25.describe())
media_25=percen_edad_25["Nota"].mean()
desviacion_25=percen_edad_25["Nota"].std()
simulacion_25=np.random.normal(media_25, desviacion_25, 10000)
prob_25=np.mean(simulacion_25>11)
print(f"Probabilidad de aprobar en el rango 25%: {prob_25*100:.2f}%")

#Rango 50%
print("\n=== RANGO 50% ===")
percen_edad_50= df[df["PercentilEdad"] == "50%"]
print(percen_edad_50.describe())
media_50=percen_edad_50["Nota"].mean()
desviacion_50=percen_edad_50["Nota"].std()
simulacion_50=np.random.normal(media_50, desviacion_50, 10000)
prob_50=np.mean(simulacion_50>11)
print(f"Probabilidad de aprobar en el rango 50%: {prob_50*100:.2f}%")

#Rango 75%
print("\n=== RANGO 75% ===")
percen_edad_75= df[df["PercentilEdad"] == "75%"]
print(percen_edad_75.describe())
media_75=percen_edad_75["Nota"].mean()
desviacion_75=percen_edad_75["Nota"].std()
simulacion_75=np.random.normal(media_75, desviacion_75, 10000)
prob_75=np.mean(simulacion_75>11)
print(f"Probabilidad de aprobar en el rango 75%: {prob_75*100:.2f}%")

#Rango Max
print("\n=== RANGO MAX ===")
percen_edad_max= df[df["PercentilEdad"] == "Max"]
print(percen_edad_max.describe())
media_max=percen_edad_max["Nota"].mean()
desviacion_max=percen_edad_max["Nota"].std()
simulacion_max=np.random.normal(media_max, desviacion_max, 10000)
prob_max=np.mean(simulacion_max>11)
print(f"Probabilidad de aprobar en el rango Max: {prob_max*100:.2f}%")
