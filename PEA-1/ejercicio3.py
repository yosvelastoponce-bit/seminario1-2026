import pandas as pd
import csv

# nombre_archivo=input("Nombre del archivo: ")
nombre= input("Ingrese nombre completo: ")
curso=input("Ingrese curso: ")
nota=float(input("Ingrese nota: "))
edad=int(input("Ingrese edad: "))
estatura=float(input("Ingrese estatura: "))
peso=float(input("Ingrese peso: "))

datos=[['Nombre', 'Curso', 'Nota', 'Edad', 'Estatura', 'Peso'], [nombre, curso, nota, edad, estatura, peso]]
with open("archivo_Prac.csv", mode='w', newline='', encoding='utf-8') as archivo_csv: 
    escritor = csv.writer(archivo_csv)
    escritor.writerows(datos)
print("Exito")

ruta_csv='2.csv'

df= pd.read_csv(ruta_csv)

print(df.describe())

promedio=df['Nota'].mean()

print("\nPromedio Nota: ", round(promedio, 2))