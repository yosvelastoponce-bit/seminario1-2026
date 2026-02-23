from numpy import random

lista_nombre=["Alberto","Maria","Juan","Sofia","Carlos"]

ganador = random.choice(lista_nombre, size=3)

print("El ganador es: ", ganador)
