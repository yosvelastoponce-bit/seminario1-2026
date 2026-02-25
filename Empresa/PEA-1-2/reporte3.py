import pandas as pd

ruta_csv='seguridad_acceso3.csv'

df= pd.read_csv(ruta_csv)

#Imprimir cantidad de datos registrados
print(f"Tota de datos:{len(df)}")

#Imprimir cantidad de usuarios activos
# 1 = activo
df["usuarios_activos"]= df["es_activo"] == 1
cantidad_usuarios_activos=df[df["usuarios_activos"] == True]
print(f"Usuarios activos:{len(cantidad_usuarios_activos)}")

#Imprimir usuarios no activos
cantidad_usuarios_inactivos=df[df["usuarios_activos"] == False]
print(f"Usuarios inactivos:{len(cantidad_usuarios_inactivos)}\n")

#Imprimir los roles mas comunes 
roles_comunes=df["nombre_rol"].value_counts().reset_index(name="Cantidad")
print(f"Roles mas comunes:\n{roles_comunes}")

#Imprimir los tipos de permisos
permisos=df["nombre_permiso"].value_counts()
print(f"\nPermisos mas comunes:\n{permisos}")

#Imprimir cantidad de permisos por usuario
cantidad_permiso_persona= df.groupby("nombre_usuario").size().sort_values(ascending=False)
print(f"\nCantidad de permisos por persona:\n{cantidad_permiso_persona}")

# Mostar los 5 usuarios con mas permisos
print(f"\nLos 5 usuarios con mas permisos:\n{cantidad_permiso_persona.head(5).reset_index(name="Permisos")}")