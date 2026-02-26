import pandas as pd

ruta_csv='seguridad_acceso3.csv'

df= pd.read_csv(ruta_csv)

#Imprimir cantidad de datos registrados
total_datos = len(df)
print(f"Tota de datos:{total_datos}")

#Imprimir cantidad de usuarios activos
# 1 = activo
df["usuarios_activos"]= df["es_activo"] == 1
cantidad_usuarios_activos=len(df[df["usuarios_activos"] == True])
print(f"Usuarios activos:{cantidad_usuarios_activos}")

#Imprimir usuarios no activos
cantidad_usuarios_inactivos=df[df["usuarios_activos"] == False]
cantidad_inactivos = total_datos - cantidad_usuarios_activos
print(f"Usuarios inactivos:{len(cantidad_usuarios_inactivos)}\n")

#Imprimir los roles mas comunes 
roles_comunes=df["nombre_rol"].value_counts().reset_index(name="Cantidad")
print(f"Roles mas comunes:\n{roles_comunes}")
# Tablas para el HTML
roles_html = df["nombre_rol"].value_counts().reset_index(name='Cantidad').to_html(classes='table table-hover', index=False)

#Imprimir los tipos de permisos
permisos=df["nombre_permiso"].value_counts()
print(f"\nPermisos mas comunes:\n{permisos}")
permisos_html = df["nombre_permiso"].value_counts().head(10).reset_index(name='Frecuencia').to_html(classes='table table-sm table-striped', index=False)

#Imprimir cantidad de permisos por usuario
cantidad_permiso_persona= df.groupby("nombre_usuario").size().sort_values(ascending=False)
print(f"\nCantidad de permisos por persona:\n{cantidad_permiso_persona}")

# Mostar los 5 usuarios con mas permisos
print(f"\nLos 5 usuarios con mas permisos:\n{cantidad_permiso_persona.head(5).reset_index(name="Permisos")}")
# Ranking de permisos por usuario
ranking_permisos = df.groupby("nombre_usuario").size().sort_values(ascending=False).head(5).reset_index(name='Total Permisos')
ranking_permisos_html = ranking_permisos.to_html(classes='table table-borderless align-middle', index=False)


html_seguridad = f"""
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>Reporte de Seguridad</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {{ background-color: #f4f4f4; padding: 30px; font-family: sans-serif; }}
        .header-box {{ background: #721c24; color: white; padding: 20px; border-radius: 8px; margin-bottom: 25px; }}
        .kpi-card {{ background: white; padding: 20px; border-radius: 8px; text-align: center; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
        .kpi-value {{ font-size: 2rem; font-weight: bold; color: #721c24; }}
        .section {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); margin-top: 20px; }}
        h4 {{ border-bottom: 2px solid #f8d7da; padding-bottom: 10px; margin-bottom: 15px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header-box text-center">
            <h1>Reporte de Seguridad y Accesos</h1>
            <p>Control de usuarios y niveles de permiso</p>
        </div>

        <div class="row g-3">
            <div class="col-md-4">
                <div class="kpi-card">
                    <div>Total Registros</div>
                    <div class="kpi-value">{total_datos}</div>
                </div>
            </div>
            <div class="col-md-4">
                <div class="kpi-card">
                    <div class="text-success">Usuarios Activos</div>
                    <div class="kpi-value text-success">{cantidad_usuarios_activos}</div>
                </div>
            </div>
            <div class="col-md-4">
                <div class="kpi-card">
                    <div class="text-danger">Usuarios Inactivos</div>
                    <div class="kpi-value text-danger">{cantidad_inactivos}</div>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-md-6">
                <div class="section">
                    <h4>Roles Comunes</h4>
                    {roles_html}
                </div>
            </div>
            <div class="col-md-6">
                <div class="section">
                    <h4>Top 5 Usuarios con más Permisos</h4>
                    {ranking_permisos_html}
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-12">
                <div class="section">
                    <h4>Tipos de Permisos (Frecuencia)</h4>
                    {permisos_html}
                </div>
            </div>
        </div>
    </div>
</body>
</html>
"""

# 3. Guardar el archivo
with open("reporte_seguridad.html", "w", encoding="utf-8") as f:
    f.write(html_seguridad)

print("¡Hecho! Reporte de seguridad generado: reporte_seguridad.html")