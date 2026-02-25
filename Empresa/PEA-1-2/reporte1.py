import pandas as pd

ruta_csv='Estructura_organizativa1.csv'

df = pd.read_csv(ruta_csv)

# Total de datos
total_datos= len(df)
print(f"Total datos: {total_datos}")
# pd.DataFrame(df, columns=12, index=True)

# Filtrar la cantidad de personas activas 
# 1 = activo
df["personas_activas"] = df["es_activo"] == 1
per_activos= df[df["personas_activas"] == True]
cantidad_activos=len(per_activos)
print(f"Personas activas: {cantidad_activos}")

# Filtar la cantidad de personas inactivas 
# cantidad_inactivos= df[df["personas_activas"] == False]
cantidad_inactivos= total_datos - cantidad_activos
# print(f"Personas inactivas: {len(cantidad_inactivos)}")
print(f"Personas inactivas: {cantidad_inactivos}")
#Filtrar cantidad de cargos
cantidad_cargos= df["nombre_cargo"].nunique()
print(f"\nCantidad de cargos: {cantidad_cargos}")

# Cargos mas frecuentes
print(f"\nCargos mas frecuentes:\n{df["nombre_cargo"].value_counts()}")

#Filtar la cantidad de areas
cantidad_areas= df["nombre_area"].nunique()
print(f"\nCantidad de areas: {cantidad_areas}")
# Arreas con mas personal
print(f"\nArreas con mas personal:\n{df["nombre_area"].value_counts()}")



# Convertir series a HTML para las tablas
top_cargos_html = df["nombre_cargo"].value_counts().head(10).to_frame().to_html(classes='table table-striped')
top_areas_html = df["nombre_area"].value_counts().head(10).to_frame().to_html(classes='table table-striped')

#  Generación del Reporte HTML 
html_content = f"""
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>Reporte de Estructura Organizativa</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {{ background-color: #f8f9fa; padding: 20px; }}
        .card {{ border: none; box-shadow: 0 4px 8px rgba(0,0,0,0.1); margin-bottom: 20px; }}
        .header-report {{ background: #2c3e50; color: white; padding: 20px; border-radius: 10px; margin-bottom: 30px; }}
        .stat-number {{ font-size: 2rem; font-weight: bold; color: #3498db; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header-report text-center">
            <h1>Reporte Organizativo</h1>
            <p>Resumen general de personal y áreas</p>
        </div>

        <div class="row text-center">
            <div class="col-md-3">
                <div class="card p-3">
                    <h6>Total Personal</h6>
                    <div class="stat-number">{total_datos}</div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card p-3">
                    <h6 class="text-success">Activos</h6>
                    <div class="stat-number text-success">{cantidad_activos}</div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card p-3">
                    <h6 class="text-danger">Inactivos</h6>
                    <div class="stat-number text-danger">{cantidad_inactivos}</div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card p-3">
                    <h6>Áreas Totales</h6>
                    <div class="stat-number text-info">{cantidad_areas}</div>
                </div>
            </div>
        </div>

        <div class="row mt-4">
            <div class="col-md-6">
                <div class="card p-4">
                    <h3>Top 10 Cargos</h3>
                    {top_cargos_html}
                </div>
            </div>
            <div class="col-md-6">
                <div class="card p-4">
                    <h3>Personal por Área</h3>
                    {top_areas_html}
                </div>
            </div>
        </div>
    </div>
</body>
</html>
"""

# Guardar el archivo
with open("reporte_organizativo.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("¡Reporte generado con éxito: reporte_organizativo.html!")