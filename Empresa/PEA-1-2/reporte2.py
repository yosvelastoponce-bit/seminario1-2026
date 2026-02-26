import pandas as pd

ruta_csv='documentos_persona2.csv'

df = pd.read_csv(ruta_csv)

# print(pd.DataFrame(df))
# Imprimir el total de datos
total_documentos=len(df)
print(f"Total de documentos: {total_documentos}")

#Imprimir asuntos de documentos
asunto_frecuentes=df["asunto"].value_counts()
# Asuntos frecuentes (Top 5 para el reporte)
asunto_frecuentes_html = df["asunto"].value_counts().head(5).to_frame(name='Cantidad').to_html(classes='table table-hover table-striped')

print(f"\nAsuntos mas frecuentes de documentos:\n{asunto_frecuentes}")

# Imprimir la cantidad de personas registradas
cantidad_personas= df["nombre"].nunique()

print(f"\nCantidad de personas: {cantidad_personas}")

# Iprimir la cantidad registros por persona
cantidad_registro_persona= df.groupby("nombre").size().sort_values(ascending=False).reset_index(name="TotalDocumentos")
print(f"\nCantidad de registro por persona:\n{cantidad_registro_persona}")
# Registro por persona
ranking_personas_html = df.groupby("nombre").size().sort_values(ascending=False).head(10).reset_index(name='Total Documentos').to_html(classes='table table-sm', index=False)

#Imprimir la persona con mas registros
ranking_registro= df.groupby("nombre").size()
nombre= ranking_registro.idxmax()
cantidad = ranking_registro.max()
print(f"\nPersona con mas registros: {nombre} con {cantidad} registros")
# Persona con más registros y sus tipos
ranking_registro = df.groupby("nombre").size()
nombre_top = ranking_registro.idxmax()
cantidad_top = ranking_registro.max()
detalles_persona_top = df[df["nombre"] == nombre_top][["asunto"]].to_html(classes='table table-borderless text-muted', index=False)
#Imprimir los tipos de registros de la persona con mas registros
persona_top= df.groupby("nombre").size().idxmax()
tipos_registro_ranking= df[df["nombre"] == persona_top][
    ["nombre", "asunto"]
    ]
print(tipos_registro_ranking.to_string(index=False))

html_reporte = f"""
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>Reporte de Documentos</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {{ background-color: #f8f9fa; color: #212529; padding: 40px; }}
        .header-box {{ background: #2c3e50; color: white; padding: 25px; border-radius: 10px; margin-bottom: 30px; }}
        .card-stat {{ background: white; border: none; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); padding: 20px; height: 100%; }}
        .stat-val {{ font-size: 2rem; font-weight: bold; color: #0d6efd; }}
        .section-title {{ border-left: 5px solid #0d6efd; padding-left: 15px; margin-bottom: 20px; font-weight: bold; }}
        .table-container {{ background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header-box text-center">
            <h1>Reporte de Gestión Documental</h1>
            <p class="mb-0">Resumen de trámites y participación por usuario</p>
        </div>

        <div class="row g-4 mb-5 text-center">
            <div class="col-md-4">
                <div class="card-stat">
                    <h6>Total de Documentos</h6>
                    <div class="stat-val">{total_documentos}</div>
                </div>
            </div>
            <div class="col-md-4">
                <div class="card-stat">
                    <h6>Personas Registradas</h6>
                    <div class="stat-val">{cantidad_personas}</div>
                </div>
            </div>
            <div class="col-md-4">
                <div class="card-stat" style="border-top: 4px solid #198754;">
                    <h6 class="text-success">Persona con más registros</h6>
                    <div class="h4 mt-2">{nombre_top}</div>
                    <span class="badge bg-success">{cantidad_top} registros</span>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-lg-6 mb-4">
                <div class="table-container">
                    <h4 class="section-title">Asuntos más Frecuentes</h4>
                    {asunto_frecuentes_html}
                </div>
            </div>
            <div class="col-lg-6">
                <div class="table-container mb-4">
                    <h4 class="section-title">Ranking: Cantidad por Persona</h4>
                    {ranking_personas_html}
                </div>
                
                <div class="table-container bg-light border">
                    <h5 class="text-muted small">Tipos de registros de: <strong>{nombre_top}</strong></h5>
                    <div style="max-height: 150px; overflow-y: auto;">
                        {detalles_persona_top}
                    </div>
                </div>
            </div>
        </div>

        <footer class="text-center mt-5 text-muted small">
            Generado automáticamente | Reporte de Personas y Documentos
        </footer>
    </div>
</body>
</html>
"""

# 3. Guardar el archivo
with open("reporte_documentos_simple.html", "w", encoding="utf-8") as f:
    f.write(html_reporte)

print("¡Archivo 'reporte_documentos_simple.html' generado exitosamente!")