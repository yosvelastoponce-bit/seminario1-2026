import pandas as pd

ruta_csv='registro_salida4.csv'

df=pd.read_csv(ruta_csv)

#Imprimir el total de registros
total_registros = len(df)
print(f"Total de registros de salida: {total_registros}")

#Imprimir la cantidad de motivos registrados
num_motivos = df["motivo"].nunique()
print(f"N° de motivos registrados: {num_motivos}")

#Imprimir numero de salidas por cada motivo
motivo_frecuente=df["motivo"].value_counts()
print(f"\nNumero de salidas registradas: {len(df)}\n{motivo_frecuente}")
# Tablas para el reporte (Top 10)
motivos_frecuentes_html = df["motivo"].value_counts().head(10).to_frame(name='Cantidad').to_html(classes='table table-striped')

#Imprimir los 10 motivos mas frecuentes
print(f"\n10 Motivos mas frecuentes de salida:\n{motivo_frecuente.head(10)}")

#Imprimir las 10 personas con mas salidas registradas
personasTop_salidas=df["nombre"].value_counts()
print(f"\nLas 10 personas con mas salidas:\n{personasTop_salidas.head(10)}")
personas_top_html = df["nombre"].value_counts().head(10).to_frame(name='Salidas').to_html(classes='table table-hover')

html_salidas = f"""
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>Reporte de Salidas</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {{ background-color: #fdfdfd; padding: 30px; font-family: 'Segoe UI', sans-serif; }}
        .header-box {{ background: #2d3436; color: white; padding: 20px; border-radius: 8px; margin-bottom: 30px; }}
        .kpi-card {{ background: white; border: 1px solid #eee; padding: 20px; border-radius: 10px; text-align: center; }}
        .kpi-number {{ font-size: 2.2rem; font-weight: bold; color: #e67e22; }}
        .section-title {{ color: #2d3436; border-bottom: 2px solid #e67e22; padding-bottom: 8px; margin-top: 20px; margin-bottom: 20px; }}
        .container {{ max-width: 900px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header-box text-center">
            <h1>Reporte de Registros de Salida</h1>
            <p class="mb-0 text-white-50">Análisis de frecuencia de motivos y personal</p>
        </div>

        <div class="row g-4 mb-4">
            <div class="col-md-6">
                <div class="kpi-card">
                    <div class="text-muted">Total de Salidas</div>
                    <div class="kpi-number">{total_registros}</div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="kpi-card">
                    <div class="text-muted">Tipos de Motivos Únicos</div>
                    <div class="kpi-number">{num_motivos}</div>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-md-6">
                <h4 class="section-title">Top 10 Motivos</h4>
                {motivos_frecuentes_html}
            </div>
            <div class="col-md-6">
                <h4 class="section-title">Personas con más Salidas</h4>
                {personas_top_html}
            </div>
        </div>

        <footer class="text-center mt-5 text-muted small">
            Generado automáticamente | Sistema de Registro de Salidas
        </footer>
    </div>
</body>
</html>
"""

# 3. Guardar el archivo
with open("reporte_salidas.html", "w", encoding="utf-8") as f:
    f.write(html_salidas)

print("¡Hecho! El archivo 'reporte_salidas.html' ha sido generado.")