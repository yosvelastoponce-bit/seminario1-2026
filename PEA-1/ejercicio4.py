import pandas as pd
import webbrowser
import os

ruta_csv='DATOS.csv'

df= pd.read_csv(ruta_csv)

print(df.head())

aprobados= df[df["Nota"] >=11]
desaprobados= df[df["Nota"] < 11]

print("Aprobados:", len(aprobados))
print("Desaprobados: ", len(desaprobados))

print(aprobados["Nombre"])

contenido_html = f"""
<html>
<head>
    <title>Reporte de Notas</title>
    <style>
        body {{ font-family: Arial; margin: 40px; }}
        h2 {{ color: #2c3e50; }}
        .tablas {{ display: flex; gap: 20px; }}
        table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        .aprobado {{ color: green; font-weight: bold; }}
        .desaprobado {{ color: red; font-weight: bold; }}
    </style>
</head>
<body>
    <h2>Resumen de Resultados</h2>
    <p class="aprobado">Total Aprobados: {len(aprobados)}</p>
    <p class="desaprobado">Total Desaprobados: {len(desaprobados)}</p>
    
    <h3>Lista de Aprobados</h3>
    <td>
       <tr classes='tablas'>
        {aprobados.to_html( index=False)}
       </tr>
    </td>
    <h3>Lista de Desaprobados</h3>
    <td>
        <tr classes='tablas'>
         {desaprobados.to_html( index=False)}
        </tr>
    </td>
    
</body>
</html>
"""

nombre_archivo = "mi_reporte.html"
with open(nombre_archivo, "w", encoding="utf-8") as f:
    f.write(contenido_html)
webbrowser.open('file://' + os.path.abspath(nombre_archivo))