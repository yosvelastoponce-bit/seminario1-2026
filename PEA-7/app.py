from flask import Flask, jsonify, render_template_string
from flask_cors import CORS
import requests
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Configuración Supabase
SUPABASE_URL = "https://vvsbwpjxwdpzuepwccug.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ2c2J3cGp4d2RwenVlcHdjY3VnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzI3NDQ0MTksImV4cCI6MjA4ODMyMDQxOX0.Jp5Eig_KtEkl5U-pFJMbTp1Eo55d-45OZi6j0Wr_GCI"

HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json"
}

def fetch_data():
    """Obtiene datos de Supabase"""
    try:
        url = f"{SUPABASE_URL}/rest/v1/detecciones_luna?select=*"
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"❌ Error: {e}")
        return []

def calcular_estadisticas_tiempo(data):
    """Calcula estadísticas sobre el campo tiempo_ms"""
    if not data:
        return {}
    
    try:
        df = pd.DataFrame(data)
        if 'tipo_luna' not in df.columns or 'tiempo_ms' not in df.columns:
            return {}
        
        stats = df.groupby('tipo_luna')['tiempo_ms'].agg([
            ('promedio', 'mean'),
            ('mediana', 'median'),
            ('desviacion_std', 'std'),
            ('varianza', 'var'),
            ('total', 'count'),
            ('min', 'min'),
            ('max', 'max')
        ]).round(2)
        
        result = {}
        for phase in stats.index:
            result[phase] = {
                "promedio": float(stats.loc[phase, 'promedio']),
                "mediana": float(stats.loc[phase, 'mediana']),
                "desviacion_std": float(stats.loc[phase, 'desviacion_std']) if not pd.isna(stats.loc[phase, 'desviacion_std']) else 0,
                "varianza": float(stats.loc[phase, 'varianza']) if not pd.isna(stats.loc[phase, 'varianza']) else 0,
                "total": int(stats.loc[phase, 'total']),
                "min": int(stats.loc[phase, 'min']),
                "max": int(stats.loc[phase, 'max'])
            }
        return result
    except Exception as e:
        print(f"❌ Error tiempo: {e}")
        return {}

def calcular_estadisticas_confianza(data):
    """Calcula estadísticas sobre el campo confianza"""
    if not data:
        return {}
    
    try:
        df = pd.DataFrame(data)
        if 'tipo_luna' not in df.columns or 'confianza' not in df.columns:
            return {}
        
        stats = df.groupby('tipo_luna')['confianza'].agg([
            ('promedio', 'mean'),
            ('mediana', 'median'),
            ('desviacion_std', 'std'),
            ('varianza', 'var'),
            ('total', 'count'),
            ('min', 'min'),
            ('max', 'max')
        ]).round(2)
        
        result = {}
        for phase in stats.index:
            result[phase] = {
                "promedio": float(stats.loc[phase, 'promedio']),
                "mediana": float(stats.loc[phase, 'mediana']),
                "desviacion_std": float(stats.loc[phase, 'desviacion_std']) if not pd.isna(stats.loc[phase, 'desviacion_std']) else 0,
                "varianza": float(stats.loc[phase, 'varianza']) if not pd.isna(stats.loc[phase, 'varianza']) else 0,
                "total": int(stats.loc[phase, 'total']),
                "min": float(stats.loc[phase, 'min']),
                "max": float(stats.loc[phase, 'max'])
            }
        return result
    except Exception as e:
        print(f"❌ Error confianza: {e}")
        return {}

@app.route('/')
def index():
    try:
        with open('reportes.html', 'r', encoding='utf-8') as f:
            return render_template_string(f.read())
    except:
        return "Error: No se encontró reportes.html", 404

@app.route('/api/stats')
def get_stats():
    data = fetch_data()
    
    reporte_tiempos = calcular_estadisticas_tiempo(data)
    reporte_confianza = calcular_estadisticas_confianza(data)
    
    return jsonify({
        "timestamp": datetime.now().isoformat(),
        "total_registros": len(data),
        "reporte_tiempos": reporte_tiempos,
        "reporte_confianza": reporte_confianza
    })

if __name__ == '__main__':
    print("🚀 Servidor iniciado en http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)