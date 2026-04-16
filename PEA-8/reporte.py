"""
Dashboard Supabase - Detector de Conductas de Riesgo v6.1
API REST + Cálculos de Regresión Lineal + Soporte UTC-5 (Perú)
"""

import os
import json
from datetime import datetime, timedelta, timezone
from typing import Dict, List
import logging

from flask import Flask, jsonify, render_template_string, request
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from supabase import create_client, Client

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURACIÓN
# ============================================================

SUPABASE_URL = os.getenv("SUPABASE_URL", "https://vvsbwpjxwdpzuepwccug.supabase.co")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ2c2J3cGp4d2RwenVlcHdjY3VnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzI3NDQ0MTksImV4cCI6MjA4ODMyMDQxOX0.Jp5Eig_KtEkl5U-pFJMbTp1Eo55d-45OZi6j0Wr_GCI")

# 🇵🇪 Zona horaria de Perú: UTC-5
PERU_OFFSET = -5

app = Flask(__name__)
CORS(app)

# ============================================================
# BASE DE DATOS
# ============================================================

class SupabaseRiskDB:
    def __init__(self):
        logger.info("🔗 Conectando a Supabase...")
        self.supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    
    def get_risk_detections(self, minutes: int = 1440) -> pd.DataFrame:
        """
        Obtiene detecciones de Supabase.
        minutes: ventana de tiempo en minutos (default: 1440 = 24 horas)
        """
        try:
            now_utc = datetime.now(timezone.utc)
            since_utc = now_utc - timedelta(minutes=minutes)
            
            logger.info(f"🔍 Query: detected_at >= {since_utc.isoformat()}")
            
            result = self.supabase.table('risk_detections')\
                .select('*')\
                .gte('detected_at', since_utc.isoformat())\
                .order('detected_at', desc=False)\
                .limit(5000)\
                .execute()
            
            if result.data:
                df = pd.DataFrame(result.data)
                df['detected_at'] = pd.to_datetime(df['detected_at'], utc=True)
                logger.info(f"✅ {len(df)} registros obtenidos")
                return df
            
            logger.warning(f"⚠️ Sin datos en los últimos {minutes} minutos UTC")
            return pd.DataFrame()
            
        except Exception as e:
            logger.error(f"❌ Error DB: {e}")
            return pd.DataFrame()

db = SupabaseRiskDB()

# ============================================================
# ANÁLISIS ESTADÍSTICO
# ============================================================

class RiskAnalyzer:
    @staticmethod
    def calcular_dpm(df: pd.DataFrame) -> pd.DataFrame:
        """Calcula detecciones por minuto agrupando por bucket de minuto"""
        if df.empty:
            return pd.DataFrame()
        
        df = df.copy()
        df['minute_bucket'] = df['detected_at'].dt.floor('min')
        dpm = df.groupby('minute_bucket').size().reset_index(name='count')
        return dpm.sort_values('minute_bucket').reset_index(drop=True)
    
    @staticmethod
    def regresion_lineal(dpm_df: pd.DataFrame) -> Dict:
        """Calcula regresión lineal sobre DPM con valores por defecto seguros"""
        # Valores por defecto si no hay datos suficientes
        default_result = {
            'pendiente': 0,
            'intercepto': 0,
            'r2_score': 0,
            'tendencia': 'insuficiente',
            'ecuacion': 'y = 0x + 0',
            'prediccion_siguiente': 0,
            'total_detecciones': 0,
            'promedio_dpm': 0,
            'minutos_analizados': 0
        }
        
        if dpm_df.empty or len(dpm_df) < 2:
            return default_result
        
        dpm_df = dpm_df.copy()
        dpm_df['x'] = range(len(dpm_df))
        
        X = dpm_df['x'].values.reshape(-1, 1)
        y = dpm_df['count'].values.astype(float)
        
        try:
            model = LinearRegression()
            model.fit(X, y)
            
            pendiente = float(model.coef_[0])
            intercepto = float(model.intercept_)
            
            # Determinar tendencia
            if pendiente > 0.3:
                tendencia = 'creciente'
            elif pendiente < -0.3:
                tendencia = 'decreciente'
            else:
                tendencia = 'estable'
            
            # Calcular R² (con protección)
            r2 = float(r2_score(y, model.predict(X))) if len(y) > 2 else 0
            r2 = max(0, min(1, r2))  # Clamp entre 0 y 1
            
            # Predicción para siguiente minuto
            prediccion = max(0, float(model.predict([[len(dpm_df)]])[0]))
            
            return {
                'pendiente': round(pendiente, 4),
                'intercepto': round(intercepto, 4),
                'r2_score': round(r2, 4),
                'tendencia': tendencia,
                'ecuacion': f"y = {pendiente:.3f}x + {intercepto:.2f}",
                'prediccion_siguiente': round(prediccion, 2),
                'total_detecciones': int(y.sum()),
                'promedio_dpm': round(float(y.mean()), 2),
                'minutos_analizados': len(dpm_df)
            }
        except Exception as e:
            logger.error(f"❌ Error en regresión: {e}")
            return default_result
    
    @staticmethod
    def predecir_futuro(dpm_df: pd.DataFrame, minutos: int = 10) -> List[Dict]:
        """Predice próximos minutos usando el modelo de regresión"""
        if dpm_df.empty or len(dpm_df) < 2:
            return []
        
        dpm_df = dpm_df.copy()
        dpm_df['x'] = range(len(dpm_df))
        
        X = dpm_df['x'].values.reshape(-1, 1)
        y = dpm_df['count'].values.astype(float)
        
        try:
            model = LinearRegression()
            model.fit(X, y)
            
            last_time = dpm_df['minute_bucket'].iloc[-1]
            predicciones = []
            
            for i in range(1, minutos + 1):
                futuro = last_time + timedelta(minutes=i)
                valor = max(0, float(model.predict([[len(dpm_df) + i - 1]])[0]))
                predicciones.append({
                    'minuto': i,
                    'timestamp': futuro.isoformat(),
                    'valor': round(valor, 2)
                })
            
            return predicciones
        except:
            return []
    
    @staticmethod
    def estadisticas_por_tipo(df: pd.DataFrame) -> Dict:
        """Estadísticas por tipo de conducta"""
        if df.empty or 'behavior_type' not in df.columns:
            return {}
        
        stats = df.groupby('behavior_type').agg({
            'id': 'count',
            'confidence': ['mean', 'std', 'min', 'max']
        }).round(4)
        
        resultado = {}
        for tipo in stats.index:
            std_val = stats.loc[tipo, ('confidence', 'std')]
            resultado[tipo] = {
                'total': int(stats.loc[tipo, ('id', 'count')]),
                'confianza_promedio': float(stats.loc[tipo, ('confidence', 'mean')]),
                'confianza_std': float(std_val) if pd.notna(std_val) else 0,
                'confianza_min': float(stats.loc[tipo, ('confidence', 'min')]),
                'confianza_max': float(stats.loc[tipo, ('confidence', 'max')])
            }
        
        return resultado

analyzer = RiskAnalyzer()

# ============================================================
# API ENDPOINTS
# ============================================================

@app.route('/')
def index():
    """Sirve el dashboard HTML"""
    try:
        with open('dashboard.html', 'r', encoding='utf-8') as f:
            return render_template_string(f.read())
    except FileNotFoundError:
        return "❌ Error: No se encontró dashboard.html", 404

@app.route('/api/stats')
def get_stats():
    """
    API principal con todos los cálculos.
    Parámetros:
      - minutes: ventana de tiempo en minutos (default: 1440 = 24h)
    """
    try:
        # Obtener parámetro de tiempo (default: 24 horas para mostrar histórico)
        minutes = request.args.get('minutes', 1440, type=int)
        minutes = max(10, min(10080, minutes))  # Limitar entre 10 min y 7 días
        
        logger.info(f"📊 Request: /api/stats?minutes={minutes}")
        
        # 1. Obtener datos de Supabase
        df = db.get_risk_detections(minutes=minutes)
        
        # Respuesta si no hay datos
        if df.empty:
            return jsonify({
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'total_registros': 0,
                'mensaje': f'No hay datos en los últimos {minutes} minutos',
                'rango_utc': {
                    'desde': (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(),
                    'hasta': datetime.now(timezone.utc).isoformat()
                },
                'dpm': [],
                'regresion': analyzer.regresion_lineal(pd.DataFrame()),
                'predicciones': [],
                'por_tipo': {}
            })
        
        # 2. Calcular DPM (detections per minute)
        dpm_df = analyzer.calcular_dpm(df)
        
        # 3. Regresión lineal
        regresion = analyzer.regresion_lineal(dpm_df)
        
        # 4. Predicciones futuras
        predicciones = analyzer.predecir_futuro(dpm_df, minutos=10)
        
        # 5. Estadísticas por tipo de conducta
        por_tipo = analyzer.estadisticas_por_tipo(df)
        
        # 6. Preparar DPM para JSON (convertir timestamps a strings ISO)
        dpm_list = []
        for _, row in dpm_df.iterrows():
            dpm_list.append({
                'minuto': row['minute_bucket'].isoformat(),
                'cantidad': int(row['count'])
            })
        
        # 7. Respuesta completa
        return jsonify({
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'total_registros': len(df),
            'minutos_consultados': minutes,
            'rango_utc': {
                'inicio': df['detected_at'].min().isoformat(),
                'fin': df['detected_at'].max().isoformat()
            },
            'dpm': dpm_list,
            'regresion': regresion,
            'predicciones': predicciones,
            'por_tipo': por_tipo
        })
        
    except Exception as e:
        logger.error(f"❌ Error en API: {e}", exc_info=True)
        return jsonify({'error': str(e), 'type': type(e).__name__}), 500

@app.route('/api/raw')
def get_raw():
    """Endpoint de debug: datos crudos"""
    minutes = request.args.get('minutes', 1440, type=int)
    df = db.get_risk_detections(minutes=minutes)
    
    return jsonify({
        'count': len(df),
        'minutes_requested': minutes,
        'columns': list(df.columns) if not df.empty else [],
        'muestra': df.head(10).to_dict('records') if not df.empty else []
    })

@app.route('/api/debug/timezone')
def debug_timezone():
    """Endpoint para verificar timezones"""
    now_utc = datetime.now(timezone.utc)
    now_peru = now_utc + timedelta(hours=PERU_OFFSET)
    
    return jsonify({
        'utc_now': now_utc.isoformat(),
        'peru_now': now_peru.isoformat(),
        'peru_offset_hours': PERU_OFFSET,
        'sample_data_check': 'Usa /api/raw?minutes=1440 para ver tus datos'
    })

# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🚦 SUPABASE RISK DASHBOARD v6.1 - Perú (UTC-5)")
    print("=" * 70)
    print("📊 Endpoints:")
    print("   • http://localhost:5001/              → Dashboard")
    print("   • http://localhost:5001/api/stats     → Datos JSON")
    print("   • http://localhost:5001/api/stats?minutes=1440  → Últimas 24h")
    print("   • http://localhost:5001/api/raw       → Debug datos")
    print("   • http://localhost:5001/api/debug/timezone → Verificar hora")
    print("=" * 70)
    print(f"🇵🇪 Zona horaria configurada: UTC{PERU_OFFSET:+d}")
    print("💡 Tip: Usa ?minutes=1440 para ver datos históricos")
    print("=" * 70 + "\n")
    
    # Verificación inicial
    try:
        test_df = db.get_risk_detections(minutes=1440)
        print(f"✅ Prueba DB: {len(test_df)} registros en últimas 24h UTC")
        if not test_df.empty:
            print(f"   📅 Rango: {test_df['detected_at'].min()} → {test_df['detected_at'].max()}")
    except Exception as e:
        print(f"⚠️  Verificación DB: {e}")
    
    # Iniciar servidor
    app.run(debug=False, host='127.0.0.1', port=5001, use_reloader=False)