"""
DASHBOARD WEB - Detector de Conductas de Riesgo en Tránsito
Visualización en tiempo real, estadísticas y gestión de imágenes
Incluye: Regresión Lineal con scikit-learn para predicción de DPM
"""

import os
import json
import base64
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List
import threading
import time

from flask import Flask, render_template, request, jsonify, send_file
from flask_socketio import SocketIO, emit
from flask_cors import CORS
from supabase import create_client, Client
from dotenv import load_dotenv
import numpy as np
from sklearn.linear_model import LinearRegression

# Cargar variables de entorno
load_dotenv()

# Configuración
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
PORT = int(os.getenv("DASHBOARD_PORT", 5000))
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

# Intervalo de actualización del modelo de regresión (segundos)
REGRESSION_UPDATE_INTERVAL = int(os.getenv("REGRESSION_UPDATE_INTERVAL", 60))

# Cuántos minutos hacia adelante predecir
REGRESSION_FORECAST_MINUTES = int(os.getenv("REGRESSION_FORECAST_MINUTES", 10))

# Mínimo de puntos para calcular regresión
REGRESSION_MIN_POINTS = 5

# Inicializar Flask
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv("FLASK_SECRET_KEY", "traffic-risk-secret-2024")
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Conectar a Supabase
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Directorio para guardar imágenes temporalmente
IMAGES_DIR = Path("dashboard_images")
IMAGES_DIR.mkdir(exist_ok=True)

# Cache para estadísticas
stats_cache = {}
last_update = 0

# ============================================================
# REGRESIÓN LINEAL - Estado global del modelo
# ============================================================

# Almacena el último resultado del modelo de regresión
regression_cache: Dict = {
    "model_trained": False,
    "last_trained_at": None,
    "slope": None,           # pendiente de la recta
    "intercept": None,       # intercepto
    "r_squared": None,       # coeficiente de determinación R²
    "historical_points": [], # puntos usados para entrenar [(x, y), ...]
    "forecast_points": [],   # puntos predichos [(x_future, y_pred), ...]
    "x_labels_hist": [],     # etiquetas de tiempo históricas
    "x_labels_fore": [],     # etiquetas de tiempo futuras
    "behavior_type": "all",  # conducta filtrada (all = todas)
    "training_error": None,
}

regression_lock = threading.Lock()


def compute_linear_regression(behavior_type: str = "all") -> Dict:
    """
    Calcula la regresión lineal sobre las detecciones por minuto
    usando scikit-learn.

    Parámetros:
        behavior_type: filtrar por tipo de conducta, "all" = todas.

    Retorna dict con pendiente, intercepto, R², puntos históricos
    y puntos de predicción futura.
    """
    try:
        # ── 1. Obtener datos de detections_per_minute ──────────────
        query = supabase.table("detections_per_minute") \
            .select("window_start, count, behavior_type") \
            .order("window_start", desc=False) \
            .limit(120)  # últimas 2 horas de ventanas de 1 min

        if behavior_type != "all":
            query = query.eq("behavior_type", behavior_type)

        result = query.execute()
        rows = result.data

        if not rows:
            # Si la tabla DPM está vacía, intentar agregar desde risk_detections
            rows = _aggregate_dpm_from_detections(behavior_type)

        if len(rows) < REGRESSION_MIN_POINTS:
            return {
                "model_trained": False,
                "training_error": f"Datos insuficientes: {len(rows)} puntos (mínimo {REGRESSION_MIN_POINTS})",
            }

        # ── 2. Agrupar por ventana de tiempo (sumar counts) ───────
        time_buckets: Dict[str, float] = {}
        for row in rows:
            ts = row["window_start"][:16]  # "YYYY-MM-DDTHH:MM"
            time_buckets[ts] = time_buckets.get(ts, 0) + row["count"]

        sorted_times = sorted(time_buckets.keys())
        counts = [time_buckets[t] for t in sorted_times]

        # ── 3. Convertir timestamps a valores numéricos (minutos desde inicio) ──
        t0_str = sorted_times[0]
        t0 = datetime.fromisoformat(t0_str)

        X = np.array([
            (datetime.fromisoformat(t) - t0).total_seconds() / 60.0
            for t in sorted_times
        ]).reshape(-1, 1)

        y = np.array(counts, dtype=float)

        # ── 4. Entrenar modelo de regresión lineal ─────────────────
        model = LinearRegression()
        model.fit(X, y)

        slope = float(model.coef_[0])
        intercept = float(model.intercept_)
        r_squared = float(model.score(X, y))

        # ── 5. Predicción futura ───────────────────────────────────
        last_x = float(X[-1][0])
        last_time = datetime.fromisoformat(sorted_times[-1])

        forecast_x = np.array([
            last_x + i
            for i in range(1, REGRESSION_FORECAST_MINUTES + 1)
        ]).reshape(-1, 1)

        forecast_y = model.predict(forecast_x)
        # No permitir valores negativos de DPM
        forecast_y = np.maximum(forecast_y, 0)

        forecast_times = [
            (last_time + timedelta(minutes=i)).strftime("%H:%M")
            for i in range(1, REGRESSION_FORECAST_MINUTES + 1)
        ]

        # ── 6. Línea de regresión sobre datos históricos ──────────
        y_line = model.predict(X).tolist()
        y_line = [max(0, v) for v in y_line]

        # ── 7. Preparar puntos para el gráfico ────────────────────
        hist_labels = [t[11:16] for t in sorted_times]  # "HH:MM"
        hist_actual = [float(v) for v in y]

        return {
            "model_trained": True,
            "last_trained_at": datetime.now().isoformat(),
            "slope": round(slope, 6),
            "intercept": round(intercept, 4),
            "r_squared": round(r_squared, 4),
            "behavior_type": behavior_type,
            "training_error": None,
            # Datos históricos
            "historical_points": [
                {"x": hist_labels[i], "y": hist_actual[i]}
                for i in range(len(hist_labels))
            ],
            # Recta de regresión sobre datos históricos
            "regression_line": [
                {"x": hist_labels[i], "y": round(y_line[i], 4)}
                for i in range(len(hist_labels))
            ],
            # Predicción futura
            "forecast_points": [
                {"x": forecast_times[i], "y": round(float(forecast_y[i]), 4)}
                for i in range(len(forecast_times))
            ],
            # Etiquetas unificadas (hist + futuro) para el eje X
            "all_labels": hist_labels + forecast_times,
            # Resumen interpretable
            "interpretation": _interpret_regression(slope, r_squared),
        }

    except Exception as e:
        return {
            "model_trained": False,
            "training_error": str(e),
        }


def _aggregate_dpm_from_detections(behavior_type: str) -> List[Dict]:
    """
    Fallback: agrega DPM directamente desde risk_detections
    si detections_per_minute está vacía.
    """
    try:
        query = supabase.table("risk_detections") \
            .select("detected_at, behavior_type") \
            .gte("detected_at", (datetime.now() - timedelta(hours=2)).isoformat()) \
            .order("detected_at", desc=False) \
            .limit(5000)

        if behavior_type != "all":
            query = query.eq("behavior_type", behavior_type)

        result = query.execute()
        rows = result.data

        # Agrupar por minuto
        buckets: Dict[str, int] = {}
        for row in rows:
            minute_key = row["detected_at"][:16]
            buckets[minute_key] = buckets.get(minute_key, 0) + 1

        return [
            {"window_start": k, "count": v, "behavior_type": behavior_type}
            for k, v in buckets.items()
        ]
    except Exception:
        return []


def _interpret_regression(slope: float, r_squared: float) -> str:
    """
    Genera una interpretación legible de la regresión.
    """
    trend = ""
    if abs(slope) < 0.01:
        trend = "estable (sin tendencia clara)"
    elif slope > 0:
        trend = f"en aumento (+{slope:.3f} detecciones/minuto)"
    else:
        trend = f"en descenso ({slope:.3f} detecciones/minuto)"

    quality = ""
    if r_squared >= 0.85:
        quality = "alta precisión"
    elif r_squared >= 0.60:
        quality = "precisión moderada"
    else:
        quality = "baja precisión (datos dispersos)"

    return f"Tendencia {trend} | Ajuste del modelo: R²={r_squared:.2f} ({quality})"


def _regression_update_loop():
    """
    Hilo daemon que recalcula la regresión lineal cada
    REGRESSION_UPDATE_INTERVAL segundos y emite el resultado
    por WebSocket a todos los clientes conectados.
    """
    while True:
        try:
            result = compute_linear_regression("all")
            with regression_lock:
                regression_cache.update(result)

            socketio.emit("regression_update", regression_cache.copy())

            if result.get("model_trained"):
                print(
                    f"[Regresión] R²={result['r_squared']} | "
                    f"slope={result['slope']} | "
                    f"{result.get('interpretation', '')}"
                )
            else:
                print(f"[Regresión] No entrenado: {result.get('training_error')}")

        except Exception as e:
            print(f"[Regresión] Error en loop: {e}")

        time.sleep(REGRESSION_UPDATE_INTERVAL)


# ============================================================
# FUNCIONES DE BASE DE DATOS
# ============================================================

def get_sessions(limit: int = 10) -> List[Dict]:
    """Obtener sesiones recientes"""
    try:
        result = supabase.table('monitoring_sessions')\
            .select('*')\
            .order('started_at', desc=True)\
            .limit(limit)\
            .execute()
        return result.data
    except Exception as e:
        print(f"Error obteniendo sesiones: {e}")
        return []


def get_recent_detections(limit: int = 50) -> List[Dict]:
    """Obtener detecciones recientes"""
    try:
        result = supabase.table('risk_detections')\
            .select('*, monitoring_sessions(camera_id, location)')\
            .order('detected_at', desc=True)\
            .limit(limit)\
            .execute()
        return result.data
    except Exception as e:
        print(f"Error obteniendo detecciones: {e}")
        return []


def get_dpm_stats(hours: int = 24) -> Dict:
    """Obtener estadísticas de detecciones por minuto"""
    try:
        result = supabase.table('v_dpm_realtime')\
            .select('*')\
            .execute()

        hourly = supabase.table('v_hourly_summary')\
            .select('*')\
            .limit(24)\
            .execute()

        return {
            'realtime_dpm': result.data,
            'hourly_summary': hourly.data,
            'total_detections': len(result.data)
        }
    except Exception as e:
        print(f"Error obteniendo DPM stats: {e}")
        return {'realtime_dpm': [], 'hourly_summary': [], 'total_detections': 0}


def get_risk_summary() -> Dict:
    """Resumen de riesgos por tipo"""
    try:
        result = supabase.table('v_session_behavior_summary')\
            .select('*')\
            .limit(20)\
            .execute()

        summary = {}
        for item in result.data:
            btype = item['behavior_type']
            if btype not in summary:
                summary[btype] = {
                    'total': 0,
                    'avg_confidence': 0,
                    'risk_level': item['risk_level'],
                    'label': item['behavior_label']
                }
            summary[btype]['total'] += item['total']

        return summary
    except Exception as e:
        print(f"Error obteniendo resumen de riesgos: {e}")
        return {}


def save_detection_image(image_b64: str, detection_id: str) -> str:
    """Guardar imagen en el servidor y retornar URL"""
    try:
        if ',' in image_b64:
            image_b64 = image_b64.split(',')[1]

        image_data = base64.b64decode(image_b64)

        filename = f"{detection_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        filepath = IMAGES_DIR / filename

        with open(filepath, 'wb') as f:
            f.write(image_data)

        image_url = f"/api/images/{filename}"
        supabase.table('risk_detections')\
            .update({'extra_data': {'image_url': image_url}})\
            .eq('id', detection_id)\
            .execute()

        return image_url
    except Exception as e:
        print(f"Error guardando imagen: {e}")
        return ""


# ============================================================
# RUTAS DEL DASHBOARD
# ============================================================

@app.route('/')
def dashboard():
    return render_template('dashboard.html')


@app.route('/api/stats')
def api_stats():
    global stats_cache, last_update

    if time.time() - last_update < 5:
        return jsonify(stats_cache)

    sessions = get_sessions(5)
    detections = get_recent_detections(50)
    dpm_stats = get_dpm_stats()
    risk_summary = get_risk_summary()

    stats_cache = {
        'sessions': sessions,
        'recent_detections': detections,
        'dpm_stats': dpm_stats,
        'risk_summary': risk_summary,
        'timestamp': datetime.now().isoformat()
    }
    last_update = time.time()

    return jsonify(stats_cache)


@app.route('/api/detections/hourly')
def api_hourly_detections():
    try:
        result = supabase.table('v_hourly_summary')\
            .select('*')\
            .order('detected_date', desc=True)\
            .limit(48)\
            .execute()
        return jsonify(result.data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/dpm/<session_id>')
def api_session_dpm(session_id):
    try:
        result = supabase.rpc('get_dpm', {
            'p_session_id': session_id,
            'p_start': (datetime.now() - timedelta(hours=1)).isoformat(),
            'p_end': datetime.now().isoformat()
        }).execute()
        return jsonify(result.data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── NUEVA RUTA: Regresión Lineal ──────────────────────────────

@app.route('/api/regression')
def api_regression():
    """
    Retorna el último resultado del modelo de regresión lineal.
    Query param opcional: ?behavior=pedestrian_phone (filtra por conducta)
    """
    behavior = request.args.get('behavior', 'all')

    # Si el cliente pide una conducta diferente a la cacheada,
    # recalcular en el momento (operación rápida, <1s)
    with regression_lock:
        cached_behavior = regression_cache.get("behavior_type", "all")
        is_fresh = (
            regression_cache.get("model_trained") and
            cached_behavior == behavior and
            regression_cache.get("last_trained_at") is not None
        )

    if is_fresh and behavior == "all":
        with regression_lock:
            return jsonify(regression_cache.copy())

    # Calcular para la conducta solicitada
    result = compute_linear_regression(behavior)
    return jsonify(result)


@app.route('/api/regression/refresh', methods=['POST'])
def api_regression_refresh():
    """
    Fuerza el recálculo inmediato del modelo de regresión.
    Body JSON opcional: {"behavior": "pedestrian_phone"}
    """
    data = request.get_json(silent=True) or {}
    behavior = data.get('behavior', 'all')

    result = compute_linear_regression(behavior)

    with regression_lock:
        regression_cache.update(result)

    socketio.emit('regression_update', regression_cache.copy())

    return jsonify(result)


@app.route('/api/upload_image', methods=['POST'])
def upload_image():
    try:
        data = request.json
        detection_id = data.get('detection_id')
        image_b64 = data.get('image')

        if not detection_id or not image_b64:
            return jsonify({'error': 'Faltan datos'}), 400

        image_url = save_detection_image(image_b64, detection_id)

        socketio.emit('new_image', {
            'detection_id': detection_id,
            'image_url': image_url,
            'timestamp': datetime.now().isoformat()
        })

        return jsonify({'success': True, 'image_url': image_url})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/images/<filename>')
def get_image(filename):
    filepath = IMAGES_DIR / filename
    if filepath.exists():
        return send_file(filepath, mimetype='image/jpeg')
    return jsonify({'error': 'Imagen no encontrada'}), 404


@app.route('/api/sessions/<session_id>/summary')
def session_summary(session_id):
    try:
        detections = supabase.table('risk_detections')\
            .select('*')\
            .eq('session_id', session_id)\
            .order('detected_at', desc=True)\
            .execute()

        type_stats = {}
        for d in detections.data:
            btype = d['behavior_type']
            if btype not in type_stats:
                type_stats[btype] = {'count': 0, 'avg_confidence': 0, 'confidences': []}
            type_stats[btype]['count'] += 1
            type_stats[btype]['confidences'].append(d['confidence'])

        for btype in type_stats:
            confs = type_stats[btype]['confidences']
            type_stats[btype]['avg_confidence'] = sum(confs) / len(confs)
            del type_stats[btype]['confidences']

        return jsonify({
            'session_id': session_id,
            'total_detections': len(detections.data),
            'type_stats': type_stats,
            'detections': detections.data[:20]
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================
# WEBSOCKET
# ============================================================

@socketio.on('connect')
def handle_connect():
    print('Cliente conectado al dashboard')
    emit('connected', {'message': 'Conectado al servidor'})
    # Enviar regresión actual al cliente recién conectado
    with regression_lock:
        emit('regression_update', regression_cache.copy())


@socketio.on('request_update')
def handle_update_request():
    stats = get_dpm_stats()
    emit('stats_update', stats)


@socketio.on('request_regression')
def handle_regression_request(data):
    """Cliente solicita regresión para una conducta específica."""
    behavior = data.get('behavior', 'all') if data else 'all'
    result = compute_linear_regression(behavior)
    emit('regression_update', result)


# ============================================================
# HILO DE EMISIÓN EN TIEMPO REAL (detecciones nuevas)
# ============================================================

def emit_realtime_detection():
    while True:
        try:
            recent = supabase.table('risk_detections')\
                .select('*')\
                .gte('detected_at', (datetime.now() - timedelta(seconds=10)).isoformat())\
                .execute()

            if recent.data:
                socketio.emit('new_detection', {
                    'detection': recent.data[-1],
                    'timestamp': datetime.now().isoformat()
                })

            time.sleep(5)
        except Exception as e:
            print(f"Error en emisión realtime: {e}")
            time.sleep(10)


# ============================================================
# ARRANQUE DE HILOS Y SERVIDOR
# ============================================================

realtime_thread = threading.Thread(target=emit_realtime_detection, daemon=True)
realtime_thread.start()

# Hilo de regresión lineal (actualiza cada REGRESSION_UPDATE_INTERVAL seg)
regression_thread = threading.Thread(target=_regression_update_loop, daemon=True)
regression_thread.start()

# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    print(f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║     DASHBOARD - DETECTOR DE CONDUCTAS DE RIESGO              ║
    ║                                                              ║
    ║     URL:       http://localhost:{PORT}                        ║
    ║     Puerto:    {PORT}                                         ║
    ║     Debug:     {DEBUG}                                        ║
    ║     Regresión: cada {REGRESSION_UPDATE_INTERVAL}s             ║
    ║     Pronóstico:{REGRESSION_FORECAST_MINUTES} minutos          ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    socketio.run(app, host='0.0.0.0', port=PORT, debug=DEBUG)