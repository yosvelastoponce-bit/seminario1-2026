# 🚦 Traffic Risk Detector

Sistema de detección en tiempo real de conductas de riesgo en tránsito usando TensorFlow y Supabase.

---

## 📁 Estructura del proyecto

```
traffic_risk_detector/
├── detector.py          # Aplicación principal
├── supabase_schema.sql  # Esquema completo de la base de datos
├── requirements.txt     # Dependencias Python
├── .env.example         # Plantilla de configuración
└── .env                 # Tu configuración (NO subir a git)
```

---

## ⚡ Instalación rápida

```bash
# 1. Clonar/descargar el proyecto
cd traffic_risk_detector

# 2. Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows
# entrar entorno virtual
# venv\Scripts\activate
# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar variables de entorno
cp .env.example .env
# Editar .env con tu SUPABASE_URL y SUPABASE_SERVICE_KEY
```

---

## 🗄️ Configuración de Supabase

### Paso 1: Crear proyecto en Supabase
1. Ir a https://supabase.com y crear cuenta
2. Crear nuevo proyecto
3. Esperar a que el proyecto se inicialice

### Paso 2: Ejecutar el esquema SQL
1. En Supabase Dashboard → **SQL Editor**
2. Copiar y pegar todo el contenido de `supabase_schema.sql`
3. Hacer clic en **Run**

### Paso 3: Obtener las claves API
En Supabase Dashboard → **Settings** → **API**:

| Variable | Dónde encontrarla |
|---|---|
| `SUPABASE_URL` | Project URL |
| `SUPABASE_SERVICE_KEY` | `service_role` key (secret) |

> ⚠️ **Usa siempre la `service_role` key** desde Python (backend).  
> Nunca expongas esta clave en el frontend.

### Paso 4: Verificar permisos
El esquema ya configura las políticas RLS necesarias para que la `service_role` key pueda hacer INSERT/SELECT/UPDATE en todas las tablas. No se requiere configuración adicional.

---

## ▶️ Ejecutar el detector

```bash
# Webcam principal
python detector.py

# Segunda cámara USB
CAMERA_ID=1 python detector.py

# Cámara IP / RTSP
CAMERA_ID=rtsp://admin:pass@192.168.1.100:554/stream python detector.py
```

**Controles durante la ejecución:**
- `Q` → Salir (cierra la sesión en Supabase automáticamente)
- `Ctrl+C` → Salir de emergencia

---

## 🎯 Conductas de riesgo detectadas

| Tipo | Etiqueta | Nivel de riesgo |
|---|---|---|
| `pedestrian_phone` | Peatón con celular | 🔴 High |
| `jaywalking` | Cruce indebido | 🔴 High |
| `person_on_roadway` | Persona en calzada | 🚨 Critical |
| `cyclist_risky` | Ciclista conducta riesgosa | 🟠 Medium |
| `crowd_risk_zone` | Aglomeración en zona de riesgo | 🟠 Medium |
| `running_crosswalk` | Corriendo en cruce peatonal | 🟡 Low |
| `motorcycle_no_helmet` | Motociclista sin casco | 🚨 Critical |
| `vehicle_pedestrian_proximity` | Vehículo cerca de peatón | 🔴 High |

---

## 🗃️ Esquema de base de datos

### Tablas principales

**`monitoring_sessions`** — Una fila por sesión de cámara  
**`risk_detections`** — Una fila por detección individual  
**`detections_per_minute`** — Resumen agregado por minuto (para DPM rápido)

### Campos clave para cálculos DPM

```sql
-- Detecciones por minuto en tiempo real
SELECT * FROM v_dpm_realtime;

-- Función SQL para DPM de una sesión
SELECT * FROM get_dpm('session-uuid-aqui');

-- Resumen por hora
SELECT * FROM v_hourly_summary
WHERE detected_date = CURRENT_DATE;
```

---

## 📊 Consultas útiles para análisis posterior

```sql
-- DPM promedio por tipo de conducta (última hora)
SELECT
    behavior_type,
    behavior_label,
    SUM(count) AS total,
    SUM(count) / 60.0 AS avg_dpm
FROM detections_per_minute
WHERE window_start >= now() - INTERVAL '1 hour'
GROUP BY behavior_type, behavior_label
ORDER BY avg_dpm DESC;

-- Pico de riesgo por franja horaria
SELECT
    detected_hour,
    risk_level,
    COUNT(*) AS total
FROM risk_detections
WHERE detected_date = CURRENT_DATE
GROUP BY detected_hour, risk_level
ORDER BY detected_hour, risk_level;

-- Top 5 minutos más peligrosos
SELECT
    window_start,
    SUM(count) AS total_detecciones
FROM detections_per_minute
GROUP BY window_start
ORDER BY total_detecciones DESC
LIMIT 5;
```

---

## 🔧 Personalización del modelo

El detector usa **SSD MobileNetV2** entrenado en COCO como base.  
Para mejorar la precisión en conductas de tránsito específicas:

1. Recolectar dataset anotado de conductas de riesgo locales
2. Fine-tunear usando TensorFlow Object Detection API
3. Exportar como SavedModel y guardar en `./model/`
4. El detector lo cargará automáticamente al arrancar

---

## 🚀 Roadmap

- [ ] Dashboard web de estadísticas DPM en tiempo real
- [ ] Alertas automáticas por Telegram/WhatsApp
- [ ] Soporte multi-cámara simultáneo
- [ ] Modelo fine-tuneado para conductas peruanas específicas
- [ ] Reportes automáticos por turno