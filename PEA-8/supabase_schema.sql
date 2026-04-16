-- ============================================================
-- ESQUEMA SUPABASE - DETECTOR DE CONDUCTAS DE RIESGO EN TRÁNSITO
-- ============================================================
-- Pensado para calcular:
--   - Detecciones por minuto (DPM)
--   - Detecciones por hora
--   - Frecuencia por tipo de conducta
--   - Sesiones de monitoreo con estadísticas
--   - Picos de riesgo por franja horaria
-- ============================================================

-- 1. TABLA: sesiones de monitoreo
CREATE TABLE IF NOT EXISTS monitoring_sessions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at        TIMESTAMPTZ,
    camera_id       TEXT NOT NULL DEFAULT 'default',
    location        TEXT,
    notes           TEXT,
    total_detections INTEGER DEFAULT 0,
    duration_seconds  INTEGER,          -- se calcula al cerrar la sesión
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2. TABLA PRINCIPAL: detecciones individuales
CREATE TABLE IF NOT EXISTS risk_detections (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id      UUID REFERENCES monitoring_sessions(id) ON DELETE SET NULL,

    -- Tipo de conducta de riesgo detectada
    behavior_type   TEXT NOT NULL,       -- 'pedestrian_phone', 'jaywalking', etc.
    behavior_label  TEXT NOT NULL,       -- Etiqueta legible para humanos
    risk_level      TEXT NOT NULL CHECK (risk_level IN ('low', 'medium', 'high', 'critical')),

    -- Confianza del modelo
    confidence      FLOAT4 NOT NULL CHECK (confidence BETWEEN 0 AND 1),

    -- Tiempo exacto (clave para calcular DPM)
    detected_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- Campos extraídos para facilitar GROUP BY sin EXTRACT()
    detected_date   DATE NOT NULL DEFAULT CURRENT_DATE,
    detected_hour   SMALLINT NOT NULL DEFAULT EXTRACT(HOUR FROM now())::SMALLINT,
    detected_minute SMALLINT NOT NULL DEFAULT EXTRACT(MINUTE FROM now())::SMALLINT,

    -- Metadata del frame
    frame_number    INTEGER,
    frame_width     INTEGER,
    frame_height    INTEGER,

    -- Bounding box del objeto detectado (normalizado 0-1)
    bbox_x          FLOAT4,
    bbox_y          FLOAT4,
    bbox_w          FLOAT4,
    bbox_h          FLOAT4,

    -- Metadatos extra (JSON libre para extensibilidad)
    extra_data      JSONB DEFAULT '{}'::jsonb,

    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 3. TABLA: resumen por minuto (para consultas rápidas de DPM)
--    Se puede llenar con un trigger o desde Python al cerrar ventanas de 1 min
CREATE TABLE IF NOT EXISTS detections_per_minute (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id      UUID REFERENCES monitoring_sessions(id) ON DELETE CASCADE,
    window_start    TIMESTAMPTZ NOT NULL,  -- inicio del minuto
    window_end      TIMESTAMPTZ NOT NULL,  -- fin del minuto (window_start + 1 min)
    behavior_type   TEXT NOT NULL,
    risk_level      TEXT NOT NULL,
    count           INTEGER NOT NULL DEFAULT 0,
    avg_confidence  FLOAT4,
    max_confidence  FLOAT4,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (session_id, window_start, behavior_type)
);

-- ============================================================
-- ÍNDICES para consultas de series temporales
-- ============================================================
CREATE INDEX IF NOT EXISTS idx_risk_detections_detected_at
    ON risk_detections (detected_at DESC);

CREATE INDEX IF NOT EXISTS idx_risk_detections_session
    ON risk_detections (session_id, detected_at DESC);

CREATE INDEX IF NOT EXISTS idx_risk_detections_behavior
    ON risk_detections (behavior_type, detected_at DESC);

CREATE INDEX IF NOT EXISTS idx_risk_detections_risk_level
    ON risk_detections (risk_level, detected_at DESC);

CREATE INDEX IF NOT EXISTS idx_risk_detections_date_hour
    ON risk_detections (detected_date, detected_hour, detected_minute);

CREATE INDEX IF NOT EXISTS idx_dpm_window
    ON detections_per_minute (session_id, window_start);

-- ============================================================
-- VISTAS útiles para cálculos posteriores
-- ============================================================

-- Vista: DPM en tiempo real (últimos 5 minutos, por tipo)
CREATE OR REPLACE VIEW v_dpm_realtime AS
SELECT
    behavior_type,
    behavior_label,
    risk_level,
    date_trunc('minute', detected_at) AS minute_bucket,
    COUNT(*)                           AS detections,
    AVG(confidence)                    AS avg_confidence,
    MAX(confidence)                    AS max_confidence
FROM risk_detections
WHERE detected_at >= now() - INTERVAL '5 minutes'
GROUP BY behavior_type, behavior_label, risk_level, date_trunc('minute', detected_at)
ORDER BY minute_bucket DESC, detections DESC;

-- Vista: Resumen por hora del día
CREATE OR REPLACE VIEW v_hourly_summary AS
SELECT
    detected_date,
    detected_hour,
    behavior_type,
    behavior_label,
    risk_level,
    COUNT(*)            AS total_detections,
    AVG(confidence)     AS avg_confidence,
    COUNT(*) / 60.0     AS avg_dpm         -- promedio de DPM dentro de la hora
FROM risk_detections
GROUP BY detected_date, detected_hour, behavior_type, behavior_label, risk_level
ORDER BY detected_date DESC, detected_hour DESC;

-- Vista: Top conductas por sesión
CREATE OR REPLACE VIEW v_session_behavior_summary AS
SELECT
    rd.session_id,
    ms.started_at,
    ms.camera_id,
    rd.behavior_type,
    rd.behavior_label,
    rd.risk_level,
    COUNT(*)                            AS total,
    AVG(rd.confidence)                  AS avg_confidence,
    MIN(rd.detected_at)                 AS first_seen,
    MAX(rd.detected_at)                 AS last_seen,
    EXTRACT(EPOCH FROM (MAX(rd.detected_at) - MIN(rd.detected_at))) AS span_seconds
FROM risk_detections rd
JOIN monitoring_sessions ms ON ms.id = rd.session_id
GROUP BY rd.session_id, ms.started_at, ms.camera_id,
         rd.behavior_type, rd.behavior_label, rd.risk_level
ORDER BY total DESC;

-- ============================================================
-- FUNCIÓN: calcular DPM para un rango de tiempo y tipo
-- ============================================================
CREATE OR REPLACE FUNCTION get_dpm(
    p_session_id UUID,
    p_behavior_type TEXT DEFAULT NULL,
    p_start TIMESTAMPTZ DEFAULT now() - INTERVAL '1 hour',
    p_end   TIMESTAMPTZ DEFAULT now()
)
RETURNS TABLE (
    minute_bucket   TIMESTAMPTZ,
    behavior_type   TEXT,
    detections      BIGINT,
    dpm             NUMERIC
) LANGUAGE sql STABLE AS $$
    SELECT
        date_trunc('minute', detected_at)   AS minute_bucket,
        behavior_type,
        COUNT(*)                            AS detections,
        COUNT(*)::NUMERIC / 1.0             AS dpm
    FROM risk_detections
    WHERE session_id = p_session_id
      AND detected_at BETWEEN p_start AND p_end
      AND (p_behavior_type IS NULL OR behavior_type = p_behavior_type)
    GROUP BY date_trunc('minute', detected_at), behavior_type
    ORDER BY minute_bucket DESC;
$$;

-- ============================================================
-- TRIGGER: actualizar total_detections en monitoring_sessions
-- ============================================================
CREATE OR REPLACE FUNCTION trg_update_session_count()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    UPDATE monitoring_sessions
    SET total_detections = total_detections + 1
    WHERE id = NEW.session_id;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_risk_detection_insert ON risk_detections;
CREATE TRIGGER trg_risk_detection_insert
    AFTER INSERT ON risk_detections
    FOR EACH ROW
    WHEN (NEW.session_id IS NOT NULL)
    EXECUTE FUNCTION trg_update_session_count();

-- ============================================================
-- ROW LEVEL SECURITY (RLS)
-- ============================================================
ALTER TABLE monitoring_sessions  ENABLE ROW LEVEL SECURITY;
ALTER TABLE risk_detections      ENABLE ROW LEVEL SECURITY;
ALTER TABLE detections_per_minute ENABLE ROW LEVEL SECURITY;

-- Política: permitir INSERT/SELECT con la service_role key (Python backend)
-- La service_role bypasea RLS por defecto, pero es buena práctica explicitarlo.

-- Para anon key (solo lectura pública opcional - comentar si no se necesita)
-- CREATE POLICY "anon_read" ON risk_detections FOR SELECT TO anon USING (true);

-- Política para service_role (acceso total desde Python)
CREATE POLICY "service_full_access_sessions" ON monitoring_sessions
    FOR ALL TO service_role USING (true) WITH CHECK (true);

CREATE POLICY "service_full_access_detections" ON risk_detections
    FOR ALL TO service_role USING (true) WITH CHECK (true);

CREATE POLICY "service_full_access_dpm" ON detections_per_minute
    FOR ALL TO service_role USING (true) WITH CHECK (true);

-- ============================================================
-- GRANTS mínimos necesarios para el rol anon/authenticated
-- (si se accede desde frontend en el futuro)
-- ============================================================
GRANT SELECT ON v_dpm_realtime          TO anon, authenticated;
GRANT SELECT ON v_hourly_summary        TO anon, authenticated;
GRANT SELECT ON v_session_behavior_summary TO anon, authenticated;
GRANT EXECUTE ON FUNCTION get_dpm TO anon, authenticated;

-- Para insertar desde Python usando service_role key, no se necesita GRANT adicional
-- La service_role key ya tiene permisos completos.

-- ============================================================
-- DATOS DE EJEMPLO (opcional, comentar en producción)
-- ============================================================
/*
INSERT INTO monitoring_sessions (camera_id, location, notes)
VALUES ('cam_01', 'Av. Principal esq. Jr. Lima', 'Prueba inicial del sistema');
*/