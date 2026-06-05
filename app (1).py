"""
Shield-Agro — Heatmap API
Flask backend para Render.com
Endpoints: /heatmap, /health
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import requests
import numpy as np
from datetime import datetime, timedelta
import time

app = Flask(__name__)
CORS(app)  # Permite llamadas desde Lovable

# ============================================================
# PARÁMETROS BIOLÓGICOS
# ============================================================
TBASE_MONILIA    = 18.0
TMAX_BIO_MONILIA = 32.0
GDA_CICLO_MONILIA = 300

TBASE_PHYTO      = 15.0
TMAX_BIO_PHYTO   = 35.0
GDA_CICLO_PHYTO  = 250

HR_UMBRAL_MONILIA   = 85
HR_UMBRAL_PHYTO     = 90
T_OPT_MIN_MONILIA   = 22
T_OPT_MAX_MONILIA   = 28
T_OPT_MIN_PHYTO     = 24
T_OPT_MAX_PHYTO     = 30


# ============================================================
# UTILIDADES
# ============================================================

def crear_grilla(lat_c, lon_c, radio_km=10, paso_km=2.0):
    """Genera grilla de puntos dentro del radio en km."""
    delta_lat = paso_km / 111.0
    delta_lon = paso_km / (111.0 * np.cos(np.radians(lat_c)))
    radio_lat = radio_km / 111.0
    radio_lon = radio_km / (111.0 * np.cos(np.radians(lat_c)))

    puntos = []
    lat = lat_c - radio_lat
    while lat <= lat_c + radio_lat:
        lon = lon_c - radio_lon
        while lon <= lon_c + radio_lon:
            dist = np.sqrt(
                ((lat - lat_c) * 111) ** 2 +
                ((lon - lon_c) * 111 * np.cos(np.radians(lat_c))) ** 2
            )
            if dist <= radio_km:
                puntos.append({
                    'lat': round(lat, 4),
                    'lon': round(lon, 4),
                    'dist_km': round(dist, 2)
                })
            lon += delta_lon
        lat += delta_lat
    return puntos


def fetch_openmeteo(lat, lon, fecha_inicio, fecha_fin):
    """Consulta Open-Meteo Archive API."""
    url = 'https://archive-api.open-meteo.com/v1/archive'
    params = {
        'latitude':  lat,
        'longitude': lon,
        'start_date': fecha_inicio,
        'end_date':   fecha_fin,
        'daily': 'temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_mean',
        'timezone': 'America/Guayaquil'
    }
    try:
        r = requests.get(url, params=params, timeout=12)
        return r.json().get('daily', {})
    except Exception:
        return None


def calcular_metricas(daily):
    """Calcula GDA, fases, VPD e índice de riesgo para un punto."""
    if not daily or 'temperature_2m_max' not in daily:
        return None

    tmax_arr   = daily['temperature_2m_max']
    tmin_arr   = daily['temperature_2m_min']
    precip_arr = daily['precipitation_sum']
    hr_arr     = daily.get('relative_humidity_2m_mean', [75] * len(tmax_arr))

    # Punto de reinicio — último día con precip >= 5mm
    dia0 = 0
    for i in range(len(precip_arr) - 1, -1, -1):
        if precip_arr[i] and precip_arr[i] >= 5.0:
            dia0 = i
            break

    acum_m = acum_p = 0.0
    vent_m = vent_p = 0
    hr_sum = t_sum = vpd_sum = 0.0
    n = 0

    for i in range(dia0, len(tmax_arr)):
        tmax   = tmax_arr[i]   or 25.0
        tmin   = tmin_arr[i]   or 18.0
        hr     = hr_arr[i]     or 75.0
        precip = precip_arr[i] or 0.0
        tm     = (tmax + tmin) / 2.0

        acum_m += max(0, min(tm, TMAX_BIO_MONILIA) - TBASE_MONILIA)
        acum_p += max(0, min(tm, TMAX_BIO_PHYTO)   - TBASE_PHYTO)

        if hr >= HR_UMBRAL_MONILIA and T_OPT_MIN_MONILIA <= tm <= T_OPT_MAX_MONILIA:
            vent_m += 1
        if hr >= HR_UMBRAL_PHYTO and T_OPT_MIN_PHYTO <= tm <= T_OPT_MAX_PHYTO and precip > 0:
            vent_p += 1

        es   = 0.6108 * np.exp((17.27 * tm) / (tm + 237.3))
        vpd  = es * (1 - hr / 100.0)
        hr_sum  += hr
        t_sum   += tm
        vpd_sum += vpd
        n += 1

    n = max(n, 1)

    # Fase Monilia
    if acum_m < 80:    fase_m = 'Inoculación'
    elif acum_m < 180: fase_m = 'Colonización'
    elif acum_m < 300: fase_m = 'Pre-esporulación'
    else:              fase_m = 'Esporulación activa'

    # Fase Phytophthora
    if acum_p < 60:    fase_p = 'Germinación'
    elif acum_p < 150: fase_p = 'Penetración'
    elif acum_p < 250: fase_p = 'Lesión visible'
    else:              fase_p = 'Reinfección'

    indice = min(100, (
        (acum_m / GDA_CICLO_MONILIA) * 40 +
        (acum_p / GDA_CICLO_PHYTO)   * 30 +
        (vent_m / 14) * 20 +
        (vent_p / 14) * 10
    ) * 100)

    return {
        'gda_monilia':          round(acum_m, 1),
        'gda_phyto':            round(acum_p, 1),
        'pct_monilia':          round((acum_m / GDA_CICLO_MONILIA) * 100, 1),
        'pct_phyto':            round((acum_p / GDA_CICLO_PHYTO)   * 100, 1),
        'fase_monilia':         fase_m,
        'fase_phyto':           fase_p,
        'dias_ventana_monilia': vent_m,
        'dias_ventana_phyto':   vent_p,
        'hr_media':             round(hr_sum  / n, 1),
        't_media':              round(t_sum   / n, 1),
        'vpd_medio':            round(vpd_sum / n, 3),
        'indice_riesgo':        round(indice,  1),
        'dias_desde_lluvia':    len(tmax_arr) - dia0
    }


# ============================================================
# ENDPOINTS
# ============================================================

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'Shield-Agro Heatmap API'})


@app.route('/heatmap', methods=['GET'])
def heatmap():
    """
    Parámetros GET:
        lat      — latitud del pin
        lon      — longitud del pin
        radio    — radio en km (default 10)
        paso     — paso de grilla en km (default 2)
        dias     — días históricos (default 30)
    Respuesta JSON:
        {
          "pin": {lat, lon},
          "radio_km": int,
          "fecha_inicio": str,
          "fecha_fin": str,
          "puntos": [ {lat, lon, dist_km, gda_monilia, gda_phyto,
                       pct_monilia, pct_phyto, fase_monilia, fase_phyto,
                       dias_ventana_monilia, dias_ventana_phyto,
                       hr_media, t_media, vpd_medio,
                       indice_riesgo, dias_desde_lluvia}, ... ],
          "resumen": { promedios y totales }
        }
    """
    try:
        lat   = float(request.args.get('lat',   -0.9845))
        lon   = float(request.args.get('lon',  -80.2465))
        radio = float(request.args.get('radio', 10))
        paso  = float(request.args.get('paso',   2))
        dias  = int(request.args.get('dias',    30))
    except ValueError:
        return jsonify({'error': 'Parámetros inválidos'}), 400

    hoy          = datetime.now()
    fecha_inicio = (hoy - timedelta(days=dias)).strftime('%Y-%m-%d')
    fecha_fin    = (hoy - timedelta(days=1)).strftime('%Y-%m-%d')

    grilla    = crear_grilla(lat, lon, radio_km=radio, paso_km=paso)
    resultados = []

    for i, punto in enumerate(grilla):
        daily    = fetch_openmeteo(punto['lat'], punto['lon'], fecha_inicio, fecha_fin)
        metricas = calcular_metricas(daily)
        if metricas:
            resultados.append({
                'lat':      punto['lat'],
                'lon':      punto['lon'],
                'dist_km':  punto['dist_km'],
                **metricas
            })
        if i % 8 == 0 and i > 0:
            time.sleep(0.3)   # Evitar rate-limit Open-Meteo

    if not resultados:
        return jsonify({'error': 'Sin datos disponibles para la zona'}), 503

    # Resumen estadístico
    indices  = [p['indice_riesgo'] for p in resultados]
    resumen  = {
        'n_puntos':            len(resultados),
        'indice_promedio':     round(np.mean(indices), 1),
        'indice_maximo':       round(np.max(indices),  1),
        'indice_minimo':       round(np.min(indices),  1),
        'gda_monilia_promedio': round(np.mean([p['gda_monilia'] for p in resultados]), 1),
        'gda_phyto_promedio':  round(np.mean([p['gda_phyto']   for p in resultados]), 1),
        'vpd_promedio':        round(np.mean([p['vpd_medio']    for p in resultados]), 3),
        'hr_promedio':         round(np.mean([p['hr_media']     for p in resultados]), 1),
        'zonas_criticas':      sum(1 for p in resultados if p['indice_riesgo'] >= 75),
        'zonas_altas':         sum(1 for p in resultados if 50 <= p['indice_riesgo'] < 75),
        'zonas_medias':        sum(1 for p in resultados if 25 <= p['indice_riesgo'] < 50),
        'zonas_bajas':         sum(1 for p in resultados if p['indice_riesgo'] < 25),
        'pct_esporulacion':    round(
            sum(1 for p in resultados if p['fase_monilia'] in ['Pre-esporulación', 'Esporulación activa'])
            / len(resultados) * 100, 1
        )
    }

    return jsonify({
        'pin':          {'lat': lat, 'lon': lon},
        'radio_km':     radio,
        'fecha_inicio': fecha_inicio,
        'fecha_fin':    fecha_fin,
        'puntos':       resultados,
        'resumen':      resumen
    })


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
