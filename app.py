"""
FloodSense AI - Main Server
Flask backend with:
  - Real-time serial reading from Arduino Nano
  - ML inference (RandomForest + GradientBoosting ensemble)
  - Server-Sent Events (SSE) for live dashboard updates
  - Alert history log
  - REST API endpoints

Run: python app.py
Then open: http://localhost:5000
"""

import os
import sys
import json
import time
import threading
import queue
import datetime
import math
from collections import deque
from flask import Flask, render_template, Response, jsonify, request, send_from_directory

import numpy as np
import joblib

# ── Auto-train model if not present ─────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'flood_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
META_PATH   = os.path.join(MODEL_DIR, 'metadata.json')

if not os.path.exists(MODEL_PATH):
    print("[STARTUP] Model not found — training now...")
    from train_model import train
    train()

model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
with open(META_PATH) as f:
    meta = json.load(f)

print(f"[STARTUP] Model loaded — Accuracy: {meta['accuracy']}%")

# ── Flask App ────────────────────────────────────────────
app = Flask(__name__)

# ── Global State ─────────────────────────────────────────
FEATURES = ['rain_raw', 'soil_raw', 'water_dist_cm',
            'temperature_c', 'humidity_pct', 'water_rise_velocity']
LABEL_NAMES = {0: 'Safe', 1: 'Flood', 2: 'Landslide', 3: 'Flood + Landslide'}
LABEL_COLORS = {0: 'green', 1: 'blue', 2: 'amber', 3: 'red'}

HISTORY_LEN = 60
history = deque(maxlen=HISTORY_LEN)
alert_log = deque(maxlen=200)
clients = []          # SSE client queues
state_lock = threading.Lock()

# Water-rise tracking
prev_dist     = None
prev_dist_time = 0.0

# Thresholds
RAIN_THRESH  = 400
SOIL_THRESH  = 350
DIST_FLOOD   = 15.0
TEMP_THRESH  = 35.0
HUM_THRESH   = 80.0
RISE_DELTA   = 5.0   # cm per 5 s = sudden rise

# Serial port handle
serial_port   = None
serial_thread = None
serial_active = False

# Simulation fallback
sim_thread    = None
sim_active    = False
sim_values    = {'rain': 512, 'soil': 512, 'dist': 50.0, 'temp': 25.0, 'hum': 60.0}


# ── ML Inference ─────────────────────────────────────────
def predict(rain, soil, dist, temp, hum, rise_v):
    X = np.array([[rain, soil, dist, temp, hum, rise_v]])
    X_s = scaler.transform(X)
    label   = int(model.predict(X_s)[0])
    proba   = model.predict_proba(X_s)[0].tolist()
    return label, proba


def compute_rise_velocity(dist):
    global prev_dist, prev_dist_time
    now = time.time()
    rv = 0.0
    if prev_dist is not None and dist > 0:
        dt = now - prev_dist_time
        if 0 < dt <= 10:
            delta = prev_dist - dist   # positive = water rising
            if delta > 0:
                rv = delta / dt        # cm/s
    if dist > 0:
        prev_dist      = dist
        prev_dist_time = now
    return max(0.0, rv)


def sudden_rise(rv):
    return rv >= 1.0   # ≥ 1 cm/s = sudden


def build_alert_messages(label, rain, soil, dist, temp, hum, rv, proba):
    causes = []
    actions = []

    flood_pct    = round(proba[1] * 100, 1) if len(proba) > 1 else 0
    slide_pct    = round(proba[2] * 100, 1) if len(proba) > 2 else 0
    both_pct     = round(proba[3] * 100, 1) if len(proba) > 3 else 0

    if label == 0:
        return [], [], flood_pct, slide_pct, both_pct

    if label in (1, 3):
        if rain < RAIN_THRESH:
            causes.append(f"Heavy rainfall detected (sensor: {rain}/1023 — {'extreme' if rain < 200 else 'heavy'})")
        if dist > 0 and dist < DIST_FLOOD:
            causes.append(f"Critical water level — only {dist:.1f}cm from sensor")
        if sudden_rise(rv):
            causes.append(f"Sudden water rise (velocity {rv:.2f} cm/s — dangerous)")
        if hum > HUM_THRESH:
            causes.append(f"High atmospheric humidity ({hum:.0f}%) amplifying runoff")
        actions += [
            "Avoid all low-lying areas and water bodies immediately",
            "Move valuables and people to higher ground",
            "Do NOT cross flooded roads or bridges",
            "Alert downstream communities",
            "Contact emergency services: 112 / NDRF"
        ]

    if label in (2, 3):
        if soil < SOIL_THRESH:
            causes.append(f"Critically saturated soil (sensor: {soil}/1023 — {'extreme' if soil < 150 else 'high'} saturation)")
        if rain < RAIN_THRESH:
            causes.append(f"Prolonged rainfall weakening slope stability")
        if hum > HUM_THRESH:
            causes.append(f"Very high humidity ({hum:.0f}%) — soil cohesion reduced")
        if temp > TEMP_THRESH:
            causes.append(f"High temperature ({temp:.1f}°C) causing soil stress cracks")
        if soil < SOIL_THRESH and rain < RAIN_THRESH:
            causes.append("Combined rain + saturated soil — amplified landslide risk")
        actions += [
            "Evacuate slopes, hillsides, and valley floors",
            "Watch for cracks, tilting trees, or unusual ground sounds",
            "Shut off gas and electricity before evacuating",
            "Avoid stream channels and areas below steep slopes",
            "Report ground movement to NDMA: 1078"
        ]

    return causes, list(dict.fromkeys(actions)), flood_pct, slide_pct, both_pct


def process_reading(rain, soil, dist, temp, hum):
    rv    = compute_rise_velocity(dist)
    label, proba = predict(rain, soil, dist, temp, hum, rv)
    causes, actions, fp, sp, bp = build_alert_messages(
        label, rain, soil, dist, temp, hum, rv, proba
    )
    sr = sudden_rise(rv)

    record = {
        'ts':         datetime.datetime.now().isoformat(timespec='seconds'),
        'rain':       int(rain),
        'soil':       int(soil),
        'dist':       round(float(dist), 1),
        'temp':       round(float(temp), 1),
        'hum':        round(float(hum), 1),
        'rise_v':     round(rv, 3),
        'sudden':     sr,
        'label':      label,
        'label_name': LABEL_NAMES[label],
        'label_color':LABEL_COLORS[label],
        'proba':      [round(p * 100, 1) for p in proba],
        'flood_pct':  fp,
        'slide_pct':  sp,
        'both_pct':   bp,
        'causes':     causes,
        'actions':    actions,
    }

    with state_lock:
        history.append(record)
        if label != 0 or sr:
            alert_log.appendleft({**record, 'is_sudden': sr})

    broadcast(record)
    return record


def broadcast(data):
    dead = []
    msg  = f"data: {json.dumps(data)}\n\n"
    for q in clients:
        try:
            q.put_nowait(msg)
        except Exception:
            dead.append(q)
    for q in dead:
        clients.remove(q)


# ── Serial Reader ────────────────────────────────────────
def serial_reader(port, baud):
    global serial_active
    try:
        import serial
        ser = serial.Serial(port, baud, timeout=2)
        print(f"[SERIAL] Connected to {port} @ {baud} baud")
        buf = ''
        while serial_active:
            try:
                raw = ser.readline().decode('utf-8', errors='replace').strip()
                if raw.startswith('{'):
                    j = json.loads(raw)
                    process_reading(
                        j.get('rain', 512), j.get('soil', 512),
                        j.get('dist', 50),  j.get('temp', 25),
                        j.get('hum', 60)
                    )
            except (json.JSONDecodeError, KeyError):
                pass
            except Exception as e:
                print(f"[SERIAL] Error: {e}")
                break
        ser.close()
        print("[SERIAL] Disconnected")
    except Exception as e:
        print(f"[SERIAL] Could not open {port}: {e}")
        serial_active = False


# ── Simulator (fallback when no Arduino) ────────────────
def simulator():
    global sim_active
    print("[SIM] Simulator started")
    t = 0
    while sim_active:
        v = sim_values.copy()
        # Add gentle drift so the graph has life
        rain = max(0, min(1023, v['rain'] + np.random.randint(-10, 11)))
        soil = max(0, min(1023, v['soil'] + np.random.randint(-8, 9)))
        dist = max(2,  min(200, v['dist'] + np.random.uniform(-0.5, 0.5)))
        temp = max(5,  min(55,  v['temp'] + np.random.uniform(-0.1, 0.1)))
        hum  = max(0,  min(100, v['hum']  + np.random.uniform(-0.2, 0.2)))
        process_reading(int(rain), int(soil), dist, temp, hum)
        t += 1
        time.sleep(1.5)
    print("[SIM] Simulator stopped")


def start_simulator():
    global sim_thread, sim_active
    sim_active = True
    sim_thread = threading.Thread(target=simulator, daemon=True)
    sim_thread.start()


def stop_simulator():
    global sim_active
    sim_active = False


# ── Routes ───────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', meta=meta)


@app.route('/stream')
def stream():
    q = queue.Queue(maxsize=30)
    clients.append(q)

    def gen():
        # Send last known reading immediately
        with state_lock:
            if history:
                yield f"data: {json.dumps(history[-1])}\n\n"
        while True:
            try:
                msg = q.get(timeout=20)
                yield msg
            except queue.Empty:
                yield ': heartbeat\n\n'
            except GeneratorExit:
                break
        if q in clients:
            clients.remove(q)

    return Response(gen(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache',
                             'X-Accel-Buffering': 'no'})


@app.route('/api/history')
def api_history():
    with state_lock:
        return jsonify(list(history))


@app.route('/api/alerts')
def api_alerts():
    with state_lock:
        return jsonify(list(alert_log))


@app.route('/api/meta')
def api_meta():
    return jsonify(meta)


@app.route('/api/sim', methods=['POST'])
def api_sim():
    d = request.json or {}
    sim_values.update({k: v for k, v in d.items() if k in sim_values})
    return jsonify({'ok': True})


@app.route('/api/serial/connect', methods=['POST'])
def api_serial_connect():
    global serial_thread, serial_active
    d    = request.json or {}
    port = d.get('port', 'COM3')
    baud = int(d.get('baud', 9600))
    stop_simulator()
    serial_active = True
    serial_thread = threading.Thread(
        target=serial_reader, args=(port, baud), daemon=True)
    serial_thread.start()
    return jsonify({'ok': True, 'port': port, 'baud': baud})


@app.route('/api/serial/disconnect', methods=['POST'])
def api_serial_disconnect():
    global serial_active
    serial_active = False
    start_simulator()
    return jsonify({'ok': True})


@app.route('/api/serial/ports')
def api_serial_ports():
    try:
        import serial.tools.list_ports
        ports = [{'device': p.device, 'description': p.description}
                 for p in serial.tools.list_ports.comports()]
    except Exception:
        ports = []
    return jsonify(ports)


# ── Entry Point ──────────────────────────────────────────
if __name__ == '__main__':
    start_simulator()
    print("\n" + "=" * 50)
    print("  FloodSense AI Dashboard")
    print("  Open: http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)