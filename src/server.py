r"""Laptop server: receives ECG + MAX30100 values and returns the overall status.

Run (repo folder, venv active):
  python src\server.py

POST /analyze  with JSON:
  {"fs": 250, "hr": 75, "spo2": 97, "leads_off_pct": 0, "ecg": [2031, 2040, ...]}
  (hr / spo2 = 0 or missing means no finger. ecg must be at least 10 s long.)
GET  /health   -> {"ok": true}
"""
import json
import os
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict as P
import decision as D

PORT = 5000
MODEL, COLS = P.load_model("v3")
STATUS_CODE = {"Normal": 0, "Caution": 1, "Alert": 2, "Remeasure": 3}
ECG_CODE = {"N": 0, "A": 1, "O": 2, "~": 3, "?": 4, None: 4}


def analyze(body):
    fs = float(body.get("fs", 250))
    ecg = np.asarray(body["ecg"], dtype=float)
    hr, spo2 = body.get("hr"), body.get("spo2")
    off = float(body.get("leads_off_pct", 0))

    key, ecg_hr, probs, ecg_reason = None, None, None, ""
    if off <= D.LEADOFF_LIMIT:
        proba, avg = P.predict_signal(ecg, fs, MODEL, COLS)     # ValueError if < 10 s
        key, ecg_reason = P.decide(proba, avg)
        ecg_hr = D.ecg_heart_rate(ecg, fs)
        probs = {n: round(float(v), 3) for n, v in zip(P.NAMES, avg)}
    status, why = D.overall_status(key, ecg_hr, hr, spo2, off)
    return {
        "status": status,
        "status_code": STATUS_CODE[status],
        "ecg_result": D.ECG_NAMES[key],
        "ecg_code": ECG_CODE[key],
        "ecg_hr": None if ecg_hr is None else round(ecg_hr),
        "probabilities": probs,
        "reasons": why,
        "ecg_note": ecg_reason,
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "use POST /analyze"})

    def do_POST(self):
        if self.path != "/analyze":
            return self._send(404, {"error": "use POST /analyze"})
        t0 = time.time()
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n))
            out = analyze(body)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as err:
            print(f"[{time.strftime('%H:%M:%S')}] bad request: {err}", flush=True)
            return self._send(400, {"error": str(err)})
        print(f"[{time.strftime('%H:%M:%S')}] {out['status'].upper():9s} | ECG: {out['ecg_result']:32s} | "
              f"{len(body['ecg'])} samples | {time.time() - t0:.2f} s", flush=True)
        self._send(200, out)

    def log_message(self, *args):
        pass


def my_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "your-laptop-ip"


if __name__ == "__main__":
    print(f"Server running. The ESP32 should send to: http://{my_ip()}:{PORT}/analyze")
    print("Press Ctrl+C to stop.")
    try:
        ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")