r"""Laptop server: receives ECG + MAX30100 values and returns the overall status.

Run (repo folder, venv active):
  python src\server.py

POST /analyze  with JSON:
  {"fs": 250, "hr": 75, "spo2": 97, "leads_off_pct": 0, "seg_off": [0, 0, 0], "ecg": [2031, 2040, ...]}
  hr / spo2 = 0 or missing means no finger. ecg must be at least 10 s long.
  seg_off = % of electrode-off samples in each equal part of the ecg (3 parts of 10 s for a 30 s window).
            Parts above 5 % are skipped and at least 2 clean parts are needed.
            Without seg_off the whole window is judged by leads_off_pct (old rule).
GET  /health   -> {"ok": true}
"""
import json
import os
import socket
import sys
import time
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict as P
import decision as D

PORT = 5000
MIN_CLEAN = 2                 # at least this many clean parts are needed
MODEL, COLS = P.load_model("v3")
STATUS_CODE = {"Normal": 0, "Caution": 1, "Alert": 2, "Remeasure": 3}
ECG_CODE = {"N": 0, "A": 1, "O": 2, "~": 3, "?": 4, None: 4}


def to_10s_at_300hz(seg, fs):
    """Resample one equal part of the window to exactly 10 s at 300 Hz (3000 samples)."""
    seg = np.asarray(seg, dtype=float)
    mean = seg.mean()
    r = Fraction(300 / fs).limit_denominator(100)
    y = resample_poly(seg - mean, r.numerator, r.denominator, padtype="line")
    if len(y) != 3000:
        y = np.interp(np.linspace(0, len(y) - 1, 3000), np.arange(len(y)), y)
    return y + mean


def analyze(body):
    fs = float(body.get("fs", 250))
    ecg = np.asarray(body["ecg"], dtype=float)
    hr, spo2 = body.get("hr"), body.get("spo2")
    off = float(body.get("leads_off_pct", 0))
    seg_off = body.get("seg_off")

    use, fs_use = ecg, fs
    used = total = 0
    contact_msg, note = None, ""

    if seg_off:
        seg_off = [float(x) for x in seg_off]
        total = len(seg_off)
        seg_len = len(ecg) // total
        if not 9 <= seg_len / fs <= 11:
            raise ValueError("each ECG part must be about 10 s long")
        flags = [x <= D.LEADOFF_LIMIT for x in seg_off]
        used = sum(flags)
        if used >= min(MIN_CLEAN, total):
            if used < total:
                note = f"used {used} of {total} ECG parts (the others had electrodes off)"
            use = np.concatenate([to_10s_at_300hz(ecg[i * seg_len:(i + 1) * seg_len], fs)
                                  for i in range(total) if flags[i]])
            fs_use = 300.0
            off = 0.0                         # contact was good in the parts we analyse
        else:
            contact_msg = f"only {used} of {total} ECG parts had good electrode contact (need {MIN_CLEAN})"
            off = max(off, 100.0 * (total - used) / total, D.LEADOFF_LIMIT + 1)

    key, ecg_hr, probs, ecg_reason = None, None, None, ""
    if off <= D.LEADOFF_LIMIT:
        proba, avg = P.predict_signal(use, fs_use, MODEL, COLS)     # ValueError if < 10 s
        key, ecg_reason = P.decide(proba, avg)
        ecg_hr = D.ecg_heart_rate(use, fs_use)
        probs = {n: round(float(v), 3) for n, v in zip(P.NAMES, avg)}
    status, why = D.overall_status(key, ecg_hr, hr, spo2, off)
    if contact_msg and why:
        why[0] = contact_msg
    return {
        "status": status,
        "status_code": STATUS_CODE[status],
        "ecg_result": D.ECG_NAMES[key],
        "ecg_code": ECG_CODE[key],
        "ecg_hr": None if ecg_hr is None else round(ecg_hr),
        "probabilities": probs,
        "reasons": why,
        "ecg_note": (ecg_reason + " " + note).strip(),
        "parts_used": used,
        "parts_total": total,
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
        hr_txt = "n/a" if body.get("hr") is None else f"{float(body['hr']):.0f}"
        sp_txt = "n/a" if body.get("spo2") is None else f"{float(body['spo2']):.0f}"
        parts = f"parts {out['parts_used']}/{out['parts_total']}" if out["parts_total"] else "parts n/a"
        print(f"[{time.strftime('%H:%M:%S')}] {out['status'].upper():9s} | ECG: {out['ecg_result']:28s} | "
              f"MAX30100 HR {hr_txt} SpO2 {sp_txt} | leads off {float(body.get('leads_off_pct', 0)):.0f}% | "
              f"{parts} | {time.time() - t0:.2f} s | {'; '.join(out['reasons'])}", flush=True)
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
