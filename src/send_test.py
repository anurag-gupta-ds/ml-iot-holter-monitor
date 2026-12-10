r"""Send a saved ECG recording to the server, like the ESP32 will.

Usage (server must be running in another window):
  python src\send_test.py esp32_recordings\ecg_rest3.csv --hr 75 --spo2 97
  python src\send_test.py esp32_recordings\ecg_rest3.csv --hr 75 --spo2 97 --seg-off 0,100,0
"""
import argparse
import json
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--fs", type=float, default=250)
ap.add_argument("--hr", type=float, default=0, help="MAX30100 heart rate, 0 = no finger")
ap.add_argument("--spo2", type=float, default=0, help="MAX30100 SpO2, 0 = no finger")
ap.add_argument("--seconds", type=float, default=30, help="how much of the recording to send")
ap.add_argument("--url", default="http://127.0.0.1:5000/analyze")
ap.add_argument("--seg-off", default=None,
                help='electrode-off %% of each 10 s part, e.g. "0,100,0" (default: taken from the CSV)')
a = ap.parse_args()

df = pd.read_csv(a.csv, header=None).apply(pd.to_numeric, errors="coerce").dropna()
n = int(a.seconds * a.fs)
ecg = df.iloc[:n, -1].values
has_lead = df.shape[1] >= 2 and set(np.unique(df.iloc[:, 0].values)) <= {0, 1}
lead = df.iloc[:n, 0].values if has_lead else np.zeros(len(ecg))

n_seg = max(len(ecg) // int(round(10 * a.fs)), 1)
seg_len = len(ecg) // n_seg
if a.seg_off:
    seg_off = [float(x) for x in a.seg_off.split(",")]
else:
    seg_off = [100.0 * float(np.mean(lead[i * seg_len:(i + 1) * seg_len])) for i in range(n_seg)]
off = float(np.mean(seg_off))

payload = {"fs": a.fs, "hr": a.hr, "spo2": a.spo2, "leads_off_pct": off,
           "seg_off": seg_off, "ecg": [int(v) for v in ecg]}
req = urllib.request.Request(a.url, data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        print(json.dumps(json.loads(r.read()), indent=2))
except urllib.error.HTTPError as e:
    print("Server error:", e.code, e.read().decode())
except urllib.error.URLError as e:
    print("Could not reach the server:", e.reason)
