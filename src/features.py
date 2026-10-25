import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import skew, kurtosis

FS = 300
WIN = 10 * FS
MAX_WIN = 3          # max windows per record
DATA_DIR = "data/cinc2017"

def bandpass(x, lo=0.5, hi=40):
    b, a = butter(3, [lo / (FS / 2), hi / (FS / 2)], btype="band")
    return filtfilt(b, a, x)

def band_ratio(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return p[m].sum() / (p.sum() + 1e-12)

def window_features(raw):
    raw = raw.astype(float)
    xf = bandpass(raw)
    xf = (xf - xf.mean()) / (xf.std() + 1e-9)
    if abs(xf.min()) > abs(xf.max()):
        xf = -xf

    peaks, _ = find_peaks(xf, distance=int(0.25 * FS), prominence=1.0)
    rr = np.diff(peaks) / FS * 1000   # ms

    feat = {"n_peaks": len(peaks)}
    if len(rr) >= 3:
        d = np.diff(rr)
        feat.update({
            "mean_hr": 60000 / rr.mean(),
            "sdnn": rr.std(),
            "rmssd": np.sqrt(np.mean(d ** 2)),
            "pnn50": np.mean(np.abs(d) > 50),
            "rr_cv": rr.std() / rr.mean(),
            "rr_range": rr.max() - rr.min(),
            "rr_mad": np.median(np.abs(d)),
        })
    else:
        feat.update({k: 0 for k in
                     ["mean_hr", "sdnn", "rmssd", "pnn50", "rr_cv", "rr_range", "rr_mad"]})

    f, p = welch(raw - raw.mean(), fs=FS, nperseg=1024)
    feat.update({
        "sig_std": xf.std(),
        "sig_skew": skew(xf),
        "sig_kurt": kurtosis(xf),
        "ptp_raw": np.ptp(raw),
        "flat_frac": np.mean(np.diff(raw) == 0),
        "pow_low": band_ratio(f, p, 0, 0.5),
        "pow_qrs": band_ratio(f, p, 5, 15),
        "pow_high": band_ratio(f, p, 40, 150),
    })
    return feat

labels = pd.read_csv(os.path.join(DATA_DIR, "REFERENCE.csv"),
                     header=None, names=["record", "label"])
labels["record"] = labels["record"].astype(str).str.strip().str.split("/").str[-1]
labels["label"] = labels["label"].astype(str).str.strip()

rows = []
for i, (rec, lab) in enumerate(zip(labels["record"], labels["label"]), 1):
    path = os.path.join(DATA_DIR, rec + ".mat")
    if not os.path.exists(path):
        continue
    sig = sio.loadmat(path)["val"][0]
    starts = list(range(0, len(sig) - WIN + 1, WIN))[:MAX_WIN] or [0]
    for w, s in enumerate(starts):
        try:
            feat = window_features(sig[s:s + WIN])
        except Exception:
            continue
        feat.update({"record": rec, "window": w, "label": lab})
        rows.append(feat)
    if i % 1000 == 0:
        print(f"{i}/{len(labels)}")

df = pd.DataFrame(rows)
os.makedirs("features", exist_ok=True)
df.to_csv("features/features_cinc2017.csv", index=False)
print(df.shape)
print(df["label"].value_counts())