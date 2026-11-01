import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import skew, kurtosis

FS = 300
WIN_SEC = 10
MAX_WIN = 3
DATA_DIR = "data/cinc2017"


def bandpass(x, lo, hi, fs, order=3):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def detect_pt(x, fs):
    """Pan-Tompkins style R-peak detector. Returns peak indices."""
    f = bandpass(x, 5, 15, fs, order=2)
    sq = np.gradient(f) ** 2
    w = max(int(0.12 * fs), 3)
    mwi = np.convolve(sq, np.ones(w) / w, mode="same")
    thr = 0.3 * np.percentile(mwi, 98)
    cand, _ = find_peaks(mwi, height=thr, distance=int(0.25 * fs))
    xf = bandpass(x, 0.5, 40, fs)
    half = int(0.08 * fs)
    peaks = []
    for p in cand:
        lo, hi = max(0, p - half), min(len(xf), p + half)
        peaks.append(lo + int(np.argmax(np.abs(xf[lo:hi]))))
    out = []
    for p in sorted(set(peaks)):
        if out and p - out[-1] < int(0.2 * fs):
            if abs(xf[p]) > abs(xf[out[-1]]):
                out[-1] = p
        else:
            out.append(p)
    return np.array(out, dtype=int)


def detect_simple(x, fs):
    """Second, independent detector used to measure agreement (quality)."""
    xf = bandpass(x, 0.5, 40, fs)
    xf = (xf - xf.mean()) / (xf.std() + 1e-9)
    if abs(xf.min()) > abs(xf.max()):
        xf = -xf
    p, _ = find_peaks(xf, distance=int(0.25 * fs), prominence=1.0)
    return p


def agreement(a, b, fs, tol=0.05):
    if len(a) == 0 or len(b) == 0:
        return 0.0
    tol = int(tol * fs)
    m = sum(np.min(np.abs(b - p)) <= tol for p in a)
    return m / max(len(a), len(b))


def band_ratio(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return p[m].sum() / (p.sum() + 1e-12)


RR_KEYS = ["mean_hr", "sdnn", "rmssd", "pnn50", "rr_cv", "rr_range", "rr_mad",
           "sd1", "sd2", "sd_ratio", "rr_entropy", "tpr", "rr_outlier_frac",
           "rr_diff_signchg", "beat_corr_mean", "beat_corr_min", "r_amp_cv"]


def window_features(raw, fs=FS):
    raw = raw.astype(float)
    xf = bandpass(raw, 0.5, 40, fs)
    xz = (xf - xf.mean()) / (xf.std() + 1e-9)
    if abs(xz.min()) > abs(xz.max()):
        xz = -xz

    peaks = detect_pt(raw, fs)
    p2 = detect_simple(raw, fs)
    rr = np.diff(peaks) / fs * 1000.0

    feat = {"n_peaks": len(peaks), "n_peaks_alt": len(p2),
            "detector_agree": agreement(peaks, p2, fs)}
    feat.update({k: 0.0 for k in RR_KEYS})

    if len(rr) >= 3:
        d = np.diff(rr)
        feat["mean_hr"] = 60000.0 / rr.mean()
        feat["sdnn"] = rr.std()
        feat["rmssd"] = np.sqrt(np.mean(d ** 2))
        feat["pnn50"] = np.mean(np.abs(d) > 50)
        feat["rr_cv"] = rr.std() / rr.mean()
        feat["rr_range"] = rr.max() - rr.min()
        feat["rr_mad"] = np.median(np.abs(d)) / rr.mean()
        sd1 = np.std(d) / np.sqrt(2)
        sd2 = np.sqrt(max(2 * rr.std() ** 2 - 0.5 * np.std(d) ** 2, 0))
        feat["sd1"], feat["sd2"] = sd1, sd2
        feat["sd_ratio"] = sd1 / (sd2 + 1e-9)
        h, _ = np.histogram(rr, bins=8)
        pr = h[h > 0] / h.sum()
        feat["rr_entropy"] = float(-(pr * np.log(pr)).sum())
        if len(rr) >= 3:
            a, b, c = rr[:-2], rr[1:-1], rr[2:]
            feat["tpr"] = float(np.mean(((b > a) & (b > c)) | ((b < a) & (b < c))))
        med = np.median(rr)
        feat["rr_outlier_frac"] = float(np.mean(np.abs(rr - med) / med > 0.2))
        s = np.sign(d)
        feat["rr_diff_signchg"] = float(np.mean(s[1:] != s[:-1])) if len(s) > 1 else 0.0

        # beat-shape consistency
        h2 = int(0.12 * fs)
        beats = [xz[p - h2:p + h2] for p in peaks if p - h2 >= 0 and p + h2 <= len(xz)]
        if len(beats) >= 3:
            B = np.array(beats)
            B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-9)
            tmpl = np.median(B, axis=0)
            cors = np.array([np.corrcoef(b_, tmpl)[0, 1] for b_ in B])
            cors = np.nan_to_num(cors)
            feat["beat_corr_mean"] = cors.mean()
            feat["beat_corr_min"] = cors.min()
        amps = np.abs(xz[peaks])
        feat["r_amp_cv"] = amps.std() / (amps.mean() + 1e-9)

    f, p = welch(raw - raw.mean(), fs=fs, nperseg=min(1024, len(raw)))
    pn = p / (p.sum() + 1e-12)
    feat.update({
        "sig_std": xz.std(),
        "sig_skew": skew(xz),
        "sig_kurt": kurtosis(xz),
        "ptp_raw": np.ptp(raw),
        "flat_frac": np.mean(np.diff(raw) == 0),
        "sat_frac": np.mean(np.abs(raw - raw.mean()) >= 0.98 * np.abs(raw - raw.mean()).max()),
        "pow_low": band_ratio(f, p, 0, 0.5),
        "pow_qrs": band_ratio(f, p, 5, 15),
        "pow_mid": band_ratio(f, p, 0.5, 5),
        "pow_high": band_ratio(f, p, 40, 150),
        "spec_entropy": float(-(pn[pn > 0] * np.log(pn[pn > 0])).sum()),
    })
    return feat


if __name__ == "__main__":
    labels = pd.read_csv(os.path.join(DATA_DIR, "REFERENCE.csv"),
                         header=None, names=["record", "label"])
    labels["record"] = labels["record"].astype(str).str.strip().str.split("/").str[-1]
    labels["label"] = labels["label"].astype(str).str.strip()

    WIN = WIN_SEC * FS
    rows = []
    for i, (rec, lab) in enumerate(zip(labels["record"], labels["label"]), 1):
        path = os.path.join(DATA_DIR, rec + ".mat")
        if not os.path.exists(path):
            continue
        sig = sio.loadmat(path)["val"][0]
        if len(sig) < WIN:
            continue
        starts = list(range(0, len(sig) - WIN + 1, WIN))[:MAX_WIN]
        for w, s in enumerate(starts):
            try:
                feat = window_features(sig[s:s + WIN], FS)
            except Exception:
                continue
            feat.update({"record": rec, "window": w, "label": lab})
            rows.append(feat)
        if i % 500 == 0:
            print(f"{i}/{len(labels)}", flush=True)

    df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).fillna(0)
    os.makedirs("features", exist_ok=True)
    df.to_csv("features/features_cinc2017_v2.csv", index=False)
    print(df.shape)
    print(df["label"].value_counts())