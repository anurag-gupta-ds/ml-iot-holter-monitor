r"""Check an ECG recording: plot it with detected beats and print quality checks.

Usage (repo folder, venv active):
  python src\plot_ecg.py esp32_recordings\ecg_rest1.csv 250
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features_v2 as fv


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    path, fs = sys.argv[1], float(sys.argv[2])

    df = pd.read_csv(path, header=None).apply(pd.to_numeric, errors="coerce").dropna()
    ecg = df.iloc[:, -1].values.astype(float)
    lead = df.iloc[:, 0].values if df.shape[1] >= 2 else np.zeros(len(ecg))
    dur = len(ecg) / fs

    off_pct = 100 * np.mean(lead)
    sat_pct = 100 * np.mean((ecg <= 5) | (ecg >= 4090))
    print(f"File           : {path}")
    print(f"Samples / time : {len(ecg)} samples = {dur:.1f} s at {fs:g} Hz")
    print(f"Electrodes off : {off_pct:.1f}%")
    print(f"Saturated      : {sat_pct:.1f}%  (readings stuck at 0 or 4095)")
    print(f"Mean ADC value : {ecg.mean():.0f}   (typical for a good signal: about 1000-3000)")

    xf = fv.bandpass(ecg, 0.5, 40, fs)
    peaks = fv.detect_pt(ecg, fs)
    hr = None
    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs
        hr = 60 / rr.mean()
        print(f"Beats detected : {len(peaks)}  ->  heart rate {hr:.0f} bpm "
              f"(RR variation {100 * rr.std() / rr.mean():.0f}%)")
    else:
        print("Beats detected : fewer than 3")

    problems = []
    if off_pct > 5:
        problems.append("electrodes were off for part of the recording")
    if sat_pct > 1:
        problems.append("signal is saturating (check contact, keep hands off the board)")
    if hr is None:
        problems.append("no clear heartbeats found")
    elif not 40 <= hr <= 150:
        problems.append(f"heart rate {hr:.0f} bpm is outside 40-150 (likely noise or missed beats)")
    print()
    if problems:
        print("RESULT: NOT USABLE YET")
        for p in problems:
            print("  - " + p)
    else:
        print("RESULT: looks like a usable ECG. Check the plot: one spike per heartbeat.")

    # plot 10 s (skip the first second)
    a, b = int(1 * fs), int(min(11 * fs, len(xf)))
    t = np.arange(a, b) / fs
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(t, ecg[a:b], lw=0.8)
    ax[0].set_title("Raw ADC values")
    ax[1].plot(t, xf[a:b], lw=0.8)
    pk = peaks[(peaks >= a) & (peaks < b)]
    ax[1].plot(pk / fs, xf[pk], "rv", label="detected beat")
    ax[1].set_title("Filtered 0.5-40 Hz with detected beats")
    ax[1].set_xlabel("seconds")
    ax[1].legend()
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    out = os.path.join("results", os.path.splitext(os.path.basename(path))[0] + "_check.png")
    plt.savefig(out, dpi=120)
    print(f"Plot saved to {out}")
    plt.show()


if __name__ == "__main__":
    main()