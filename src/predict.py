r"""Predict the ECG screening result for a recording.

Examples (run from the repo folder, venv active):
  python src\predict.py --csv esp32_recordings\ecg1.csv --fs 250
  python src\predict.py --csv esp32_recordings\ecg1.csv --fs 250 --hr 72 --spo2 97
  python src\predict.py --cinc A00001 A00004 A00008 A00022
"""
import argparse
import json
import os
import sys
from fractions import Fraction

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import resample_poly
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features_v2 as fv
import decision as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_FS = 300
WIN = 10 * TARGET_FS
MAX_WINDOWS = 6
CLASSES = ["N", "A", "O", "~"]
NAMES = ["Normal", "AF", "Other", "Noisy"]
MIN_CONF = 0.50      # lowest averaged probability we accept
MIN_AGREE = 0.60     # share of windows that must agree with the final class
MESSAGES = {
    "?": "Unclear signal - please remeasure",
    "N": "Normal rhythm",
    "A": "Possible atrial fibrillation (AF)",
    "O": "Possible other abnormal rhythm",
    "~": "Poor signal quality - adjust electrodes and remeasure",
}


def load_model(version="v3"):
    model = XGBClassifier()
    model.load_model(os.path.join(ROOT, "models", f"xgb_{version}.json"))
    with open(os.path.join(ROOT, "models", f"feature_names_{version}.json")) as fh:
        cols = json.load(fh)
    return model, cols


def predict_signal(sig, fs, model, cols):
    sig = np.asarray(sig, dtype=float)
    if abs(fs - TARGET_FS) > 1e-6:
        r = Fraction(TARGET_FS / fs).limit_denominator(100)
        sig = resample_poly(sig, r.numerator, r.denominator)
    n_win = min(len(sig) // WIN, MAX_WINDOWS)
    if n_win < 1:
        raise ValueError("Need at least 10 seconds of ECG.")
    feats = [fv.window_features(sig[i * WIN:(i + 1) * WIN], TARGET_FS)
             for i in range(n_win)]
    X = pd.DataFrame(feats)[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    proba = model.predict_proba(X)
    return proba, proba.mean(axis=0)


def decide(proba, avg):
    """Return (class key, reason). '?' means the model is not sure enough."""
    k = int(avg.argmax())
    votes = np.argmax(proba, axis=1)
    agree = float(np.mean(votes == k))
    if avg[k] < MIN_CONF:
        return "?", f"top probability {avg[k]:.2f} is below {MIN_CONF:.2f}"
    if agree < MIN_AGREE:
        n_ok = int(round(agree * len(votes)))
        return "?", f"only {n_ok} of {len(votes)} windows agree"
    return CLASSES[k], ""


def show(proba, avg):
    for i, p in enumerate(proba, 1):
        print(f"  window {i}: {NAMES[int(p.argmax())]}")
    key, reason = decide(proba, avg)
    print(f"Result       : {MESSAGES[key]}")
    if reason:
        print(f"Reason       : {reason}")
    print("Probabilities: " + " | ".join(f"{n} {v:.2f}" for n, v in zip(NAMES, avg)))
    print("(Screening result only - not a medical diagnosis.)")
    return key


def read_csv_leads(path):
    """Return (ecg samples, % of samples with electrodes off)."""
    df = pd.read_csv(path, header=None).apply(pd.to_numeric, errors="coerce").dropna()
    ecg = df.iloc[:, -1].values
    off = 0.0
    if df.shape[1] >= 2 and set(np.unique(df.iloc[:, 0].values)) <= {0, 1}:
        off = 100.0 * float(np.mean(df.iloc[:, 0].values))
    return ecg, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="ECG CSV file (one sample per row, last column used)")
    ap.add_argument("--fs", type=float, help="sampling rate of the CSV in Hz")
    ap.add_argument("--cinc", nargs="+", help="CinC 2017 record names, e.g. A00001")
    ap.add_argument("--hr", type=float, help="heart rate from the MAX30100 (bpm), 0 = no finger")
    ap.add_argument("--spo2", type=float, help="SpO2 from the MAX30100 (%), 0 = no finger")
    ap.add_argument("--model", choices=["v2", "v3"], default="v3",
                    help="v3 (default) = trained without amplitude-dependent features")
    args = ap.parse_args()
    model, cols = load_model(args.model)

    if args.csv:
        if not args.fs:
            sys.exit("Please give the sampling rate, e.g. --fs 250")
        sig, off_pct = read_csv_leads(args.csv)
        print(f"Loaded {len(sig)} samples = {len(sig) / args.fs:.1f} s at {args.fs:g} Hz")
        key, ecg_hr = None, None
        if off_pct > D.LEADOFF_LIMIT:
            print(f"Electrodes were off {off_pct:.0f}% of the time - model not used.")
            print("Attach the electrodes and record again.")
        else:
            try:
                proba, avg = predict_signal(sig, args.fs, model, cols)
            except ValueError as err:
                sys.exit(f"Error: {err} (got {len(sig) / args.fs:.1f} s)")
            key = show(proba, avg)
            ecg_hr = D.ecg_heart_rate(sig, args.fs)
            if ecg_hr:
                print(f"Heart rate   : {ecg_hr:.0f} bpm (from the ECG)")
        if args.hr is not None or args.spo2 is not None:
            D.show_overall(key, ecg_hr, args.hr, args.spo2, off_pct)
    elif args.cinc:
        data_dir = os.path.join(ROOT, "data", "cinc2017")
        ref = pd.read_csv(os.path.join(data_dir, "REFERENCE.csv"), header=None,
                          names=["record", "label"])
        ref["record"] = ref["record"].astype(str).str.strip().str.split("/").str[-1]
        truth = dict(zip(ref["record"], ref["label"].astype(str).str.strip()))
        print("Note: these records were part of the training data, so this only")
        print("checks that the pipeline works. It is not an accuracy test.\n")
        for rec in args.cinc:
            sig = sio.loadmat(os.path.join(data_dir, rec + ".mat"))["val"][0]
            print(f"{rec}  (true label: {NAMES[CLASSES.index(truth[rec])]})")
            proba, avg = predict_signal(sig, 300, model, cols)
            show(proba, avg)
            print()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()