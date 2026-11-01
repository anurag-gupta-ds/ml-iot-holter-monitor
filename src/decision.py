r"""Overall screening status from the ECG result, heart rate and SpO2.

Rules (first match wins). These are common adult resting reference ranges,
adjustable and NOT clinically validated for this device:

  1. Remeasure : electrodes off, ECG unclear/noisy, no finger on the MAX30100,
                 no beats found in the ECG, or ECG vs MAX30100 heart rate differ > 15 bpm
  2. Alert     : ECG says AF, or SpO2 < 90 %
  3. Caution   : ECG says Other rhythm, SpO2 90-94 %, or heart rate < 50 or > 100 bpm
  4. Normal    : everything else (ECG Normal, SpO2 >= 95 %, heart rate 50-100 bpm)
"""
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

import features_v2 as fv

LEADOFF_LIMIT = 5.0      # % of samples with electrodes off
HR_MISMATCH = 15         # bpm difference allowed between ECG and MAX30100
SPO2_ALERT = 90
SPO2_CAUTION = 95
HR_LOW, HR_HIGH = 50, 100

ECG_NAMES = {"N": "Normal rhythm", "A": "Possible AF", "O": "Possible other abnormal rhythm",
             "~": "Poor signal quality", "?": "Unclear signal", None: "not assessed"}


def ecg_heart_rate(sig, fs):
    """Median heart rate (bpm) from the ECG, or None if no clear beats were found."""
    sig = np.asarray(sig, dtype=float)
    if abs(fs - 300) > 1e-6:
        r = Fraction(300 / fs).limit_denominator(100)
        sig = resample_poly(sig, r.numerator, r.denominator)
    win = 10 * 300
    hrs = []
    for i in range(min(len(sig) // win, 6)):
        pk = fv.detect_pt(sig[i * win:(i + 1) * win], 300)
        if len(pk) >= 3:
            hrs.append(60.0 * 300 / np.mean(np.diff(pk)))
    return float(np.median(hrs)) if hrs else None


def overall_status(ecg_key, ecg_hr, hr, spo2, leads_off_pct=0.0):
    """Return (status, [reasons]). hr / spo2 come from the MAX30100 (None or 0 = no finger)."""
    finger = bool(hr) and hr > 0 and bool(spo2) and spo2 > 0

    # 1. Remeasure
    why = []
    if leads_off_pct > LEADOFF_LIMIT:
        why.append(f"ECG electrodes were off {leads_off_pct:.0f}% of the time")
    elif ecg_key in ("~", "?"):
        why.append("ECG signal is noisy or unclear")
    elif ecg_hr is None:
        why.append("no clear heartbeats found in the ECG")
    if not finger:
        why.append("no finger detected on the MAX30100")
    if why:
        return "Remeasure", why
    if abs(ecg_hr - hr) > HR_MISMATCH:
        return "Remeasure", [f"ECG heart rate ({ecg_hr:.0f}) and MAX30100 heart rate ({hr:.0f}) "
                             f"differ by more than {HR_MISMATCH} bpm"]

    # 2. Alert
    why = []
    if ecg_key == "A":
        why.append("ECG shows a possible atrial fibrillation pattern")
    if spo2 < SPO2_ALERT:
        why.append(f"SpO2 {spo2:.0f}% is below {SPO2_ALERT}%")
    if why:
        return "Alert", why

    # 3. Caution (heart rate used = ECG heart rate, cross-checked above)
    why = []
    if ecg_key == "O":
        why.append("ECG shows a possible abnormal rhythm")
    if spo2 < SPO2_CAUTION:
        why.append(f"SpO2 {spo2:.0f}% is below {SPO2_CAUTION}%")
    if ecg_hr < HR_LOW:
        why.append(f"heart rate {ecg_hr:.0f} bpm is below {HR_LOW}")
    if ecg_hr > HR_HIGH:
        why.append(f"heart rate {ecg_hr:.0f} bpm is above {HR_HIGH}")
    if why:
        return "Caution", why

    return "Normal", ["ECG normal, SpO2 and heart rate within the reference ranges"]


def show_overall(ecg_key, ecg_hr, hr, spo2, leads_off_pct=0.0):
    status, why = overall_status(ecg_key, ecg_hr, hr, spo2, leads_off_pct)
    print()
    print(f"Overall status : {status.upper()}")
    print(f"  ECG          : {ECG_NAMES.get(ecg_key, ecg_key)}")
    ecg_txt = f"{ecg_hr:.0f} bpm (ECG)" if ecg_hr else "n/a (ECG)"
    mx_txt = f"{hr:.0f} bpm (MAX30100)" if hr else "n/a (MAX30100)"
    print(f"  Heart rate   : {ecg_txt}, {mx_txt}")
    print(f"  SpO2         : {f'{spo2:.0f} %' if spo2 else 'n/a'}")
    for w in why:
        print(f"  Why          : {w}")
    print("  (Screening status only - not a medical diagnosis.)")
    return status