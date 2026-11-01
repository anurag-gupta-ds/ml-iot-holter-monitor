r"""Record ECG lines printed by the ESP32 ("leadOff,ecg") and save them as CSV.

Usage (close the Arduino Serial Monitor first):
  python src\record_ecg.py COM5 30 esp32_recordings\ecg1.csv
    COM5   = the ESP32 port shown in Arduino IDE
    30     = seconds to record
    last   = output CSV file (columns: leadOff, ecg)
"""
import os
import sys
import time

import numpy as np
import serial


def parse(line):
    parts = line.split(",")
    if len(parts) == 2 and parts[0] in ("0", "1") and parts[1].isdigit():
        return int(parts[0]), int(parts[1])
    return None


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    port, seconds, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]

    ser = serial.Serial(port, 115200, timeout=1)
    time.sleep(2)                       # ESP32 restarts when the port opens
    ser.reset_input_buffer()
    print(f"Recording {seconds:g} s from {port} ... keep still, electrodes on.")

    leads, vals, t0, started = [], [], None, time.time()
    while True:
        item = parse(ser.readline().decode(errors="ignore").strip())
        if item:
            if t0 is None:
                t0 = time.time()
            leads.append(item[0])
            vals.append(item[1])
            if time.time() - t0 >= seconds:
                break
        elif t0 is None and time.time() - started > 15:
            sys.exit("No data received. Check the port, and that the recorder sketch is uploaded.")
    ser.close()

    dur = time.time() - t0
    fs = len(vals) / dur
    off_pct = 100.0 * np.mean(leads)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savetxt(out, np.column_stack([leads, vals]), fmt="%d", delimiter=",")
    print(f"Saved {len(vals)} samples in {dur:.1f} s to {out}")
    print(f"Measured sampling rate: {fs:.1f} Hz")
    print(f"Electrodes off: {off_pct:.1f}% of the recording")
    if off_pct > 5:
        print("WARNING: electrodes were off for part of this recording.")
        print("Attach the electrodes and record again. Do not trust a result from this file.")
    else:
        print(f"Next: python src\\predict.py --csv {out} --fs {fs:.0f}")


if __name__ == "__main__":
    main()