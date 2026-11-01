r"""Run the model on every ECG recording in esp32_recordings and save a results table.

Usage (repo folder, venv active):
  python src\evaluate_esp32.py
  python src\evaluate_esp32.py --fs 250 --model v3
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict as P

LEADOFF_LIMIT = 5.0      # % of samples with electrodes off


def condition(name):
    n = name.lower()
    if "_off" in n:
        return "Leads off"
    if "rest" in n or "check" in n:
        return "Rest"
    if "move" in n:
        return "Movement"
    if "noise" in n:
        return "Noise test"
    return "Other"


SHORT = {"N": "Normal", "A": "AF", "O": "Other", "~": "Noisy", "?": "Unclear"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(P.ROOT, "esp32_recordings"))
    ap.add_argument("--fs", type=float, default=250)
    ap.add_argument("--model", choices=["v2", "v3"], default="v3")
    args = ap.parse_args()
    model, cols = P.load_model(args.model)

    rows = []
    for path in sorted(glob.glob(os.path.join(args.dir, "*.csv"))):
        name = os.path.basename(path)
        df = pd.read_csv(path, header=None).apply(pd.to_numeric, errors="coerce").dropna()
        ecg = df.iloc[:, -1].values
        lead = np.zeros(len(ecg))
        if df.shape[1] >= 2 and set(np.unique(df.iloc[:, 0].values)) <= {0, 1}:
            lead = df.iloc[:, 0].values
        off = 100.0 * float(np.mean(lead))
        row = {"file": name, "condition": condition(name),
               "seconds": round(len(ecg) / args.fs, 1), "leads_off_pct": round(off, 1),
               "windows": "", "win_N_AF_O_Noisy": "", "p_normal": "", "p_af": "",
               "p_other": "", "p_noisy": "", "result": "", "reason": ""}
        if off > LEADOFF_LIMIT:
            row["result"] = "Leads off"
            row["reason"] = f"electrodes off {off:.0f}% of the time, model not used"
        else:
            try:
                proba, avg = P.predict_signal(ecg, args.fs, model, cols)
            except ValueError as err:
                row["result"] = "Too short"
                row["reason"] = str(err)
                rows.append(row)
                continue
            votes = np.argmax(proba, axis=1)
            key, reason = P.decide(proba, avg)
            row["windows"] = len(votes)
            row["win_N_AF_O_Noisy"] = "/".join(str(int((votes == i).sum())) for i in range(4))
            row["p_normal"], row["p_af"], row["p_other"], row["p_noisy"] = [round(float(v), 2) for v in avg]
            row["result"] = SHORT[key]
            row["reason"] = reason
        rows.append(row)

    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(P.ROOT, "results"), exist_ok=True)
    out_path = os.path.join(P.ROOT, "results", "esp32_results.csv")
    out.to_csv(out_path, index=False)

    show = out[["file", "condition", "windows", "win_N_AF_O_Noisy", "p_normal", "result"]]
    print(show.to_string(index=False))

    print("\nFinal result per condition:")
    print(pd.crosstab(out["condition"], out["result"]).to_string())

    ok = out[(out["condition"].isin(["Rest", "Movement"])) & (out["windows"] != "")]
    if len(ok):
        tot = int(ok["windows"].astype(int).sum())
        normal = sum(int(s.split("/")[0]) for s in ok["win_N_AF_O_Noisy"])
        files_n = int((ok["result"] == "Normal").sum())
        print(f"\nRest + movement files : {files_n} of {len(ok)} gave a final result of Normal")
        print(f"Rest + movement windows: {normal} of {tot} Normal "
              f"({100 * normal / tot:.0f}%), {tot - normal} non-Normal")
    print("\nNo clinical labels exist for these recordings, so this is a feasibility")
    print("check on the prototype hardware, not an accuracy measurement.")
    print(f"Table saved to {out_path}")


if __name__ == "__main__":
    main()