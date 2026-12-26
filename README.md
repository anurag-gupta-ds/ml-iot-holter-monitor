# An IoT-Enabled Holter Monitoring System with Machine Learning for ECG Analysis

A low-cost, ESP32-based Holter-style monitor that records a single-lead **ECG**, **heart rate** and **SpO2**, lets a patient with limited mobility call for help with **four touch sensors and voice messages**, shows everything on an **LCD**, and publishes the data to **ThingSpeak**. The second version adds **ECG screening with machine learning** on a laptop.

> Student prototype for monitoring and demonstration. It is **not a medical device** and is not clinically validated.

**Team:** Anurag Gupta, Amey Wani, Parth Gurav (Dept. of Electronics and Telecommunication Engineering, Vishwakarma Institute of Technology, Pune). **Guide:** Dr. Shital Pawar.

<!-- Add a photo of the assembled prototype to images/prototype.jpg, then uncomment the next line:
![Prototype](images/prototype.jpg)
-->

## Versions

| Version | What it does | Code |
|---|---|---|
| **Hardware only** (tag `hardware-v1`) | ECG, HR, SpO2, touch sensors with voice, LCD, ThingSpeak. No ML. | [`esp32_firmware/hardware_only`](esp32_firmware/hardware_only) |
| **Hardware + ML** (tag `hardware-ml-v1`) | Everything above, plus a 30 s ECG window is sent every 30 s to a laptop that returns **Normal / Caution / ALERT / Remeasure** | [`esp32_firmware/hardware_plus_ml`](esp32_firmware/hardware_plus_ml), [`src/server.py`](src/server.py) |

## System overview

```mermaid
flowchart LR
  ECG["AD8232 ECG<br/>3 electrodes"] --> ESP
  OX["MAX30100<br/>HR and SpO2"] --> ESP
  T["4 x TTP223<br/>touch sensors"] --> ESP
  ESP["ESP32"] --> LCD["16x2 LCD"]
  ESP --> DF["DFPlayer Mini<br/>+ speaker"]
  ESP -->|"HTTP over Wi-Fi"| TS["ThingSpeak<br/>cloud dashboard"]
  ESP -->|"30 s ECG window<br/>(ML version)"| SRV["Laptop server<br/>XGBoost + decision rules"]
  SRV -->|"status"| ESP
```

### Circuit diagram

![Circuit diagram](images/circuit_diagram.jpg)

### Pin assignment

| Module | ESP32 pin |
|---|---|
| LCD (I2C 0x27) and MAX30100 | SDA GPIO21, SCL GPIO22 |
| AD8232 OUTPUT | GPIO34 (ADC1) |
| AD8232 LO+ / LO- | GPIO33 / GPIO32 |
| Touch sensors 1 to 4 | GPIO19, 18, 4, 2 |
| DFPlayer Mini | GPIO16 (receive), GPIO17 (transmit) |

### ThingSpeak fields

| Field | Content |
|---|---|
| 1 | Heart rate (0 if no finger) |
| 2 | SpO2 (0 if no finger) |
| 3 | ECG value (0 if electrodes off) |
| 4 | Lead status (0 connected, 1 off) |
| 5 to 8 | Touch sensors 1 to 4 (1 = pressed since the last upload) |
| Status text | `Playing File n`, or in the ML version `ML <status> ECG <state>` |

## How the firmware keeps the readings dependable

- **MAX30100:** readings are accepted only if heart rate is 30 to 220 bpm and SpO2 is 70 to 100 %; the display shows the median of the last 15 accepted readings, so a junk value (for example SpO2 112 %) or a motion blip never reaches the LCD or the cloud.
- **ECG quality, once per second:** `Attach ECG pads` (lead-off above 5 % of samples), `ECG noisy` (output stuck at 0 or 4095), `ECG weak` (flat) or `ECG OK`.
- **Network never blocks the sensors:** ECG sampling (250 Hz) and the cloud/ML upload run in tasks on core 0; the main loop on core 1 keeps updating the pulse oximeter, the touch sensors and the LCD.

## ML pipeline (Hardware + ML version)

1. The ESP32 sends a 30 s ECG window (7500 samples), heart rate, SpO2 and the electrode-off percentage of each 10 s part to the laptop.
2. The server skips parts with more than 5 % electrodes-off and needs at least 2 clean parts.
3. For each 10 s part it computes 28 features (RR-interval statistics, beat-shape consistency, signal-quality measures) and runs an **XGBoost** classifier: **Normal, AF, Other rhythm, Noisy**.
4. A result is accepted only if the top probability is at least 0.50 and at least 60 % of the parts agree; otherwise it returns *Unclear*.
5. The **decision layer** combines the ECG result with the MAX30100 values:

| Order | Status | When |
|---|---|---|
| 1 | **Remeasure** | electrodes off, ECG noisy or unclear, no finger, MAX30100 values out of range, or ECG and MAX30100 heart rates differ by more than 15 bpm |
| 2 | **Alert** | ECG says AF, or SpO2 below 90 % |
| 3 | **Caution** | ECG says Other rhythm, SpO2 90 to 94 %, or heart rate below 50 or above 100 bpm |
| 4 | **Normal** | everything else |

The thresholds are common adult resting reference ranges, adjustable and not clinically validated.

## Results

### ML model on public data

Trained on the **PhysioNet/CinC Challenge 2017** single-lead ECG set (8,528 recordings, 300 Hz; classes Normal, AF, Other, Noisy), 10 s windows, 5-fold cross-validation with **no recording in both the training and test part** (the dataset has no patient IDs, so the split is by recording, not by patient).

XGBoost v3 (the deployed model), out-of-fold results over 23,985 windows:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Normal | 0.842 | 0.820 | 0.831 |
| AF | 0.599 | 0.784 | 0.679 |
| Other | 0.664 | 0.527 | 0.588 |
| Noisy | 0.252 | 0.750 | 0.377 |
| **Macro average** | 0.589 | 0.720 | **0.619** |

Accuracy 0.731. A Random Forest baseline reached macro F1 0.640 (accuracy 0.760). The challenge winners reported roughly 0.83, so this is a modest model. The *Noisy* class has many false alarms (precision 0.25), which is why the server asks for a remeasurement instead of guessing when the signal is unclear. Amplitude-dependent features were removed (v3) so the model does not depend on the ADC scale of a particular board; this cost about 0.01 macro F1.

![XGBoost confusion matrix](results/confusion_v3_xgboost.png)
![Feature importance](results/feature_importance_v3.png)

### On our own hardware (one subject at rest, no clinical reference)

| Test | Result |
|---|---|
| MAX30100 | HR 60 to 69 bpm, SpO2 96 to 97 %; `No Finger` shown when the finger is lifted |
| Touch sensors and voice | All four detected; each played its own message and showed it on the LCD |
| ThingSpeak | 23 consecutive uploads (entries 267 to 289) accepted, 16 s apart |
| ECG recordings replayed through the server | 9 of 9 resting / mild-movement recordings gave **Normal**; heavy shaking gave **Unclear**; a recording with the electrodes mostly off was refused |
| Live ML sketch on the ESP32 | ECG sampled at 250.0 Hz; windows sent every 30 s and answered in under 0.7 s; a window with only one clean part gave Remeasure; a window with all parts clean was classified as noisy (Remeasure) |
| Still to show live | a window classified **Normal** on the board with fresh electrodes |

![ECG recorded with the AD8232 and ESP32](images/ecg_recording.png)

*A 10 s ECG recorded from the AD8232 through the ESP32 ADC at 250 Hz (subject at rest). Top: raw ADC counts. Bottom: band-pass filtered 0.5 to 40 Hz offline with R-peaks marked (12 beats, about 71 bpm).*

![ThingSpeak dashboard](images/thingspeak_dashboard.png)

*ThingSpeak channel during a bench test. Fields 3 and 4 read 0 and 1 because the electrodes were detached while this was captured.*

## Repository structure

```
esp32_firmware/
  hardware_only/        sketch without ML (17 Nov version)
  hardware_plus_ml/     sketch with ML status (8 Dec version)
src/
  server.py             laptop server: POST /analyze, GET /health
  predict.py            classify a recording from the command line
  decision.py           Normal / Caution / ALERT / Remeasure rules
  features_v2.py        28 ECG features from a 10 s window
  train_v3.py           train and evaluate the model (5-fold, split by recording)
  record_ecg.py, plot_ecg.py, send_test.py, evaluate_esp32.py   test tools
  download_cinc2017.py  download the public training data
models/                 xgb_v3.json (deployed), feature_names_v3.json, earlier v2 files
esp32_recordings/       our own ECG recordings (CSV)
features/               extracted features of the public data
results/                confusion matrices, metrics, plots
notebooks/              data exploration
images/                 figures used in this README
```

## How to run

**Laptop (Windows)**

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src\server.py          # prints the address the ESP32 must use
```

**ESP32**

1. Open `esp32_firmware/hardware_plus_ml/holter_final_v2/holter_final_v2.ino` in the Arduino IDE (board: ESP32 Dev Module).
2. Install the libraries: LiquidCrystal_I2C, MAX30100 (oxullo), DFRobotDFPlayerMini, EspSoftwareSerial.
3. Fill in your Wi-Fi name, Wi-Fi password and ThingSpeak Write API Key, and set `mlServerUrl` to the address printed by `server.py`.
4. Put `001.mp3` to `004.mp3` on the DFPlayer's SD card and upload.
5. Set `ML_ENABLED` to `0` to run as the hardware-only version.

**Test the server without the board**

```bash
python src\send_test.py esp32_recordings\ecg_rest3.csv --hr 75 --spo2 97
python src\send_test.py esp32_recordings\ecg_rest3.csv --hr 75 --spo2 97 --seg-off 0,100,0
```

**Retrain (optional):** download the data with `python src\download_cinc2017.py`, then run `python src\features_v2.py` and `python src\train_v3.py`.

## Limitations

- One subject at rest and no clinical reference: the results show that the prototype works, not that it is accurate.
- The model is trained on public fingertip-device ECGs, not on this hardware; the split is by recording, not by patient.
- Noise and electrode contact limit the ECG: used electrodes lose contact and the model then reports *Noisy* or the server refuses the window. Fresh gelled electrodes on clean, dry skin are needed.
- The MAX30100 heart rate and SpO2 are indicative only.
- The ML version needs the laptop on the same Wi-Fi, and its address changes when the network changes.
- Only one ECG sample per upload reaches ThingSpeak, so the cloud chart shows signal presence, not the waveform.

## Data and references

- PhysioNet/Computing in Cardiology Challenge 2017 (AF classification from a short single-lead ECG): https://moody-challenge.physionet.org/2017
- N. J. Holter, "New method for heart studies," *Science*, vol. 134, 1961.
- S. M. R. Islam et al., "The Internet of Things for health care: A comprehensive survey," *IEEE Access*, vol. 3, 2015.
