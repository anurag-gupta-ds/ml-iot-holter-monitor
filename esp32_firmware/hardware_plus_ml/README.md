\# Hardware + ML version



ESP32 sketch that adds ECG screening to the hardware-only monitor.



\- Every 30 s the ESP32 sends a 30 s ECG window (250 Hz) plus heart rate and SpO2 to the laptop server (src/server.py).

\- The server skips 10 s parts with electrodes off (at least 2 clean parts needed), classifies the ECG with the XGBoost model (models/xgb\_v3.json) and returns Normal, Caution, ALERT or Remeasure.

\- The result is shown on the LCD and in the ThingSpeak status text. Heart rate, SpO2, touch sensors and voice work as in the hardware-only version.



Setup: copy the sketch, fill in the Wi-Fi name, password and ThingSpeak Write API Key, set mlServerUrl to the IP printed by `python src\\server.py`, and upload.

Set ML\_ENABLED to 0 for the hardware-only behaviour.



Screening prototype trained on public data (CinC 2017) and tested on one subject. Not a medical device.

