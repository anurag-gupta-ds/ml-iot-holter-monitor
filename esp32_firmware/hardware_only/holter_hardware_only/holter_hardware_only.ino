#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include "MAX30100_PulseOximeter.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <DFRobotDFPlayerMini.h>
#include <SoftwareSerial.h>

// =====================================================================
//  Health monitor - HARDWARE ONLY (no ML)
//  MAX30100 (HR, SpO2) + AD8232 (ECG) + 4 touch sensors + DFPlayer voice
//  + LCD + ThingSpeak
// =====================================================================

// ===== I2C Pins =====
#define SDA_PIN 21
#define SCL_PIN 22

// ===== ECG Pins =====
#define ECG_PIN   34
#define LO_PLUS   33
#define LO_MINUS  32

// ===== Touch sensor (button) Pins =====
#define BUTTON_1 19
#define BUTTON_2 18
#define BUTTON_3 4
#define BUTTON_4 2

// ===== DFPlayer Mini Serial =====
#define MP3_RX_PIN 16  // ESP32 RX2 pin (connected to MP3 TX)
#define MP3_TX_PIN 17  // ESP32 TX2 pin (connected to MP3 RX)

// ===== Settings you may change =====
#define IR_LED_CURRENT MAX30100_LED_CURR_7_6MA   // if the heart rate stays 0, try MAX30100_LED_CURR_50MA
#define TS_INTERVAL_MS 16000UL                   // ThingSpeak accepts one update per 15 s
#define TS_ECG_FIELD   0                         // 0 = latest ECG sample, 1 = ECG amplitude (peak-to-peak) of the last second
#define AUDIO_MSG_MS   10000UL                   // how long the LCD shows "Playing File n"
#define BUTTON_DEBOUNCE_MS 400UL

// ===== MAX30100 value limits =====
#define HR_MIN    30
#define HR_MAX    220
#define SPO2_MIN  70
#define SPO2_MAX  100
#define VITALS_N  15
#define VITALS_MIN_READINGS 3

// ===== Wi-Fi and ThingSpeak =====
const char* ssid = "YOUR_WIFI_NAME";
const char* password = "YOUR_WIFI_PASSWORD";
const char* thingSpeakApiKey = "YOUR_THINGSPEAK_WRITE_KEY";   // <-- paste your 16-character Write API Key
const char* server = "api.thingspeak.com";

LiquidCrystal_I2C lcd(0x27, 16, 2);   // LCD I2C Address 0x27
SoftwareSerial mp3Serial(MP3_RX_PIN, MP3_TX_PIN); // RX, TX
DFRobotDFPlayerMini mp3;
PulseOximeter pox;

// ---------- shared state ----------
volatile float curHr = 0;             // filtered MAX30100 values (0 = no finger)
volatile float curSpo2 = 0;
volatile uint32_t lastBeatMs = 0;

volatile int ecgLatest = 0;           // latest AD8232 sample (0-4095)
volatile int ecgTsValue = 0;          // value sent to ThingSpeak field 3
volatile int ecgStateCode = 0;        // index into the ECG state names
volatile bool leadOff = true;
volatile int ecgPeakToPeak = 0;

volatile int playingFile = 0;         // file shown on the LCD / ThingSpeak status (0 = none)
uint32_t audioMsgUntil = 0;
volatile bool btnLatch[4] = {false, false, false, false};   // pressed since the last upload

volatile int tsState = 0;             // 0 waiting, 1 last upload OK, 2 last upload failed

const int BUTTON_PINS[4] = {BUTTON_1, BUTTON_2, BUTTON_3, BUTTON_4};
bool buttonDown[4] = {false, false, false, false};
uint32_t lastPressMs = 0;
uint32_t lastRead = 0;

const char* ECG_LCD_NAMES[] = {"ECG starting", "Attach ECG pads", "ECG noisy", "ECG weak", "ECG OK"};
const char* ECG_URL_NAMES[] = {"ECG+starting", "Leads+off", "ECG+noisy", "ECG+weak", "ECG+OK"};

// ===== Beat Detect Callback =====
void onBeatDetected() {
  lastBeatMs = millis();
}

// ===== Connect to WiFi =====
void connectToWiFi() {
  Serial.print("Connecting to WiFi");
  lcd.clear();
  lcd.print("WiFi Connecting");

  WiFi.begin(ssid, password);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 20) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi connected");
    Serial.print("IP Address: ");
    Serial.println(WiFi.localIP());
    lcd.clear();
    lcd.print("WiFi Connected");
    delay(1000);
  } else {
    Serial.println("\nWiFi connection failed (will keep trying in the background)");
    lcd.clear();
    lcd.print("WiFi Failed");
    delay(1000);
  }
}

// =====================================================================
//  MAX30100: keep only plausible readings, report the median of the last 15
// =====================================================================
float hrHist[VITALS_N];
float spo2Hist[VITALS_N];
int vitCount = 0;
int vitPos = 0;
uint32_t lastValidMs = 0;

float medianOf(float *src, int n) {
  float tmp[VITALS_N];
  for (int i = 0; i < n; i++) tmp[i] = src[i];
  for (int i = 1; i < n; i++) {            // insertion sort
    float key = tmp[i];
    int j = i - 1;
    while (j >= 0 && tmp[j] > key) { tmp[j + 1] = tmp[j]; j--; }
    tmp[j + 1] = key;
  }
  return (n % 2) ? tmp[n / 2] : (tmp[n / 2 - 1] + tmp[n / 2]) / 2.0;
}

void updateVitals(float hr, float spo2) {
  uint32_t now = millis();
  bool plausible = hr >= HR_MIN && hr <= HR_MAX && spo2 >= SPO2_MIN && spo2 <= SPO2_MAX;
  if (plausible && now - lastBeatMs <= 5000) {
    hrHist[vitPos] = hr;
    spo2Hist[vitPos] = spo2;
    vitPos = (vitPos + 1) % VITALS_N;
    if (vitCount < VITALS_N) vitCount++;
    lastValidMs = now;
  }
  if (now - lastBeatMs > 5000 || now - lastValidMs > 5000) {   // finger removed, or only junk readings
    vitCount = 0;
    vitPos = 0;
  }
  if (vitCount >= VITALS_MIN_READINGS) {
    curHr = medianOf(hrHist, vitCount);
    curSpo2 = medianOf(spo2Hist, vitCount);
  } else {
    curHr = 0;
    curSpo2 = 0;
  }
}

// =====================================================================
//  AD8232 ECG: sample ~250 times per second, judge the signal once per second
// =====================================================================
uint32_t lastEcgUs = 0;
int ecgMin = 4095, ecgMax = 0, ecgN = 0, ecgSat = 0, ecgOffN = 0;

void sampleEcg() {
  uint32_t nowUs = micros();
  if (nowUs - lastEcgUs < 4000) return;
  lastEcgUs = nowUs;
  int v = analogRead(ECG_PIN);
  ecgLatest = v;
  ecgN++;
  if (v < ecgMin) ecgMin = v;
  if (v > ecgMax) ecgMax = v;
  if (v <= 5 || v >= 4090) ecgSat++;                          // amplifier output stuck at a limit
  if (digitalRead(LO_PLUS) || digitalRead(LO_MINUS)) ecgOffN++;
}

// 0 starting, 1 electrodes off, 2 noisy (stuck at 0 / 4095), 3 weak (flat), 4 OK
void evaluateEcg() {
  if (ecgN < 20) {
    ecgStateCode = 0;
    ecgTsValue = 0;
    leadOff = true;
  } else {
    bool off = ecgOffN * 20 > ecgN;                // electrodes off for more than 5 % of the last second
    int pp = ecgMax - ecgMin;
    ecgPeakToPeak = pp;
    leadOff = off;
    if (off)                      ecgStateCode = 1;
    else if (ecgSat * 10 > ecgN)  ecgStateCode = 2;
    else if (pp < 250)            ecgStateCode = 3;
    else                          ecgStateCode = 4;
    if (off) ecgTsValue = 0;                       // no electrodes = no ECG value
    else if (TS_ECG_FIELD == 1) ecgTsValue = pp;
    else ecgTsValue = ecgLatest;
  }
  ecgMin = 4095; ecgMax = 0; ecgN = 0; ecgSat = 0; ecgOffN = 0;
}

// =====================================================================
//  Touch sensors + voice messages
// =====================================================================
void playMessage(int n) {
  Serial.printf("Button %d pressed - playing file %d\n", n, n);
  mp3.play(n);                                     // a new press interrupts a message that is still playing
  playingFile = n;
  audioMsgUntil = millis() + AUDIO_MSG_MS;
  btnLatch[n - 1] = true;                          // reported to ThingSpeak at the next upload
}

void checkButtons() {
  for (int i = 0; i < 4; i++) {
    int s = digitalRead(BUTTON_PINS[i]);
    if (s == HIGH && !buttonDown[i]) {
      buttonDown[i] = true;
      if (millis() - lastPressMs > BUTTON_DEBOUNCE_MS) {
        lastPressMs = millis();
        playMessage(i + 1);
      }
    } else if (s == LOW && buttonDown[i]) {
      buttonDown[i] = false;
    }
  }
}

void setupMP3Player() {
  Serial.println("Initializing MP3 Player...");

  mp3Serial.begin(9600);
  delay(100);

  if (!mp3.begin(mp3Serial)) {
    Serial.println("MP3 Player initialization failed!");
    Serial.println("1. Check connections (RX->TX, TX->RX)");
    Serial.println("2. Check SD card has MP3 files");
    Serial.println("3. Check file naming (001.mp3, 002.mp3, 003.mp3, 004.mp3)");
    lcd.clear();
    lcd.print("MP3 Init Failed!");
    delay(2000);
    return;
  }

  mp3.volume(20);  // Set volume (0-30)
  mp3.EQ(DFPLAYER_EQ_NORMAL);
  mp3.outputDevice(DFPLAYER_DEVICE_SD);

  Serial.println("MP3 Player Ready (volume 20)");
  Serial.println("Touch 1 -> 001.mp3, Touch 2 -> 002.mp3, Touch 3 -> 003.mp3, Touch 4 -> 004.mp3");
}

// =====================================================================
//  ThingSpeak (runs in its own task on core 0, so the sensors are never held up)
// =====================================================================
void uploadToThingSpeak() {
  float hr = curHr;
  float spo2 = curSpo2;
  int ecgVal = ecgTsValue;
  int leadState = leadOff ? 1 : 0;

  bool latched[4];
  int b[4];
  for (int i = 0; i < 4; i++) {
    latched[i] = btnLatch[i];
    b[i] = (latched[i] || digitalRead(BUTTON_PINS[i]) == HIGH) ? 1 : 0;
  }

  String url = "http://" + String(server) + "/update";
  url += "?api_key=" + String(thingSpeakApiKey);
  url += "&field1=" + String(hr, 1);          // Heart Rate
  url += "&field2=" + String(spo2, 1);        // SpO2
  url += "&field3=" + String(ecgVal);         // ECG value
  url += "&field4=" + String(leadState);      // Lead state (0 = connected, 1 = leads off)
  url += "&field5=" + String(b[0]);           // Touch sensor 1
  url += "&field6=" + String(b[1]);           // Touch sensor 2
  url += "&field7=" + String(b[2]);           // Touch sensor 3
  url += "&field8=" + String(b[3]);           // Touch sensor 4
  int pf = playingFile;
  if (pf > 0) url += "&status=Playing+File+" + String(pf);
  else        url += "&status=" + String(ECG_URL_NAMES[ecgStateCode]);

  HTTPClient http;
  http.setConnectTimeout(4000);
  http.setTimeout(6000);
  bool ok = false;
  if (http.begin(url)) {
    int code = http.GET();
    if (code == 200) {
      String resp = http.getString();
      resp.trim();
      long entry = resp.toInt();                 // ThingSpeak answers with the entry number, 0 = rejected
      ok = entry > 0;
      Serial.printf("ThingSpeak: HTTP 200, entry %ld%s\n", entry, ok ? "" : " (rejected: check the Write API Key)");
    } else if (code > 0) {
      Serial.printf("ThingSpeak: HTTP %d (a wrong Write API Key gives 400)\n", code);
    } else {
      Serial.printf("ThingSpeak: error %s\n", http.errorToString(code).c_str());
    }
    http.end();
  }

  if (ok) {
    for (int i = 0; i < 4; i++) if (latched[i]) btnLatch[i] = false;   // presses are now reported
    tsState = 1;
  } else {
    tsState = 2;
  }
}

void netTask(void *param) {
  uint32_t lastTs = millis() + 8000UL - TS_INTERVAL_MS;   // first upload about 8 s after start-up
  uint32_t lastReconnect = 0;
  for (;;) {
    if (WiFi.status() != WL_CONNECTED) {
      if (millis() - lastReconnect > 10000UL) {
        lastReconnect = millis();
        WiFi.reconnect();
      }
    } else if (millis() - lastTs >= TS_INTERVAL_MS) {
      lastTs = millis();
      uploadToThingSpeak();
    }
    vTaskDelay(pdMS_TO_TICKS(100));
  }
}

// =====================================================================
//  LCD helpers
// =====================================================================
void lcdLine(int row, String text) {
  while (text.length() < 16) text += ' ';
  lcd.setCursor(0, row);
  lcd.print(text.substring(0, 16));
}

String line2Text() {
  if (playingFile > 0) return "Playing File " + String((int)playingFile);
  if ((millis() / 4000UL) % 2UL == 1UL) {          // every 4 s alternate with the ThingSpeak state
    if (tsState == 1) return "TS upload: OK";
    if (tsState == 2) return "TS upload: ERR";
    return "TS upload: wait";
  }
  return ECG_LCD_NAMES[ecgStateCode];
}

// =====================================================================
void setup() {
  Serial.begin(115200);
  Serial.println("\n--- Health Monitoring System (hardware only) ---");

  for (int i = 0; i < 4; i++) pinMode(BUTTON_PINS[i], INPUT);

  // ===== LCD =====
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);
  lcd.begin(16, 2);
  lcd.backlight();
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("Health Monitor");
  lcd.setCursor(0, 1);
  lcd.print("Initializing...");
  delay(1500);
  lcd.clear();

  // ===== WiFi =====
  WiFi.setAutoReconnect(true);
  connectToWiFi();

  // ===== MP3 Player =====
  setupMP3Player();

  // ===== MAX30100 =====
  Serial.println("Initializing MAX30100...");
  if (!pox.begin()) {
    Serial.println("MAX30100 init failed!");
    lcd.clear();
    lcd.print("MAX30100 Error!");
    while (1);
  }
  Wire.setClock(100000);   // the MAX30100 library switches the bus to 400 kHz, set it back
  pox.setIRLedCurrent(IR_LED_CURRENT);
  pox.setOnBeatDetectedCallback(onBeatDetected);
  Serial.println("MAX30100 ready");

  // ===== AD8232 =====
  pinMode(ECG_PIN, INPUT);
  pinMode(LO_PLUS, INPUT);
  pinMode(LO_MINUS, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(ECG_PIN, ADC_11db);
  Serial.println("AD8232 ready");

  // ===== ThingSpeak task =====
  xTaskCreatePinnedToCore(netTask, "netTask", 8192, NULL, 2, NULL, 0);

  lcd.clear();
  lcd.print("Ready");
}

void loop() {
  pox.update();       // must run often
  sampleEcg();
  checkButtons();

  if (millis() - lastRead >= 1000) {
    lastRead = millis();

    float hr = pox.getHeartRate();
    float spo2 = pox.getSpO2();
    updateVitals(hr, spo2);
    hr = curHr;
    spo2 = curSpo2;

    evaluateEcg();

    if (playingFile > 0 && millis() > audioMsgUntil) playingFile = 0;

    // ----- LCD -----
    if (hr > 0 && spo2 > 0) lcdLine(0, "HR:" + String((int)(hr + 0.5)) + " SpO2:" + String((int)(spo2 + 0.5)) + "%");
    else                    lcdLine(0, "No Finger...");
    lcdLine(1, line2Text());

    // ----- Serial Monitor -----
    int pp = ecgPeakToPeak;
    int ecgNow = ecgLatest;
    int ts = tsState;
    if (hr > 0 && spo2 > 0) Serial.printf("HR %.0f bpm | SpO2 %.0f %% | ", hr, spo2);
    else                    Serial.print("No finger | ");
    Serial.printf("%s (value %d, amplitude %d) | leads %s | buttons %d%d%d%d | ThingSpeak %s\n",
                  ECG_LCD_NAMES[ecgStateCode], ecgNow, pp, leadOff ? "OFF" : "ok",
                  digitalRead(BUTTON_1), digitalRead(BUTTON_2), digitalRead(BUTTON_3), digitalRead(BUTTON_4),
                  ts == 1 ? "OK" : (ts == 2 ? "ERROR" : "waiting"));
  }

  delay(2);
}