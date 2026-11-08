&#x20;  # Hardware-only version (no ML)



&#x20;  ESP32 health monitor: MAX30100 (HR, SpO2), AD8232 (ECG), 4 TTP223 touch sensors,

&#x20;  DFPlayer Mini voice messages, 16x2 I2C LCD, ThingSpeak upload.



&#x20;  ## Pins

&#x20;  | Part | ESP32 pin |

&#x20;  |---|---|

&#x20;  | LCD (0x27) and MAX30100 | SDA 21, SCL 22 |

&#x20;  | AD8232 OUTPUT, LO+, LO- | GPIO 34, 33, 32 |

&#x20;  | Touch sensors 1 to 4 | GPIO 19, 18, 4, 2 |

&#x20;  | DFPlayer | ESP32 RX 16 (from DFPlayer TX), TX 17 (to DFPlayer RX) |



&#x20;  ## ThingSpeak fields

&#x20;  1 heart rate, 2 SpO2, 3 ECG value (0 when electrodes are off), 4 lead state (0 = connected, 1 = off),

&#x20;  5 to 8 touch sensors 1 to 4 (1 = pressed since the last upload). Status text: Playing File n or the ECG state.



&#x20;  ## Setup

&#x20;  1. Copy the sketch, fill in the Wi-Fi name, password and ThingSpeak Write API Key.

&#x20;  2. Libraries: LiquidCrystal\_I2C, MAX30100 (OXullo Intersecans), DFRobotDFPlayerMini,

&#x20;     SoftwareSerial for ESP32 (EspSoftwareSerial).

&#x20;  3. SD card: 001.mp3 to 004.mp3.

&#x20;  4. Upload to an ESP32 Dev Module.



&#x20;  Readings are screening hints for a student prototype, not a medical device.

