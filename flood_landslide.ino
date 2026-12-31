/*
  ============================================================
  FLOOD & LANDSLIDE PREDICTION SYSTEM - Arduino Nano
  ============================================================
  SENSOR WIRING:
    - Raindrop Sensor    : A0
    - Soil Moisture Sensor: A1
    - HC-SR04 Trig       : D3
    - HC-SR04 Echo       : D2
    - DHT11 Data         : D4
    - Buzzer (+)         : D8
    - LED                : D7 (via resistor)
  ============================================================
  OUTPUT: JSON over Serial at 9600 baud
  {"rain":val,"soil":val,"dist":val,"temp":val,"hum":val,"alert":0/1/2/3}
  alert: 0=none, 1=flood, 2=landslide, 3=both
  ============================================================
*/

#include <DHT.h>

// ── Pin Definitions ──────────────────────────────────────
#define RAIN_PIN      A0
#define SOIL_PIN      A1
#define TRIG_PIN      3
#define ECHO_PIN      2
#define DHT_PIN       4
#define BUZZER_PIN    8
#define LED_PIN       7
#define DHT_TYPE      DHT11

// ── Thresholds (tune after calibration) ─────────────────
#define RAIN_THRESHOLD        400   // below = heavy rain (0-1023, lower=wetter)
#define SOIL_THRESHOLD        350   // below = saturated soil
#define WATER_LEVEL_FLOOD     15.0  // cm — water too close = flood risk
#define WATER_RISE_DELTA      5.0   // cm drop in distance within 5s = sudden rise
#define TEMP_THRESHOLD        35.0  // °C — heat + rain = risk amplifier
#define HUM_THRESHOLD         80.0  // % — high humidity adds to landslide risk

// ── Globals ──────────────────────────────────────────────
DHT dht(DHT_PIN, DHT_TYPE);

float prevDist       = 0.0;
unsigned long prevDistTime = 0;
int  alertState      = 0; // 0=none,1=flood,2=landslide,3=both
bool buzzerActive    = false;
unsigned long buzzerStart = 0;
const unsigned long BUZZER_DURATION = 1500; // ms per pulse

// ── Setup ────────────────────────────────────────────────
void setup() {
  Serial.begin(9600);
  pinMode(TRIG_PIN,   OUTPUT);
  pinMode(ECHO_PIN,   INPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(LED_PIN,    OUTPUT);
  dht.begin();

  // Startup test
  digitalWrite(LED_PIN, HIGH);
  tone(BUZZER_PIN, 1000, 200);
  delay(300);
  noTone(BUZZER_PIN);
  digitalWrite(LED_PIN, LOW);
  delay(500);
}

// ── HC-SR04 Distance (cm) ────────────────────────────────
float readDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(ECHO_PIN, HIGH, 30000); // 30ms timeout
  if (duration == 0) return -1.0; // out of range
  return (duration * 0.0343) / 2.0;
}

// ── Buzzer pattern based on alert ───────────────────────
void handleAlarm(int alert) {
  if (alert == 0) {
    noTone(BUZZER_PIN);
    digitalWrite(LED_PIN, LOW);
    buzzerActive = false;
    return;
  }

  // LED always on during alert
  digitalWrite(LED_PIN, HIGH);

  unsigned long now = millis();
  if (!buzzerActive || (now - buzzerStart >= BUZZER_DURATION)) {
    buzzerStart  = now;
    buzzerActive = true;

    if (alert == 3) {
      // Both: rapid alternating tones
      tone(BUZZER_PIN, 2000, 300);
    } else if (alert == 1) {
      // Flood: long high tone
      tone(BUZZER_PIN, 1500, 700);
    } else if (alert == 2) {
      // Landslide: pulsing mid tone
      tone(BUZZER_PIN, 800, 500);
    }
  }
}

// ── Main Loop ─────────────────────────────────────────────
void loop() {
  // 1. Read sensors
  int   rainRaw  = analogRead(RAIN_PIN);
  int   soilRaw  = analogRead(SOIL_PIN);
  float dist     = readDistance();
  float temp     = dht.readTemperature();
  float hum      = dht.readHumidity();

  // Validate DHT readings
  if (isnan(temp)) temp = 0.0;
  if (isnan(hum))  hum  = 0.0;

  // 2. Sudden water-level rise detection
  bool suddenRise = false;
  unsigned long now = millis();
  if (dist > 0 && prevDist > 0 && (now - prevDistTime) <= 5000) {
    float delta = prevDist - dist; // positive = water rising (distance shrinking)
    if (delta >= WATER_RISE_DELTA) {
      suddenRise = true;
    }
  }
  if (dist > 0) {
    prevDist     = dist;
    prevDistTime = now;
  }

  // 3. Multi-attribute Flood Risk Score
  int floodScore = 0;
  if (rainRaw < RAIN_THRESHOLD)           floodScore += 3; // heavy rain
  if (dist > 0 && dist < WATER_LEVEL_FLOOD) floodScore += 4; // high water level
  if (suddenRise)                         floodScore += 5; // sudden rise (critical)
  if (hum > HUM_THRESHOLD)               floodScore += 1; // high humidity

  // 4. Multi-attribute Landslide Risk Score
  int slideScore = 0;
  if (soilRaw < SOIL_THRESHOLD)           slideScore += 4; // saturated soil
  if (rainRaw < RAIN_THRESHOLD)           slideScore += 2; // heavy rain
  if (hum > HUM_THRESHOLD)               slideScore += 2; // high humidity
  if (temp > TEMP_THRESHOLD)             slideScore += 1; // heat stress
  if (soilRaw < SOIL_THRESHOLD && rainRaw < RAIN_THRESHOLD)
                                          slideScore += 2; // combined amplifier

  // 5. Determine alert state
  bool floodAlert = (floodScore >= 5);
  bool slideAlert = (slideScore >= 6);

  if      (floodAlert && slideAlert) alertState = 3;
  else if (floodAlert)               alertState = 1;
  else if (slideAlert)               alertState = 2;
  else                               alertState = 0;

  // 6. Trigger alarm
  handleAlarm(alertState);

  // 7. Send JSON over Serial
  Serial.print("{");
  Serial.print("\"rain\":");      Serial.print(rainRaw);
  Serial.print(",\"soil\":");     Serial.print(soilRaw);
  Serial.print(",\"dist\":");     Serial.print(dist, 1);
  Serial.print(",\"temp\":");     Serial.print(temp, 1);
  Serial.print(",\"hum\":");      Serial.print(hum, 1);
  Serial.print(",\"alert\":");    Serial.print(alertState);
  Serial.print(",\"flood_score\":"); Serial.print(floodScore);
  Serial.print(",\"slide_score\":"); Serial.print(slideScore);
  Serial.print(",\"sudden_rise\":"); Serial.print(suddenRise ? 1 : 0);
  Serial.println("}");

  delay(1000); // 1 reading per second
}
