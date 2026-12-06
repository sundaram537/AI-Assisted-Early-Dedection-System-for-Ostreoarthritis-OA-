
#include <Wire.h>
#include <math.h>

#define SDA_PIN 21
#define SCL_PIN 22

#define THIGH_MPU 0x68
#define SHANK_MPU 0x69

#define SAMPLE_INTERVAL_MS 50

struct MPUData {
  float ax, ay, az;
  float gx, gy, gz;
  float angle;
  float offsetX, offsetY, offsetZ;
};

MPUData thigh, shank;

float thighReference = 0;
float shankReference = 0;

float relativeAngle = 0;
float kneeAngle = 0;
float maxFlexion = 0;

unsigned long previousTime = 0;
unsigned long lastSampleTime = 0;

void writeRegister(byte address, byte reg, byte value) {
  Wire.beginTransmission(address);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

bool initializeMPU(byte address) {
  Wire.beginTransmission(address);
  if (Wire.endTransmission() != 0) return false;

  writeRegister(address, 0x6B, 0x00);
  writeRegister(address, 0x1C, 0x00);
  writeRegister(address, 0x1B, 0x00);

  delay(100);
  return true;
}

bool readMPU(byte address, MPUData &s) {
  Wire.beginTransmission(address);
  Wire.write(0x3B);

  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(address, (uint8_t)14) != 14) return false;

  int16_t ax = (Wire.read() << 8) | Wire.read();
  int16_t ay = (Wire.read() << 8) | Wire.read();
  int16_t az = (Wire.read() << 8) | Wire.read();

  Wire.read();
  Wire.read();

  int16_t gx = (Wire.read() << 8) | Wire.read();
  int16_t gy = (Wire.read() << 8) | Wire.read();
  int16_t gz = (Wire.read() << 8) | Wire.read();

  s.ax = ax / 16384.0;
  s.ay = ay / 16384.0;
  s.az = az / 16384.0;

  s.gx = gx / 131.0;
  s.gy = gy / 131.0;
  s.gz = gz / 131.0;

  return true;
}

float getAccelAngle(MPUData &s) {
  return atan2(
    -s.ax,
    sqrt(s.ay * s.ay + s.az * s.az)
  ) * 180.0 / PI;
}

bool calibrateSensor(byte address, MPUData &s) {
  const int samples = 1000;

  float sumX = 0, sumY = 0, sumZ = 0;
  int validSamples = 0;

  Serial.println("Keep sensor STILL during calibration...");

  for (int i = 0; i < samples; i++) {
    if (readMPU(address, s)) {
      sumX += s.gx;
      sumY += s.gy;
      sumZ += s.gz;
      validSamples++;
    }
    delay(3);
  }

  if (validSamples < 900) return false;

  s.offsetX = sumX / validSamples;
  s.offsetY = sumY / validSamples;
  s.offsetZ = sumZ / validSamples;

  if (!readMPU(address, s)) return false;

  s.angle = getAccelAngle(s);
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  Serial.println("DUAL MPU6050 KNEE TRACKER");

  if (!initializeMPU(THIGH_MPU)) {
    Serial.println("ERROR: THIGH MPU6050 NOT FOUND");
    while (1) delay(1000);
  }

  if (!initializeMPU(SHANK_MPU)) {
    Serial.println("ERROR: SHANK MPU6050 NOT FOUND");
    while (1) delay(1000);
  }

  Serial.println("BOTH SENSORS CONNECTED");
  Serial.println("Keep both sensors still in the straight-leg position.");
  delay(3000);

  Serial.println("CALIBRATING THIGH");
  if (!calibrateSensor(THIGH_MPU, thigh)) {
    Serial.println("THIGH CALIBRATION FAILED");
    while (1) delay(1000);
  }

  Serial.println("CALIBRATING SHANK");
  if (!calibrateSensor(SHANK_MPU, shank)) {
    Serial.println("SHANK CALIBRATION FAILED");
    while (1) delay(1000);
  }

  thighReference = thigh.angle;
  shankReference = shank.angle;

  previousTime = millis();
  lastSampleTime = millis();

  Serial.println("CALIBRATION COMPLETED");

  // CSV HEADER
  Serial.println(
    "ESP32_Time_ms,"
    "Thigh_AccX,Thigh_AccY,Thigh_AccZ,"
    "Thigh_GyroX,Thigh_GyroY,Thigh_GyroZ,"
    "Shank_AccX,Shank_AccY,Shank_AccZ,"
    "Shank_GyroX,Shank_GyroY,Shank_GyroZ,"
    "Thigh_Angle,Shank_Angle,"
    "Relative_Angle,Knee_Flexion,Max_Flexion"
  );
}

void loop() {
  unsigned long currentTime = millis();

  if (currentTime - lastSampleTime < SAMPLE_INTERVAL_MS) return;

  lastSampleTime = currentTime;

  if (!readMPU(THIGH_MPU, thigh)) return;
  if (!readMPU(SHANK_MPU, shank)) return;

  float dt = (currentTime - previousTime) / 1000.0;
  previousTime = currentTime;

  if (dt <= 0 || dt > 0.2) return;

  float thighAccel = getAccelAngle(thigh);
  float shankAccel = getAccelAngle(shank);

  float thighGyro = thigh.gy - thigh.offsetY;
  float shankGyro = shank.gy - shank.offsetY;

  thigh.angle =
    0.98 * (thigh.angle + thighGyro * dt)
    + 0.02 * thighAccel;

  shank.angle =
    0.98 * (shank.angle + shankGyro * dt)
    + 0.02 * shankAccel;

  float thighMovement = thigh.angle - thighReference;
  float shankMovement = shank.angle - shankReference;

  relativeAngle = shankMovement - thighMovement;
  kneeAngle = fabs(relativeAngle);

  if (kneeAngle > maxFlexion) {
    maxFlexion = kneeAngle;
  }

  Serial.printf(
    "%lu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
    "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
    "%.2f,%.2f,%.2f,%.2f,%.2f\n",

    currentTime,

    thigh.ax, thigh.ay, thigh.az,
    thigh.gx - thigh.offsetX,
    thigh.gy - thigh.offsetY,
    thigh.gz - thigh.offsetZ,

    shank.ax, shank.ay, shank.az,
    shank.gx - shank.offsetX,
    shank.gy - shank.offsetY,
    shank.gz - shank.offsetZ,

    thigh.angle,
    shank.angle,
    relativeAngle,
    kneeAngle,
    maxFlexion
  );
}
