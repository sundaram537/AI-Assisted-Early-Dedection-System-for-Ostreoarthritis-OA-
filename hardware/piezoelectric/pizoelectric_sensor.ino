#include <Arduino.h>
#include <math.h>

// -------- ESP32 SETTINGS --------

#define PIEZO_PIN 34

#define N 1024
#define SAMPLE_RATE 1000
#define SAMPLE_INTERVAL_US 1000

// Adjust after observing stationary noise
#define EVENT_THRESHOLD 30.0

#define BAND_LOW 5.0
#define BAND_HIGH 80.0

float samples[N];
float realFFT[N];
float imagFFT[N];

const float PI_VALUE = 3.14159265359;

unsigned long windowNumber = 0;

// -------- FFT FUNCTION --------

void performFFT() {

  int j = 0;

  // Bit reversal
  for (int i = 1; i < N; i++) {

    int bit = N >> 1;

    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }

    j ^= bit;

    if (i < j) {
      float temp = realFFT[i];
      realFFT[i] = realFFT[j];
      realFFT[j] = temp;

      temp = imagFFT[i];
      imagFFT[i] = imagFFT[j];
      imagFFT[j] = temp;
    }
  }

  // FFT butterfly calculation
  for (int len = 2; len <= N; len <<= 1) {

    float angle = -2.0 * PI_VALUE / len;

    float wrStep = cos(angle);
    float wiStep = sin(angle);

    for (int i = 0; i < N; i += len) {

      float wr = 1.0;
      float wi = 0.0;

      for (int k = 0; k < len / 2; k++) {

        int u = i + k;
        int v = i + k + len / 2;

        float tr = realFFT[v] * wr -
                   imagFFT[v] * wi;

        float ti = realFFT[v] * wi +
                   imagFFT[v] * wr;

        realFFT[v] = realFFT[u] - tr;
        imagFFT[v] = imagFFT[u] - ti;

        realFFT[u] += tr;
        imagFFT[u] += ti;

        float nextWr = wr * wrStep - wi * wiStep;
        float nextWi = wr * wiStep + wi * wrStep;

        wr = nextWr;
        wi = nextWi;
      }
    }
  }
}

// -------- FEATURE CALCULATION --------

void calculateFeatures() {

  float mean = 0.0;
  float maximum = -999999.0;
  float minimum = 999999.0;

  // Calculate mean and raw limits
  for (int i = 0; i < N; i++) {

    mean += samples[i];

    if (samples[i] > maximum)
      maximum = samples[i];

    if (samples[i] < minimum)
      minimum = samples[i];
  }

  mean /= N;

  float peak = 0.0;
  float sumAbsolute = 0.0;
  float sumSquares = 0.0;
  float sumFourth = 0.0;

  // Time-domain features
  for (int i = 0; i < N; i++) {

    float x = samples[i] - mean;
    float a = fabs(x);

    if (a > peak)
      peak = a;

    sumAbsolute += a;
    sumSquares += x * x;
  }

  float peakToPeak = maximum - minimum;

  float rms = sqrt(sumSquares / N);
  float mav = sumAbsolute / N;

  // With mean removal, population SD equals RMS
  float stdDev = rms;

  float energy = sumSquares;

  float crestFactor = 0.0;

  if (rms > 0.000001)
    crestFactor = peak / rms;

  // Kurtosis (Pearson kurtosis)
  for (int i = 0; i < N; i++) {

    float x = samples[i] - mean;
    sumFourth += x * x * x * x;
  }

  float kurtosis = 0.0;

  if (sumSquares > 0.000001) {

    float variance = sumSquares / N;

    kurtosis = (sumFourth / N) /
               (variance * variance);
  }

  // -------- FFT PREPARATION --------

  float windowSumSquares = 0.0;

  for (int i = 0; i < N; i++) {

    float hann = 0.5 *
      (1.0 - cos(2.0 * PI_VALUE * i / (N - 1)));

    realFFT[i] = (samples[i] - mean) * hann;
    imagFFT[i] = 0.0;

    windowSumSquares += hann * hann;
  }

  performFFT();

  // -------- FREQUENCY FEATURES --------

  float dominantFrequency = 0.0;
  float maxMagnitude = 0.0;

  float centroidNumerator = 0.0;
  float centroidDenominator = 0.0;

  float bandPower = 0.0;

  for (int k = 1; k <= N / 2; k++) {

    float frequency =
      (float)k * SAMPLE_RATE / N;

    // Ignore frequencies outside 5-80 Hz
    if (frequency < BAND_LOW || frequency > BAND_HIGH)
      continue;

    float magnitudeSquared =
      realFFT[k] * realFFT[k] +
      imagFFT[k] * imagFFT[k];

    float magnitude = sqrt(magnitudeSquared);

    // Dominant frequency
    if (magnitude > maxMagnitude) {

      maxMagnitude = magnitude;
      dominantFrequency = frequency;
    }

    // Spectral centroid
    centroidNumerator += frequency * magnitude;
    centroidDenominator += magnitude;

    // One-sided, window-normalized band power
    float factor = (k == N / 2) ? 1.0 : 2.0;

    bandPower += factor * magnitudeSquared /
                 (N * windowSumSquares);
  }

  float spectralCentroid = 0.0;

  if (centroidDenominator > 0.000001) {

    spectralCentroid =
      centroidNumerator / centroidDenominator;
  }

  // Ignore a very weak FFT peak
  if (maxMagnitude < 1.0)
    dominantFrequency = 0.0;

  // -------- VIBRATION EVENT COUNT --------

  int eventCount = 0;
  bool eventActive = false;

  for (int i = 0; i < N; i++) {

    float x = fabs(samples[i] - mean);

    if (!eventActive && x >= EVENT_THRESHOLD) {

      eventCount++;
      eventActive = true;
    }

    if (eventActive && x < EVENT_THRESHOLD * 0.5) {

      eventActive = false;
    }
  }

  // -------- MEANINGFUL SERIAL OUTPUT --------

  windowNumber++;

  Serial.println();
  Serial.println("========================================");
  Serial.printf("       PIEZO SENSOR REPORT - %lu\n", windowNumber);
  Serial.println("========================================");

  Serial.println("\nTIME DOMAIN FEATURES");

  Serial.printf("1. Peak Amplitude       : %.2f ADC counts\n", peak);

  Serial.printf("2. Peak-to-Peak         : %.2f ADC counts\n", peakToPeak);

  Serial.printf("3. RMS Amplitude        : %.2f ADC counts\n", rms);

  Serial.printf("4. Mean Absolute Value  : %.2f ADC counts\n", mav);

  Serial.printf("5. Standard Deviation   : %.2f ADC counts\n", stdDev);

  Serial.printf("6. Signal Energy        : %.2f ADC counts^2\n", energy);

  Serial.printf("7. Crest Factor         : %.3f\n", crestFactor);

  Serial.printf("8. Kurtosis             : %.3f\n", kurtosis);

  Serial.println("\nFREQUENCY DOMAIN FEATURES");

  if (dominantFrequency > 0) {
    Serial.printf("9. Dominant Frequency   : %.2f Hz\n", dominantFrequency);
  } else {
    Serial.println("9. Dominant Frequency   : No clear peak");
  }

  Serial.printf("10. Spectral Centroid   : %.2f Hz\n", spectralCentroid);

  Serial.printf("11. Band Power (5-80Hz) : %.6f ADC counts^2\n", bandPower);

  Serial.println("\nVIBRATION DETECTION");

  Serial.printf("12. Vibration Events    : %d\n", eventCount);

  Serial.println("----------------------------------------");

  if (eventCount == 0) {
    Serial.println("STATUS: QUIET / NO EVENTS ABOVE THRESHOLD");
  } else {
    Serial.println("STATUS: VIBRATION EVENTS DETECTED");
  }

  Serial.println("----------------------------------------");

  Serial.printf("Mean ADC value          : %.2f\n", mean);
  Serial.printf("Raw ADC minimum         : %.2f\n", minimum);
  Serial.printf("Raw ADC maximum         : %.2f\n", maximum);

  Serial.println("========================================");
}

// -------- SETUP --------

void setup() {

  Serial.begin(115200);

  analogReadResolution(12);
  analogSetPinAttenuation(PIEZO_PIN, ADC_11db);

  delay(1000);

  Serial.println("ESP32 PIEZOELECTRIC SENSOR");
  Serial.println("Sampling frequency: 1000 Hz");
  Serial.println("Window size: 1024 samples");
  Serial.println("Frequency analysis band: 5-80 Hz");
  Serial.println("Starting measurement...");
}

// -------- MAIN LOOP --------

void loop() {

  uint32_t nextSample = micros();

  // Collect 1024 samples
  for (int i = 0; i < N; i++) {

    while ((int32_t)(micros() - nextSample) < 0) {
      // Wait for sampling time
    }

    samples[i] = analogRead(PIEZO_PIN);

    nextSample += SAMPLE_INTERVAL_US;
  }

  calculateFeatures();
}
