/**
 * ChatterSense firmware (ESP32-S3): the ears. Python is the brain.
 *
 * Core 0  samplerTask : ADC continuous mode (hardware-clocked, DMA) at FS_HZ.
 *                       Fills 1024-sample frames into a double buffer.
 * Core 1  dspTask     : Hann + FFT (arduinoFFT), magnitudes, noise floor,
 *                       top-8 peaks, whole spectrum as 1 byte/bin, one JSON
 *                       line per frame over Serial.
 * Core 1  loop()      : reads commands from Python, drives the WS2812B LEDs.
 *
 * Serial out (one line per frame, ~10/s):
 *   {"seq":12,"fs":10240.0,"n":1024,"floor":123.4,"drops":0,
 *    "peaks":[[1850.0,51234.0],...8],"spec":"<base64 of 512 bytes>"}
 *   spec byte b -> magnitude dB = b/2 (0..127.5 dB, 0.5 dB steps)
 * Serial in:
 *   L0 / L1 / L2  -> LEDs green (clean) / amber (flagged) / red (chatter)
 *   R1 / R0       -> also stream raw frames {"raw":"<base64 int16 x1024>"} on/off
 *
 * Board: ESP32S3 Dev Module, "USB CDC On Boot: Enabled" for native-USB Serial.
 * MAX9814 has AGC: Python only ever uses ratios, never absolute levels.
 */
#include <Arduino.h>
#include <arduinoFFT.h>
#include <FastLED.h>
#include <algorithm>
#include "esp_adc/adc_continuous.h"
#include "mbedtls/base64.h"

// ---------- pins / config (same wiring as the AudioReactiveLEDs project) ----------
#define MIC_PIN 1                     // GPIO1 = ADC1 channel 0 on ESP32-S3
#define MIC_ADC_CHANNEL ADC_CHANNEL_0
#define LED_PIN 10
#define NUM_LEDS 8
#define LED_BRIGHTNESS 60

const uint32_t FS_HZ = 10240;         // 1024-pt frame = 0.1 s, 10 Hz per bin
const uint16_t N = 1024;
const uint16_t NBINS = N / 2;
const uint8_t NPEAKS = 8;
const uint32_t SERIAL_BAUD = 921600;  // ignored on native USB CDC
const uint32_t ADC_READ_BYTES = 256 * SOC_ADC_DIGI_RESULT_BYTES;  // 256 samples per DMA read

// ---------- shared state ----------
static int16_t frameBuf[2][N];        // double buffer: sampler fills one, DSP reads the other
static volatile uint8_t readyIdx = 0;
static volatile uint32_t drops = 0;   // frames the DSP was too busy to take
static volatile float fsMeasured = FS_HZ;
static TaskHandle_t dspHandle = nullptr;
static volatile bool dspBusy = false;
static volatile bool rawStream = false;

static adc_continuous_handle_t adcHandle = nullptr;

float vReal[N];
float vImag[N];
ArduinoFFT<float> FFT(vReal, vImag, N, FS_HZ);

CRGB leds[NUM_LEDS];
static volatile uint8_t ledState = 255;   // 255 = no command from Python yet
static uint32_t lastCmdMs = 0;

// ---------- sampler (core 0) ----------
void adcInit() {
  adc_continuous_handle_cfg_t hc = {};
  hc.max_store_buf_size = 4 * ADC_READ_BYTES;
  hc.conv_frame_size = ADC_READ_BYTES;
  ESP_ERROR_CHECK(adc_continuous_new_handle(&hc, &adcHandle));

  adc_digi_pattern_config_t pat = {};
  pat.atten = ADC_ATTEN_DB_12;        // ~0-3.1 V; MAX9814 idles at ~1.25 V
  pat.channel = MIC_ADC_CHANNEL;
  pat.unit = ADC_UNIT_1;
  pat.bit_width = SOC_ADC_DIGI_MAX_BITWIDTH;

  adc_continuous_config_t cfg = {};
  cfg.pattern_num = 1;
  cfg.adc_pattern = &pat;
  cfg.sample_freq_hz = FS_HZ;
  cfg.conv_mode = ADC_CONV_SINGLE_UNIT_1;
  cfg.format = ADC_DIGI_OUTPUT_FORMAT_TYPE2;
  ESP_ERROR_CHECK(adc_continuous_config(adcHandle, &cfg));
  ESP_ERROR_CHECK(adc_continuous_start(adcHandle));
}

void samplerTask(void *) {
  static uint8_t raw[ADC_READ_BYTES];
  static adc_continuous_data_t parsed[ADC_READ_BYTES / SOC_ADC_DIGI_RESULT_BYTES];
  uint8_t fill = 0;
  uint16_t pos = 0;
  uint32_t count = 0;
  int64_t t0 = esp_timer_get_time();

  for (;;) {
    uint32_t got = 0;
    if (adc_continuous_read(adcHandle, raw, ADC_READ_BYTES, &got, 1000) != ESP_OK) continue;
    uint32_t n = 0;
    if (adc_continuous_parse_data(adcHandle, raw, got, parsed, &n) != ESP_OK) continue;

    for (uint32_t i = 0; i < n; i++) {
      if (!parsed[i].valid) continue;
      frameBuf[fill][pos++] = (int16_t)parsed[i].raw_data - 2048;
      count++;
      if (pos == N) {
        pos = 0;
        if (dspBusy) {
          drops++;                    // keep filling the same buffer; DSP still on the other
        } else {
          readyIdx = fill;
          fill ^= 1;
          xTaskNotifyGive(dspHandle);
        }
      }
    }
    // measure the true sample rate once a second (the DSP reports it; Python uses it)
    int64_t now = esp_timer_get_time();
    if (now - t0 >= 1000000) {
      fsMeasured = 0.8f * fsMeasured + 0.2f * (count * 1e6f / (float)(now - t0));
      count = 0;
      t0 = now;
    }
  }
}

// ---------- DSP + serial out (core 1) ----------
static float magCopy[NBINS];
static uint8_t specBytes[NBINS];
static unsigned char b64[2800];

void sendRaw(const int16_t *x) {
  size_t olen = 0;
  mbedtls_base64_encode(b64, sizeof(b64), &olen, (const unsigned char *)x, N * sizeof(int16_t));
  Serial.print("{\"raw\":\"");
  Serial.write(b64, olen);
  Serial.print("\"}\n");
}

void dspTask(void *) {
  uint32_t seq = 0;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    dspBusy = true;
    const int16_t *x = frameBuf[readyIdx];
    float fs = fsMeasured;

    float mean = 0;
    for (uint16_t i = 0; i < N; i++) mean += x[i];
    mean /= N;
    for (uint16_t i = 0; i < N; i++) { vReal[i] = x[i] - mean; vImag[i] = 0; }
    if (rawStream) sendRaw(x);

    FFT.windowing(FFTWindow::Hann, FFTDirection::Forward);
    FFT.compute(FFTDirection::Forward);
    FFT.complexToMagnitude();       // vReal[0..N/2) = magnitudes
    dspBusy = false;                // frame buffer no longer needed

    const float df = fs / N;

    // noise floor = median of all bins above ~30 Hz (Python recomputes it on unmasked bins)
    uint16_t lo = 3, m = 0;
    for (uint16_t i = lo; i < NBINS; i++) magCopy[m++] = vReal[i];
    std::nth_element(magCopy, magCopy + m / 2, magCopy + m);
    float floorMag = magCopy[m / 2];

    // top-8 local maxima
    uint16_t pk[NPEAKS] = {0};
    for (uint16_t i = lo; i < NBINS - 1; i++) {
      float v = vReal[i];
      if (v < vReal[i - 1] || v < vReal[i + 1]) continue;
      if (pk[NPEAKS - 1] && v <= vReal[pk[NPEAKS - 1]]) continue;
      int8_t j = NPEAKS - 1;
      while (j > 0 && (!pk[j - 1] || v > vReal[pk[j - 1]])) { pk[j] = pk[j - 1]; j--; }
      pk[j] = i;
    }

    // whole spectrum, 1 byte/bin: b = 2 * dB, clamped to 0..255
    for (uint16_t i = 0; i < NBINS; i++) {
      float db = 20.0f * log10f(vReal[i] + 1e-3f);
      int b = (int)lroundf(2.0f * db);
      specBytes[i] = (uint8_t)std::min(255, std::max(0, b));
    }
    size_t olen = 0;
    mbedtls_base64_encode(b64, sizeof(b64), &olen, specBytes, NBINS);

    Serial.printf("{\"seq\":%lu,\"fs\":%.1f,\"n\":%u,\"floor\":%.1f,\"drops\":%lu,\"peaks\":[",
                  (unsigned long)seq++, fs, N, floorMag, (unsigned long)drops);
    bool first = true;
    for (uint8_t j = 0; j < NPEAKS; j++) {
      if (!pk[j]) continue;
      Serial.printf("%s[%.1f,%.1f]", first ? "" : ",", pk[j] * df, vReal[pk[j]]);
      first = false;
    }
    Serial.print("],\"spec\":\"");
    Serial.write(b64, olen);
    Serial.print("\"}\n");
  }
}

// ---------- commands + LEDs (core 1, Arduino loop) ----------
void handleCommand(const char *c) {
  if (c[0] == 'L' && c[1] >= '0' && c[1] <= '2') { ledState = c[1] - '0'; lastCmdMs = millis(); }
  else if (c[0] == 'R') rawStream = (c[1] == '1');
}

void showLeds() {
  CRGB col;
  if (ledState == 255 || millis() - lastCmdMs > 3000) {
    col = ((millis() / 500) % 2) ? CRGB(0, 0, 40) : CRGB::Black;   // blink blue: no brain connected
  } else {
    const CRGB states[3] = {CRGB::Green, CRGB(255, 120, 0), CRGB::Red};
    col = states[ledState];
  }
  fill_solid(leds, NUM_LEDS, col);
  FastLED.show();
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  FastLED.addLeds<WS2812B, LED_PIN, GRB>(leds, NUM_LEDS);
  FastLED.setBrightness(LED_BRIGHTNESS);
  adcInit();
  xTaskCreatePinnedToCore(dspTask, "dsp", 8192, nullptr, 2, &dspHandle, 1);
  xTaskCreatePinnedToCore(samplerTask, "sampler", 6144, nullptr, 3, nullptr, 0);
}

void loop() {
  static char line[16];
  static uint8_t len = 0;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (len) { line[len] = 0; handleCommand(line); len = 0; }
    } else if (len < sizeof(line) - 1) {
      line[len++] = ch;
    }
  }
  static uint32_t lastLed = 0;
  if (millis() - lastLed > 50) { lastLed = millis(); showLeds(); }
  delay(5);
}
