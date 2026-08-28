#include <Arduino.h>
#include <math.h>
#include "model_parameters.h"

/*
  ============================================================
  StayWeigh V3 - 1 Second Chirp Raw Data Logger
  Board: Arduino UNO R4 Minima
  ============================================================

  A0 : DAC -> TPA3116 -> EX25FHE2-4
  A1 : Reference Piezo (익사이터 근처)
  A2 : Sensor Piezo 1
  A3 : Sensor Piezo 2
  A4 : Sensor Piezo 3

  측정 조건
  ------------------------------------------------------------
  Sampling rate : 2000 Hz / channel
  PRE            : 0.05 sec
  CHIRP          : 0.90 sec
  POST           : 0.05 sec
  Total          : 1.00 sec

  Chirp          : 80 Hz -> 700 Hz
  DAC amplitude  : 60

  메모리
  ------------------------------------------------------------
  ADC:
  4 channels × 2000 samples × 2 bytes
  = 16000 bytes

  Chirp waveform 전체를 저장하지 않음.
  측정 중 실시간 생성.

  사용법
  ------------------------------------------------------------
  Serial Monitor 115200 baud

  C -> 빈 침대 보정 (3회 평균)
  M -> 무게 측정
  D -> 원시 CSV 1회 출력
  H -> 도움말
*/


// ============================================================
// PIN CONFIGURATION
// ============================================================

constexpr uint8_t DAC_PIN = A0;

constexpr uint8_t CHANNEL_COUNT = 4;

constexpr uint8_t SENSOR_PINS[CHANNEL_COUNT] = {
  A1,   // Reference
  A2,   // Sensor 1
  A3,   // Sensor 2
  A4    // Sensor 3
};


// ============================================================
// ADC / DAC
// ============================================================

constexpr uint8_t ADC_BITS = 12;
constexpr uint8_t DAC_BITS = 12;

constexpr uint16_t ADC_MAX_VALUE = 4095;
constexpr uint16_t DAC_MAX_VALUE = 4095;

constexpr uint16_t DAC_MID_VALUE = 2048;


/*
  현재 네 실험에서 amplitude 60으로
  포화가 없었으므로 일단 60 유지.
*/
constexpr uint16_t DAC_AMPLITUDE = 60;


// ============================================================
// SAMPLING
// ============================================================

constexpr uint32_t SAMPLE_RATE_HZ = 2000;

constexpr uint32_t SAMPLE_PERIOD_US =
    1000000UL / SAMPLE_RATE_HZ;


// ============================================================
// MEASUREMENT LENGTH
// ============================================================

/*
  2000 Hz 기준

  PRE:
  100 / 2000 = 0.05 sec

  CHIRP:
  1800 / 2000 = 0.90 sec

  POST:
  100 / 2000 = 0.05 sec
*/

constexpr uint16_t PRE_SAMPLES = 100;
constexpr uint16_t CHIRP_SAMPLES = 1800;
constexpr uint16_t POST_SAMPLES = 100;

constexpr uint16_t TOTAL_SAMPLES =
    PRE_SAMPLES +
    CHIRP_SAMPLES +
    POST_SAMPLES;


// ============================================================
// CHIRP SETTINGS
// ============================================================

constexpr float CHIRP_START_HZ = 80.0f;
constexpr float CHIRP_END_HZ   = 700.0f;

/*
  Chirp 시작 / 끝 5%를 Fade 처리
*/
constexpr uint16_t FADE_SAMPLES =
    CHIRP_SAMPLES * 5 / 100;


// ============================================================
// SINE LOOKUP TABLE
// ============================================================

/*
  실시간 측정 중 sinf()를 계속 호출하지 않기 위해
  256개 sine table 사용.
*/

constexpr uint16_t SINE_TABLE_SIZE = 256;

static int16_t sineTable[SINE_TABLE_SIZE];


// ============================================================
// PHASE ACCUMULATOR
// ============================================================

/*
  32-bit phase accumulator

  0x00000000 -> 0 degree
  0x40000000 -> 90 degree
  0x80000000 -> 180 degree
  0xC0000000 -> 270 degree
*/

static uint32_t chirpStartPhaseInc = 0;
static uint32_t chirpPhaseIncStep = 0;


// ============================================================
// ADC DATA BUFFER
// ============================================================

static uint16_t adcData[CHANNEL_COUNT][TOTAL_SAMPLES];

// Inference workspace. 약 1.7 KB RAM을 사용한다.
static float emptyBedFeatures[MODEL_FEATURE_COUNT];
static float featureBuffer[MODEL_FEATURE_COUNT];
static bool emptyBedCalibrated = false;

constexpr uint8_t CALIBRATION_CAPTURE_COUNT = 3;
constexpr float MINIMUM_WEIGHT_KG = 0.0f;
constexpr float MAXIMUM_WEIGHT_KG = 100.0f;


// ============================================================
// MEASUREMENT STATUS
// ============================================================

static uint32_t measurementId = 0;

static uint32_t overrunFrames = 0;
static uint32_t maxLatenessUs = 0;
static uint32_t captureDurationUs = 0;


// ============================================================
// OPTIONAL ADC SETTLING
// ============================================================

/*
  단일 샘플 spike가 계속 보이면 true로 바꿔서 시험.

  true:
  채널 전환 후 analogRead() 1회 버리고
  두 번째 값을 저장.

  단, 측정 시간이 늘어나므로
  overrun_frames를 반드시 확인해야 함.
*/

constexpr bool USE_DUMMY_ADC_READ = false;


// ============================================================
// FUNCTION DECLARATIONS
// ============================================================

void buildSineTable();
void setupChirpParameters();

uint16_t getDriveValue(
    uint32_t phase,
    uint16_t chirpIndex
);

uint16_t reconstructDriveValue(
    uint16_t sampleIndex
);

uint16_t readSensor(uint8_t pin);

void captureMeasurement();
void printMeasurementCsv();
float preMedian(uint8_t channel);
float windowLogRms(uint8_t channel, uint16_t window, const float centers[]);
float normalizedCorrelation(
    uint8_t responseChannel,
    uint16_t window,
    int8_t lag,
    const float centers[]
);
void extractModelFeatures(float output[]);
bool measurementQualityOk();
void calibrateEmptyBed();
float predictWeightRawKg();
void printWeightResult(float rawWeightKg);
void printHelp();


// ============================================================
// SETUP
// ============================================================

void setup() {

  Serial.begin(115200);

  const uint32_t waitStart = millis();

  while (
    !Serial &&
    (millis() - waitStart < 5000UL)
  ) {
    delay(10);
  }


  // ----------------------------------------------------------
  // ADC / DAC resolution
  // ----------------------------------------------------------

  analogReadResolution(ADC_BITS);
  analogWriteResolution(DAC_BITS);


  // ----------------------------------------------------------
  // Pins
  // ----------------------------------------------------------

  pinMode(DAC_PIN, OUTPUT);

  for (
    uint8_t ch = 0;
    ch < CHANNEL_COUNT;
    ch++
  ) {
    pinMode(SENSOR_PINS[ch], INPUT);
  }


  // ----------------------------------------------------------
  // Exciter OFF
  // ----------------------------------------------------------

  analogWrite(
    DAC_PIN,
    DAC_MID_VALUE
  );


  // ----------------------------------------------------------
  // Pre-compute sine LUT
  // ----------------------------------------------------------

  buildSineTable();


  // ----------------------------------------------------------
  // Pre-compute chirp phase increments
  // ----------------------------------------------------------

  setupChirpParameters();


  delay(500);


  Serial.println();
  Serial.println(
    F("==========================================")
  );
  Serial.println(
    F(" StayWeigh V3 - Calibrated Weight Inference")
  );
  Serial.println(
    F(" Arduino UNO R4 Minima")
  );
  Serial.println(
    F("==========================================")
  );

  printHelp();
}


// ============================================================
// LOOP
// ============================================================

void loop() {

  if (Serial.available() <= 0) {
    return;
  }

  char command = Serial.read();


  if (command == 'C' || command == 'c') {
    calibrateEmptyBed();
    printHelp();
  }

  else if (command == 'M' || command == 'm') {
    if (!emptyBedCalibrated) {
      Serial.println(F("#ERROR=EMPTY_BED_CALIBRATION_REQUIRED"));
      Serial.println(F("# Send C with an empty bed before M."));
    }
    else {
      captureMeasurement();
      if (measurementQualityOk()) {
        extractModelFeatures(featureBuffer);
        printWeightResult(predictWeightRawKg());
      }
    }
    printHelp();
  }

  else if (command == 'D' || command == 'd') {
    captureMeasurement();
    printMeasurementCsv();
    printHelp();
  }


  else if (
    command == 'H' ||
    command == 'h'
  ) {

    printHelp();
  }
}


// ============================================================
// EMBEDDED MODEL FEATURES / INFERENCE
// ============================================================

float preMedian(uint8_t channel) {
  uint16_t sorted[PRE_SAMPLES];
  for (uint16_t sample = 0; sample < PRE_SAMPLES; sample++) {
    sorted[sample] = adcData[channel][sample];
  }
  for (uint16_t i = 1; i < PRE_SAMPLES; i++) {
    const uint16_t value = sorted[i];
    int16_t j = static_cast<int16_t>(i) - 1;
    while (j >= 0 && sorted[j] > value) {
      sorted[j + 1] = sorted[j];
      j--;
    }
    sorted[j + 1] = value;
  }
  return 0.5f * static_cast<float>(
      sorted[PRE_SAMPLES / 2 - 1] + sorted[PRE_SAMPLES / 2]
  );
}


float centeredChirpValue(
    uint8_t channel,
    uint16_t chirpIndex,
    const float centers[]
) {
  return static_cast<float>(adcData[channel][PRE_SAMPLES + chirpIndex])
      - centers[channel];
}


float windowLogRms(uint8_t channel, uint16_t window, const float centers[]) {
  const uint16_t start = window * MODEL_WINDOW_SIZE;
  double squareSum = 0.0;
  for (uint16_t offset = 0; offset < MODEL_WINDOW_SIZE; offset++) {
    const float value = centeredChirpValue(channel, start + offset, centers);
    squareSum += static_cast<double>(value) * static_cast<double>(value);
  }
  const float power = static_cast<float>(squareSum / MODEL_WINDOW_SIZE);
  return 0.5f * logf(power + MODEL_FEATURE_EPSILON);
}


float normalizedCorrelation(
    uint8_t responseChannel,
    uint16_t window,
    int8_t lag,
    const float centers[]
) {
  const uint16_t start = window * MODEL_WINDOW_SIZE;
  const uint8_t absoluteLag = static_cast<uint8_t>(abs(lag));
  const uint16_t count = MODEL_WINDOW_SIZE - absoluteLag;
  const uint16_t referenceOffset = lag > 0 ? absoluteLag : 0;
  const uint16_t responseOffset = lag < 0 ? absoluteLag : 0;
  double referencePowerSum = 0.0;
  double responsePowerSum = 0.0;
  double crossSum = 0.0;
  for (uint16_t offset = 0; offset < count; offset++) {
    const float reference = centeredChirpValue(
        0, start + referenceOffset + offset, centers
    );
    const float response = centeredChirpValue(
        responseChannel, start + responseOffset + offset, centers
    );
    referencePowerSum += static_cast<double>(reference) * reference;
    responsePowerSum += static_cast<double>(response) * response;
    crossSum += static_cast<double>(reference) * response;
  }
  const float referencePower = static_cast<float>(referencePowerSum / count);
  const float responsePower = static_cast<float>(responsePowerSum / count);
  const float cross = static_cast<float>(crossSum / count);
  const float denominator = sqrtf(
      (referencePower + MODEL_FEATURE_EPSILON)
      * (responsePower + MODEL_FEATURE_EPSILON)
  );
  return denominator > 0.0f ? cross / denominator : 0.0f;
}


void extractModelFeatures(float output[]) {
  float centers[CHANNEL_COUNT];
  for (uint8_t channel = 0; channel < CHANNEL_COUNT; channel++) {
    centers[channel] = preMedian(channel);
  }

  constexpr uint16_t FEATURE_GROUP_SIZE = 3 * MODEL_WINDOW_COUNT;
  static_assert(
      MODEL_FEATURE_COUNT == 3 * FEATURE_GROUP_SIZE + 4 * MODEL_WINDOW_COUNT,
      "Generated model feature layout does not match firmware."
  );
  for (uint8_t channel = 1; channel < CHANNEL_COUNT; channel++) {
    for (uint16_t window = 0; window < MODEL_WINDOW_COUNT; window++) {
      const uint16_t index = (channel - 1) * MODEL_WINDOW_COUNT + window;
      output[index] = windowLogRms(channel, window, centers)
          - windowLogRms(0, window, centers);

      const float zeroLag = normalizedCorrelation(channel, window, 0, centers);
      output[FEATURE_GROUP_SIZE + index] = zeroLag;

      float maximumCorrelation = zeroLag;
      for (
        int8_t lag = -static_cast<int8_t>(MODEL_MAX_CORRELATION_LAG);
        lag <= static_cast<int8_t>(MODEL_MAX_CORRELATION_LAG);
        lag++
      ) {
        const float correlation = normalizedCorrelation(
            channel, window, lag, centers
        );
        if (fabsf(correlation) > fabsf(maximumCorrelation)) {
          maximumCorrelation = correlation;
        }
      }
      output[2 * FEATURE_GROUP_SIZE + index] = maximumCorrelation;
    }
  }

  for (uint8_t channel = 0; channel < CHANNEL_COUNT; channel++) {
    for (uint16_t window = 0; window < MODEL_WINDOW_COUNT; window++) {
      const uint16_t index = 3 * FEATURE_GROUP_SIZE
          + channel * MODEL_WINDOW_COUNT
          + window;
      output[index] = windowLogRms(channel, window, centers);
    }
  }
}


bool measurementQualityOk() {
  if (overrunFrames > 0) {
    Serial.print(F("#ERROR=SAMPLING_OVERRUN frames="));
    Serial.println(overrunFrames);
    return false;
  }

  constexpr uint16_t CLIP_MARGIN = 8;
  for (uint8_t channel = 0; channel < CHANNEL_COUNT; channel++) {
    for (uint16_t sample = 0; sample < TOTAL_SAMPLES; sample++) {
      const uint16_t value = adcData[channel][sample];
      if (value <= CLIP_MARGIN || value >= ADC_MAX_VALUE - CLIP_MARGIN) {
        Serial.print(F("#ERROR=ADC_CLIPPING channel="));
        Serial.println(channel + 1);
        return false;
      }
    }
  }
  return true;
}


void calibrateEmptyBed() {
  Serial.println(F("#CALIBRATION_START"));
  Serial.println(F("# Keep the bed completely empty."));
  for (uint16_t feature = 0; feature < MODEL_FEATURE_COUNT; feature++) {
    emptyBedFeatures[feature] = 0.0f;
  }
  for (uint8_t capture = 0; capture < CALIBRATION_CAPTURE_COUNT; capture++) {
    Serial.print(F("# calibration_capture="));
    Serial.println(capture + 1);
    captureMeasurement();
    if (!measurementQualityOk()) {
      emptyBedCalibrated = false;
      Serial.println(F("#CALIBRATION_FAILED"));
      return;
    }
    extractModelFeatures(featureBuffer);
    for (uint16_t feature = 0; feature < MODEL_FEATURE_COUNT; feature++) {
      emptyBedFeatures[feature] += featureBuffer[feature]
          / static_cast<float>(CALIBRATION_CAPTURE_COUNT);
    }
  }
  emptyBedCalibrated = true;
  Serial.println(F("#CALIBRATION_COMPLETE"));
}


float predictWeightRawKg() {
  float prediction = MODEL_BIAS_KG;
  for (uint16_t feature = 0; feature < MODEL_FEATURE_COUNT; feature++) {
    prediction += MODEL_WEIGHTS[feature]
        * (featureBuffer[feature] - emptyBedFeatures[feature]);
  }
  return prediction;
}


void printWeightResult(float rawWeightKg) {
  const float weightKg = constrain(
      rawWeightKg, MINIMUM_WEIGHT_KG, MAXIMUM_WEIGHT_KG
  );
  Serial.println(F("#START"));
  Serial.println(F("#STAYWEIGH_WEIGHT_V1"));
  Serial.println(F("#quality=PASS"));
  Serial.print(F("#measurement_id="));
  Serial.println(measurementId);
  Serial.print(F("#raw_weight_kg="));
  Serial.println(rawWeightKg, 3);
  Serial.print(F("#weight_kg="));
  Serial.println(weightKg, 3);
  Serial.print(F("#overrun_frames="));
  Serial.println(overrunFrames);
  Serial.print(F("#max_lateness_us="));
  Serial.println(maxLatenessUs);
  Serial.println(F("#END"));
}


// ============================================================
// BUILD SINE LOOKUP TABLE
// ============================================================

void buildSineTable() {

  for (
    uint16_t i = 0;
    i < SINE_TABLE_SIZE;
    i++
  ) {

    float phase =
        2.0f *
        PI *
        static_cast<float>(i) /
        static_cast<float>(SINE_TABLE_SIZE);

    float s = sinf(phase);

    sineTable[i] =
        static_cast<int16_t>(
          s * 32767.0f
        );
  }
}


// ============================================================
// SETUP CHIRP PHASE PARAMETERS
// ============================================================

void setupChirpParameters() {

  /*
    2^32
  */
  constexpr double PHASE_SCALE =
      4294967296.0;


  double startInc =
      (
        static_cast<double>(
          CHIRP_START_HZ
        ) /
        static_cast<double>(
          SAMPLE_RATE_HZ
        )
      ) *
      PHASE_SCALE;


  double endInc =
      (
        static_cast<double>(
          CHIRP_END_HZ
        ) /
        static_cast<double>(
          SAMPLE_RATE_HZ
        )
      ) *
      PHASE_SCALE;


  chirpStartPhaseInc =
      static_cast<uint32_t>(
        startInc
      );


  uint32_t endPhaseInc =
      static_cast<uint32_t>(
        endInc
      );


  chirpPhaseIncStep =
      (
        endPhaseInc -
        chirpStartPhaseInc
      ) /
      (
        CHIRP_SAMPLES - 1
      );
}


// ============================================================
// CREATE DAC VALUE
// ============================================================

uint16_t getDriveValue(
    uint32_t phase,
    uint16_t chirpIndex
) {

  /*
    phase 상위 8 bit를
    256-entry sine LUT index로 사용
  */

  uint8_t tableIndex =
      static_cast<uint8_t>(
        phase >> 24
      );


  int32_t sineValue =
      sineTable[tableIndex];


  // ----------------------------------------------------------
  // Fade envelope
  // Q15:
  // 0 ... 32767
  // ----------------------------------------------------------

  int32_t envelopeQ15 = 32767;


  if (
    chirpIndex <
    FADE_SAMPLES
  ) {

    envelopeQ15 =
        (
          static_cast<int32_t>(
            chirpIndex
          ) *
          32767L
        ) /
        FADE_SAMPLES;
  }


  else if (
    chirpIndex >=
    (
      CHIRP_SAMPLES -
      FADE_SAMPLES
    )
  ) {

    uint16_t remaining =
        (
          CHIRP_SAMPLES - 1
        ) -
        chirpIndex;

    envelopeQ15 =
        (
          static_cast<int32_t>(
            remaining
          ) *
          32767L
        ) /
        FADE_SAMPLES;
  }


  // ----------------------------------------------------------
  // Apply envelope
  // ----------------------------------------------------------

  int32_t fadedWave =
      (
        sineValue *
        envelopeQ15
      ) >> 15;


  // ----------------------------------------------------------
  // Apply DAC amplitude
  // ----------------------------------------------------------

  int32_t dacDelta =
      (
        static_cast<int32_t>(
          DAC_AMPLITUDE
        ) *
        fadedWave
      ) >> 15;


  int32_t dacValue =
      static_cast<int32_t>(
        DAC_MID_VALUE
      ) +
      dacDelta;


  // ----------------------------------------------------------
  // Clamp
  // ----------------------------------------------------------

  if (dacValue < 0) {
    dacValue = 0;
  }

  if (
    dacValue >
    DAC_MAX_VALUE
  ) {
    dacValue =
        DAC_MAX_VALUE;
  }


  return
      static_cast<uint16_t>(
        dacValue
      );
}


// ============================================================
// RECONSTRUCT DRIVE VALUE FOR CSV OUTPUT
// ============================================================

uint16_t reconstructDriveValue(
    uint16_t sampleIndex
) {

  /*
    PRE
  */
  if (
    sampleIndex <
    PRE_SAMPLES
  ) {

    return
        DAC_MID_VALUE;
  }


  uint16_t chirpEnd =
      PRE_SAMPLES +
      CHIRP_SAMPLES;


  /*
    POST
  */
  if (
    sampleIndex >=
    chirpEnd
  ) {

    return
        DAC_MID_VALUE;
  }


  /*
    Chirp index
  */

  uint16_t n =
      sampleIndex -
      PRE_SAMPLES;


  /*
    정확한 phase 재구성

    phase[n]
    =
    n * startIncrement
    +
    step * n(n-1)/2
  */

  uint64_t phase64 =
      static_cast<uint64_t>(n) *
      static_cast<uint64_t>(
        chirpStartPhaseInc
      );


  if (n > 0) {

    phase64 +=
        (
          static_cast<uint64_t>(
            chirpPhaseIncStep
          ) *
          static_cast<uint64_t>(n) *
          static_cast<uint64_t>(n - 1)
        ) /
        2ULL;
  }


  uint32_t phase =
      static_cast<uint32_t>(
        phase64
      );


  return
      getDriveValue(
        phase,
        n
      );
}


// ============================================================
// ADC READ
// ============================================================

uint16_t readSensor(
    uint8_t pin
) {

  if (
    USE_DUMMY_ADC_READ
  ) {

    /*
      ADC mux settling용 dummy read
    */
    analogRead(pin);
  }


  return
      analogRead(pin);
}


// ============================================================
// CAPTURE ONE MEASUREMENT
// ============================================================

void captureMeasurement() {

  measurementId++;

  overrunFrames = 0;
  maxLatenessUs = 0;
  captureDurationUs = 0;


  Serial.println();

  Serial.print(
    F("# Preparing measurement ")
  );

  Serial.println(
    measurementId
  );


  /*
    Exciter OFF
  */

  analogWrite(
    DAC_PIN,
    DAC_MID_VALUE
  );


  /*
    구조물 안정화
  */

  delay(300);


  /*
    ADC 초기 안정화
  */

  for (
    uint8_t repeat = 0;
    repeat < 10;
    repeat++
  ) {

    for (
      uint8_t ch = 0;
      ch < CHANNEL_COUNT;
      ch++
    ) {

      analogRead(
        SENSOR_PINS[ch]
      );
    }
  }


  Serial.flush();

  delay(20);


  // ----------------------------------------------------------
  // Chirp generator state
  // ----------------------------------------------------------

  uint32_t phase = 0;

  uint32_t phaseIncrement =
      chirpStartPhaseInc;


  // ----------------------------------------------------------
  // Capture schedule
  // ----------------------------------------------------------

  uint32_t scheduledStartUs =
      micros() +
      2000UL;

  uint32_t nextSampleUs =
      scheduledStartUs;


  // ----------------------------------------------------------
  // MAIN CAPTURE LOOP
  // ----------------------------------------------------------

  for (
    uint16_t sample = 0;
    sample < TOTAL_SAMPLES;
    sample++
  ) {

    uint16_t driveValue =
        DAC_MID_VALUE;


    // --------------------------------------------------------
    // PRE
    // --------------------------------------------------------

    if (
      sample <
      PRE_SAMPLES
    ) {

      driveValue =
          DAC_MID_VALUE;
    }


    // --------------------------------------------------------
    // CHIRP
    // --------------------------------------------------------

    else if (
      sample <
      (
        PRE_SAMPLES +
        CHIRP_SAMPLES
      )
    ) {

      uint16_t chirpIndex =
          sample -
          PRE_SAMPLES;


      driveValue =
          getDriveValue(
            phase,
            chirpIndex
          );


      /*
        다음 샘플 phase 준비
      */

      phase +=
          phaseIncrement;

      phaseIncrement +=
          chirpPhaseIncStep;
    }


    // --------------------------------------------------------
    // POST
    // --------------------------------------------------------

    else {

      driveValue =
          DAC_MID_VALUE;
    }


    // --------------------------------------------------------
    // WAIT UNTIL SAMPLE TIME
    // --------------------------------------------------------

    while (
      static_cast<int32_t>(
        micros() -
        nextSampleUs
      ) < 0
    ) {
      // busy wait
    }


    uint32_t actualStartUs =
        micros();


    uint32_t latenessUs =
        actualStartUs -
        nextSampleUs;


    if (
      latenessUs >
      maxLatenessUs
    ) {

      maxLatenessUs =
          latenessUs;
    }


    if (
      latenessUs >=
      SAMPLE_PERIOD_US
    ) {

      overrunFrames++;
    }


    // --------------------------------------------------------
    // DRIVE
    // --------------------------------------------------------

    analogWrite(
      DAC_PIN,
      driveValue
    );


    // --------------------------------------------------------
    // ADC
    // --------------------------------------------------------

    adcData[0][sample] =
        readSensor(A1);

    adcData[1][sample] =
        readSensor(A2);

    adcData[2][sample] =
        readSensor(A3);

    adcData[3][sample] =
        readSensor(A4);


    nextSampleUs +=
        SAMPLE_PERIOD_US;
  }


  // ----------------------------------------------------------
  // END
  // ----------------------------------------------------------

  captureDurationUs =
      micros() -
      scheduledStartUs;


  analogWrite(
    DAC_PIN,
    DAC_MID_VALUE
  );


  delay(100);


  Serial.println(
    F("# Capture complete")
  );
}


// ============================================================
// OUTPUT CSV
// ============================================================

void printMeasurementCsv() {

  uint16_t fullMin[CHANNEL_COUNT];
  uint16_t fullMax[CHANNEL_COUNT];

  uint16_t preMin[CHANNEL_COUNT];
  uint16_t preMax[CHANNEL_COUNT];


  for (
    uint8_t ch = 0;
    ch < CHANNEL_COUNT;
    ch++
  ) {

    fullMin[ch] =
        ADC_MAX_VALUE;

    fullMax[ch] =
        0;

    preMin[ch] =
        ADC_MAX_VALUE;

    preMax[ch] =
        0;
  }


  // ----------------------------------------------------------
  // Full measurement stats
  // ----------------------------------------------------------

  for (
    uint16_t sample = 0;
    sample < TOTAL_SAMPLES;
    sample++
  ) {

    for (
      uint8_t ch = 0;
      ch < CHANNEL_COUNT;
      ch++
    ) {

      uint16_t value =
          adcData[ch][sample];


      if (
        value <
        fullMin[ch]
      ) {

        fullMin[ch] =
            value;
      }


      if (
        value >
        fullMax[ch]
      ) {

        fullMax[ch] =
            value;
      }
    }
  }


  // ----------------------------------------------------------
  // PRE-noise stats
  // ----------------------------------------------------------

  for (
    uint16_t sample = 0;
    sample < PRE_SAMPLES;
    sample++
  ) {

    for (
      uint8_t ch = 0;
      ch < CHANNEL_COUNT;
      ch++
    ) {

      uint16_t value =
          adcData[ch][sample];


      if (
        value <
        preMin[ch]
      ) {

        preMin[ch] =
            value;
      }


      if (
        value >
        preMax[ch]
      ) {

        preMax[ch] =
            value;
      }
    }
  }


  // ----------------------------------------------------------
  // Clipping
  // ----------------------------------------------------------

  constexpr uint16_t CLIP_MARGIN = 8;

  bool clippingDetected =
      false;


  for (
    uint8_t ch = 0;
    ch < CHANNEL_COUNT;
    ch++
  ) {

    if (
      fullMin[ch] <=
      CLIP_MARGIN
      ||
      fullMax[ch] >=
      (
        ADC_MAX_VALUE -
        CLIP_MARGIN
      )
    ) {

      clippingDetected =
          true;
    }
  }


  // ----------------------------------------------------------
  // HEADER
  // ----------------------------------------------------------

  Serial.println();

  Serial.println(
    F("#START")
  );

  Serial.println(
    F("#STAYWEIGH_RAW_CAPTURE_V3")
  );


  Serial.print(
    F("#measurement_id=")
  );
  Serial.println(
    measurementId
  );


  Serial.print(
    F("#sample_rate_hz=")
  );
  Serial.println(
    SAMPLE_RATE_HZ
  );


  Serial.print(
    F("#sample_period_us=")
  );
  Serial.println(
    SAMPLE_PERIOD_US
  );


  Serial.print(
    F("#total_samples=")
  );
  Serial.println(
    TOTAL_SAMPLES
  );


  Serial.print(
    F("#pre_samples=")
  );
  Serial.println(
    PRE_SAMPLES
  );


  Serial.print(
    F("#chirp_samples=")
  );
  Serial.println(
    CHIRP_SAMPLES
  );


  Serial.print(
    F("#post_samples=")
  );
  Serial.println(
    POST_SAMPLES
  );


  Serial.print(
    F("#chirp_start_hz=")
  );
  Serial.println(
    CHIRP_START_HZ,
    2
  );


  Serial.print(
    F("#chirp_end_hz=")
  );
  Serial.println(
    CHIRP_END_HZ,
    2
  );


  Serial.println(
    F("#chirp_duration_sec=0.900")
  );


  Serial.println(
    F("#measurement_duration_sec=1.000")
  );


  Serial.print(
    F("#dac_mid=")
  );
  Serial.println(
    DAC_MID_VALUE
  );


  Serial.print(
    F("#dac_amplitude=")
  );
  Serial.println(
    DAC_AMPLITUDE
  );


  Serial.print(
    F("#capture_duration_us=")
  );
  Serial.println(
    captureDurationUs
  );


  Serial.print(
    F("#overrun_frames=")
  );
  Serial.println(
    overrunFrames
  );


  Serial.print(
    F("#max_lateness_us=")
  );
  Serial.println(
    maxLatenessUs
  );


  Serial.print(
    F("#clipping_detected=")
  );
  Serial.println(
    clippingDetected ?
    1 : 0
  );


  Serial.print(
    F("#dummy_adc_read=")
  );
  Serial.println(
    USE_DUMMY_ADC_READ ?
    1 : 0
  );


  Serial.println(
    F("#A1=REFERENCE_PIEZO")
  );

  Serial.println(
    F("#A2=SENSOR_1")
  );

  Serial.println(
    F("#A3=SENSOR_2")
  );

  Serial.println(
    F("#A4=SENSOR_3")
  );


  // ----------------------------------------------------------
  // Channel stats
  // ----------------------------------------------------------

  for (
    uint8_t ch = 0;
    ch < CHANNEL_COUNT;
    ch++
  ) {

    Serial.print(
      F("#channel_")
    );

    Serial.print(
      ch + 1
    );

    Serial.print(
      F("_min=")
    );

    Serial.println(
      fullMin[ch]
    );


    Serial.print(
      F("#channel_")
    );

    Serial.print(
      ch + 1
    );

    Serial.print(
      F("_max=")
    );

    Serial.println(
      fullMax[ch]
    );


    Serial.print(
      F("#channel_")
    );

    Serial.print(
      ch + 1
    );

    Serial.print(
      F("_peak_to_peak=")
    );

    Serial.println(
      fullMax[ch] -
      fullMin[ch]
    );


    /*
      중요한 PRE 노이즈
    */

    Serial.print(
      F("#channel_")
    );

    Serial.print(
      ch + 1
    );

    Serial.print(
      F("_pre_min=")
    );

    Serial.println(
      preMin[ch]
    );


    Serial.print(
      F("#channel_")
    );

    Serial.print(
      ch + 1
    );

    Serial.print(
      F("_pre_max=")
    );

    Serial.println(
      preMax[ch]
    );


    Serial.print(
      F("#channel_")
    );

    Serial.print(
      ch + 1
    );

    Serial.print(
      F("_pre_peak_to_peak=")
    );

    Serial.println(
      preMax[ch] -
      preMin[ch]
    );
  }


  // ----------------------------------------------------------
  // CSV HEADER
  // ----------------------------------------------------------

  Serial.println(
    F(
      "index,"
      "time_us,"
      "drive_dac,"
      "a1_reference,"
      "a2_sensor1,"
      "a3_sensor2,"
      "a4_sensor3"
    )
  );


  // ----------------------------------------------------------
  // CSV DATA
  // ----------------------------------------------------------

  for (
    uint16_t sample = 0;
    sample < TOTAL_SAMPLES;
    sample++
  ) {

    uint32_t relativeTimeUs =
        static_cast<uint32_t>(
          sample
        ) *
        SAMPLE_PERIOD_US;


    Serial.print(
      sample
    );

    Serial.print(',');


    Serial.print(
      relativeTimeUs
    );

    Serial.print(',');


    Serial.print(
      reconstructDriveValue(
        sample
      )
    );

    Serial.print(',');


    Serial.print(
      adcData[0][sample]
    );

    Serial.print(',');


    Serial.print(
      adcData[1][sample]
    );

    Serial.print(',');


    Serial.print(
      adcData[2][sample]
    );

    Serial.print(',');


    Serial.println(
      adcData[3][sample]
    );
  }


  Serial.println(
    F("#END")
  );

  Serial.println();
}


// ============================================================
// HELP
// ============================================================

void printHelp() {

  Serial.println();

  Serial.println(
    F("Commands:")
  );

  Serial.println(
    F("  C : Calibrate empty bed (3 captures)")
  );

  Serial.println(
    F("  M : Measure weight (requires C first)")
  );

  Serial.println(
    F("  D : Capture one raw CSV measurement")
  );

  Serial.println(
    F("  H : Show help")
  );


  Serial.println();

  Serial.println(
    F("Configuration:")
  );

  Serial.println(
    F("  Sampling : 2000 Hz")
  );

  Serial.println(
    F("  PRE      : 0.05 sec")
  );

  Serial.println(
    F("  CHIRP    : 0.90 sec")
  );

  Serial.println(
    F("  POST     : 0.05 sec")
  );

  Serial.println(
    F("  Chirp    : 80 -> 700 Hz")
  );

  Serial.println(
    F("  DAC Amp  : 60")
  );


  Serial.println();

  Serial.println(
    F("Pins:")
  );

  Serial.println(
    F("  A0 : DAC -> amplifier")
  );

  Serial.println(
    F("  A1 : reference piezo")
  );

  Serial.println(
    F("  A2 : sensor piezo 1")
  );

  Serial.println(
    F("  A3 : sensor piezo 2")
  );

  Serial.println(
    F("  A4 : sensor piezo 3")
  );


  Serial.println();

  Serial.println(
    F("Ready. Send C, then M.")
  );

  Serial.println();
}
