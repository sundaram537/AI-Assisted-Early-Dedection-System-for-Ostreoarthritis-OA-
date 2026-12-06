# Multimodal AI-Based Early Osteoarthritis (OA) Risk Screening System

> **Research & Engineering Prototype Notice**  
> This repository contains an experimental multimodal research prototype for Knee Osteoarthritis (KOA) screening and longitudinal symptom forecasting. It combines wearable IMU/piezoelectric sensing on ESP32, MediaPipe 2D gait biomechanics, and OAI-based WOMAC questionnaire modeling. **It is not a clinically validated diagnostic device and must not be used for medical diagnosis or treatment decisions.**

---

## Table of Contents
- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Hardware & Embedded Firmware](#hardware--embedded-firmware)
- [Machine Learning Tracks & Audit Results](#machine-learning-tracks--audit-results)
  - [Track 1 — Pose-Detection Quality Baseline](#track-1--pose-detection-quality-baseline)
  - [Track 2 — Wearable IMU Sensor Classification](#track-2--wearable-imu-sensor-classification)
  - [Track 3 — 2D Video Knee Gait Biomechanics](#track-3--2d-video-knee-gait-biomechanics)
  - [Track 4 — Longitudinal WOMAC Questionnaire Forecasting](#track-4--longitudinal-womac-questionnaire-forecasting)
- [Saved Model Artifacts](#saved-model-artifacts)
- [Frontend Prototype & Hardware Testing Evidence](#frontend-prototype--hardware-testing-evidence)
- [Setup & Usage](#setup--usage)
- [Known Limitations & Prioritised Next Steps](#known-limitations--prioritised-next-steps)
- [License](#license)

---

## Project Overview

This project explores low-cost, portable, non-invasive screening indicators for early Knee Osteoarthritis (KOA) aimed at supporting primary healthcare workers and community screening camps. Rather than relying on a single modality, the codebase investigates four complementary signals:

1. **Wearable Motion & Vibration Sensing (ESP32):** Dual thigh/shank MPU6050 IMUs for knee flexion tracking and a patellar piezoelectric sensor with on-device FFT vibration analysis.
2. **2D Computer-Vision Gait Analysis (MediaPipe Pose):** Frame-by-frame hip–knee–ankle kinematics, observed knee flexion range, trunk inclination, heuristic step timing, and bilateral gait-feature classification.
3. **Wearable IMU Sequence Classification:** 144 statistical and first-difference features across 12 IMU channels during walking and stair climbing.
4. **Longitudinal WOMAC Symptom Forecasting (OAI):** XGBoost regression pipelines built on Osteoarthritis Initiative (OAI) data to compute current WOMAC domain scores (`0–96`) and forecast next-visit symptom totals.

A rigorous confounding and data-leakage audit across all three movement/vision ML tracks is documented in [OA_ML_Overall_Results_Report.pdf](results/model_evaluation/OA_ML_Overall_Results_Report.pdf).

---

## System Architecture

```text
+-------------------------------------------------------------------------+
|                          1. DATA ACQUISITION                            |
|  - Dual MPU6050 (0x68 thigh, 0x69 shank) -> ESP32 I2C @ 20 Hz CSV       |
|  - Piezoelectric disc (GPIO 34 ADC) -> ESP32 1000 Hz / 1024-pt FFT      |
|  - Side-view / walking video -> OpenCV + MediaPipe Pose (complexity=2)  |
|  - 24-item WOMAC questionnaire + demographics (Pain, Stiffness, Func.)  |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                   2. FEATURE EXTRACTION & AUDITING                      |
|  - Video: continuous >= 2.0 s knee-angle segments (22 bilateral feats)  |
|  - IMU: 12 channels x 12 stats/diff features (144 sensor-only feats)    |
|  - WOMAC: 24 OAI items (0-4) + domain sums (Pain/Stiffness/Function)    |
|  - Audits: label consistency, zero-padding, Age/BMI & FPS confounding   |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                   3. ML MODELS & EXPERIMENTAL OUTPUTS                   |
|  - Vision Model 2: Bilateral Gait RBF SVM (Healthy/Early/Mod/Severe)    |
|  - Sensor Model V2: Balanced Logistic Regression (Bad/Healthy/Moderate) |
|  - WOMAC Model: XGBoost next-visit & delta score regressors (0-96)      |
|  - Late multimodal fusion: planned in machine_learning/risk_fusion/     |
+-------------------------------------------------------------------------+
```

---

## Repository Structure

```text
AI-Assisted-Early-Dedection-System-for-Ostreoarthritis-OA-/
├── gait_analysis_corrected.py           # Standalone MediaPipe 3D world-landmark gait prototype
├── LICENSE                              # MIT License (2026 sundaram537)
├── README.md                            # Project documentation
├── Recording 2026-10-22 230644 .zip     # Archived sample demo recording (.mp4 inside)
│
├── hardware/
│   ├── circuit_diagrams/
│   │   ├── hardware complete setup.jpeg # Assembled knee-brace prototype photo
│   │   ├── hardware schematic.jpeg      # ESP32 + TP4056 + LDO + dual MPU6050 schematic
│   │   └── MPU6050 sensor connection.jpeg
│   ├── mpu6050/
│   │   └── KNEE_ANGLE 1.ino             # Dual-MPU6050 complementary-filter knee tracker
│   └── piezoelectric/
│       └── pizoelectric_sensor.ino      # 1 kHz ADC + 1024-pt Hann FFT vibration analyzer
│
├── machine_learning/
│   ├── model file/                      # 9 serialized scikit-learn .pkl model & metadata files
│   ├── sensor&video_analysis/           # 102 Python scripts for Tracks 1-3 + requirements*.txt
│   ├── womac_questionnaire/             # 20 Python scripts for Track 4 (OAI WOMAC forecasting)
│   └── risk_fusion/                     # Planned multimodal late-fusion module (currently empty)
│
├── results/
│   ├── hardware_testing/                # Serial outputs, rig photo, and hardware test video
│   ├── model_evaluation/
│   │   └── OA_ML_Overall_Results_Report.pdf  # Consolidated 7-page benchmark & audit report
│   └── sample_reports/                  # Reserved for generated screening reports (empty)
│
├── software/
│   ├── frontend/
│   │   ├── ml accurecy.jpeg             # UI screenshot: Sensor Model 1 & Vision Model 2 outputs
│   │   └── womac ml.jpeg                # UI screenshot: Patient info & WOMAC domain breakdown
│   └── backend/                         # Reserved for backend service code (currently empty)
│
├── demo/                                # Reserved for demo assets (currently empty)
└── documentation/                       # Reserved for extended docs (currently empty)
```

> **Note on Ignored/External Files:** Raw clinical/sensor datasets (`datasets/`, `data/raw/`, `data/processed/`), intermediate CSV/PNG evaluation folders, and trained `.joblib` WOMAC bundles are not committed to this repository.

---

## Hardware & Embedded Firmware

### 1. Dual MPU6050 Knee Flexion Tracker
**Firmware:** [KNEE_ANGLE 1.ino](hardware/mpu6050/KNEE_ANGLE%201.ino) | **Schematic:** [hardware schematic.jpeg](hardware/circuit_diagrams/hardware%20schematic.jpeg)

| Parameter | Specification |
|---|---|
| Microcontroller | ESP32 DevKit (`SDA = GPIO 21`, `SCL = GPIO 22`, I²C `100 kHz`) |
| Thigh IMU | MPU6050 at I²C address `0x68` (`AD0 -> GND`) |
| Shank IMU | MPU6050 at I²C address `0x69` (`AD0 -> +3.3V`) |
| Sensor Ranges | Accelerometer `±2g` (`16384 LSB/g`), Gyroscope `±250 °/s` (`131 LSB/(°/s)`) |
| Sampling Rate | `20 Hz` (`SAMPLE_INTERVAL_MS = 50`) |
| Calibration | 1,000 stationary straight-leg samples for gyro bias & initial reference angle |
| Angle Estimation | Complementary filter: `0.98 * (angle + gyro_y * dt) + 0.02 * accel_angle` |
| Power Stage | 3.7V Li-ion (`BT1`) → `TP4056` USB charger/protection → `3.3V / 0.5A` LDO + `GPIO 2` LED |
| Serial Output (`115200` baud) | 18-column CSV: `ESP32_Time_ms`, 6-axis Thigh, 6-axis Shank, `Thigh_Angle`, `Shank_Angle`, `Relative_Angle`, `Knee_Flexion`, `Max_Flexion` |

### 2. Piezoelectric Knee Vibration Sensor
**Firmware:** [pizoelectric_sensor.ino](hardware/piezoelectric/pizoelectric_sensor.ino)

| Parameter | Specification |
|---|---|
| Analog Input | `GPIO 34` (`12-bit` ADC, `ADC_11db` attenuation) |
| Acquisition Window | `1000 Hz` sampling rate (`1000 µs` interval), `N = 1024` samples (~1.024 s/window) |
| Spectral Processing | DC mean removal, Hann window, in-place 1024-point radix-2 FFT, `5–80 Hz` band |
| Time-Domain Features (8) | Peak Amplitude, Peak-to-Peak, RMS, MAV, Std Dev, Signal Energy, Crest Factor, Pearson Kurtosis |
| Frequency-Domain Features (3) | Dominant Frequency (Hz), Spectral Centroid (Hz), Window-Normalized Band Power (`5–80 Hz`) |
| Event Detection | Hysteretic crossing counter (`EVENT_THRESHOLD = 30.0` ADC counts, `0.5x` reset) |

---

## Machine Learning Tracks & Audit Results

All metrics below are taken directly from the consolidated evaluation in [OA_ML_Overall_Results_Report.pdf](results/model_evaluation/OA_ML_Overall_Results_Report.pdf) (dated `2026-12-06`). **Baseline** denotes the majority-class rate for that evaluation unit, and all splits use participant-grouped validation (`StratifiedGroupKFold` or participant holdout) so recordings from the same individual never span train and test sets.

### Consolidated Benchmark Summary

| Track / Experiment | Model | Eval Unit (`n`) | Baseline | Accuracy (95% CI) | Macro F1 | Status & Confounding Audit |
|---|---|---|---:|---:|---:|---|
| **T1 Pose quality** | Logistic Regression | Test records (`32`) | 37.5% | **50.0%** (34–66%) | 0.447 | Weak; landmark visibility ≠ kinematics |
| **T1 Pose quality (tuned)** | Tuned LR (`C=100`) | Test records (`32`) | 37.5% | 43.8% | 0.381 | Overfit to CV (CV F1 0.367) |
| **T2 IMU sensors (V2)** | Balanced LR | Unseen participants (`29`) | 34.5% | **41.4%** (26–59%) | 0.407 | Audited; sensor-only (weak genuine signal) |
| **T2 IMU sensors (V2 CV)** | Balanced LR | Participants (`141`) | 35.5% | 38.3% | 0.384 | Audited; 0 label mismatches, no demographics |
| **T2 Leakage Control** | Logistic Regression (Age+BMI only) | Train CV (`120`) | 35.0% | 98.3% | 0.983 | **Demographic leakage** (`age = label`; excluded) |
| **T3 Video 4-class (OOF)** | Bilateral RBF SVM | Videos (`111`) | 36.0% | **76.6%** (68–83%) | 0.738 | Strong Moderate/Severe; mixed FPS (30 vs 50) |
| **T3 Video 4-class (Participants)** | Bilateral RBF SVM | Participants (`39`) | 33.3% | **76.9%** (62–87%) | 0.707 | Early-KOA recall only **12.5%** (1/8) |
| **T3 Binary KOA Screen** | Bilateral LR (20-rep CV) | Participants (`39`) | 66.7% | 96.8% ± 1.8% | 0.965 | **Inflated:** FPS & duration protocol confound |
| **T3 Metadata-Only Control** | Random Forest (`fps` + `duration` + `seq`) | Participants (`72`) | 62.5% | 98.6% (93–100%) | 0.985 | **Protocol confounding proof** (no joint angles) |

---

### Track 1 — Pose-Detection Quality Baseline
- **Scripts:** `prepare_data.py`, `train_models.py`, `tune_models.py`, `shap_analysis.py`, `predict_from_video.py` in `machine_learning/sensor&video_analysis/`
- **Cohort & Features:** 159 video summaries across 80 participants (`59 Healthy`, `30 Early`, `40 Moderate`, `30 Severe`; `127 train / 32 test` split) using 5 sampled frames per video and 10–15 MediaPipe landmark visibility/detection metrics.
- **Findings:** Baseline Logistic Regression achieved `50.0%` test accuracy (`16/32`, Macro F1 `0.447`). At participant level (`n=16`), probability averaging also scored `50.0%` with `Severe F1 = 0.00`. SHAP and logistic coefficients (`Spearman ρ = 0.733, p = 0.016`) confirmed the model relied on camera-framing visibility (`right_hip_visibility`, `detection_rate`, `left_hip_visibility`), motivating Tracks 2 and 3.

### Track 2 — Wearable IMU Sensor Classification
- **Scripts:** `extract_sensor_features.py`, `create_sensor_source_quality_report.py`, `create_label_consistent_sensor_dataset.py`, `split_label_consistent_sensor.py`, `train_sensor_models_v2.py`, `evaluate_final_sensor_model.py`, `compare_sensor_demographics.py`
- **Data & Audits:**
  - Started with 150 participants across `Walking` and `Climbing` tasks (`21,000` windows, `12` sensor channels × `12` statistical/first-difference features = `144` features).
  - **Zero-padding audit:** Excluded 150 `Walking` windows with spurious zeros in channels 7, 8, 9, and 11 → `20,850` clean windows.
  - **Label-consistency audit:** Found 37 participants with cross-file discrepancies (34 age, 35 BMI, and 9 health-label mismatches) → removed the 9 label-mismatched participants → **141 participants** (`112` train / `29` unseen test).
  - **Demographic-leakage audit:** Age bands did not overlap across cohorts (`Healthy: 18–35`, `Moderate: 37–53`, `Bad: 54–78`). `Age + BMI` alone scored `98.3%` in 5-fold group CV (`n=120`), while `Sensor + Age&BMI` scored `92.1%` and `Sensor only` scored `41.1%`. Both `Age` and `BMI` are strictly excluded from all sensor models.
- **Findings:** Audited **Balanced Logistic Regression (Model V2)** achieved **41.4% accuracy** (`12/29` unseen test participants, Macro F1 `0.407`; `43.1%` across 58 participant-activity pairs). Fold-to-fold CV variance is high and the `Bad` class is weakest (`F1 = 0.222`), indicating a genuine but weak signal unsuitable for standalone diagnosis.

### Track 3 — 2D Video Knee Gait Biomechanics
- **Standalone Gait Script:** [gait_analysis_corrected.py](gait_analysis_corrected.py) — Computes 3D world-landmark knee angles/flexion (`VISIBILITY_THRESHOLD = 0.65`, `EMA_ALPHA = 0.30`), observed flexion range, trunk inclination, pelvic hip-height asymmetry proxy, heuristic heel-contact peaks, cadence, and calibrated metric step length/speed when `PIXELS_PER_METER` is set.
- **ML Pipeline Scripts:** `prepare_full_inventory_video_datasets.py`, `evaluate_full_inventory_video_models.py`, `evaluate_participant_level_models.py`, `evaluate_direction_averaging.py`, `evaluate_binary_koa_screening.py`, `repeated_binary_koa_validation.py`, `test_recording_metadata_confounding.py`, `save_final_video_model.py`, `predict_from_gait_video.py`
- **Extraction & Features:** Processed 159 of 160 inventory videos (`NM Healthy 15, Right_to_Left` unreadable). Extracted 2D hip–knee–ankle angles (visibility ≥ `0.50`) over continuous valid segments ≥ `2.0 s`, yielding `139` Left (`86.9%`), `123` Right (`76.9%`), and `111` Bilateral (`69.4%`) valid recordings. Computed 10 kinematic descriptors per knee (`mean`, `median`, `std`, `min`, `max`, `p05`, `p95`, `robust_range`, `mean_abs_change`, `change_std`) plus `left_right_mean_difference` and `left_right_std_difference` (`22` bilateral features).
- **4-Class Severity Findings (`Healthy / Early / Moderate / Severe`):**
  - **Bilateral RBF SVM (Video OOF, `n=111`, 72 groups):** `76.6%` accuracy, `73.9%` balanced accuracy, `0.738` Macro F1 (`Healthy F1 0.914`, `Severe F1 0.909`, `Early F1 0.488`).
  - **Bilateral RBF SVM (Participants, `n=39`):** `76.9%` accuracy (`79.5%` on `Left_to_Right` direction only, `Severe F1 100%`), but **Early-KOA recall is only `12.5%` (`1/8`)** in direction-averaged/RTL bilateral setups. Left-knee participant SVM achieved the highest Early-KOA recall (`61.5%`, `8/13`, overall acc `67.7%`, `n=62`).
- **Binary Screening Confounding Audit (`Healthy` vs `KOA`):**
  - Bilateral Logistic Regression reached `96.8% ± 1.8%` accuracy (`ROC-AUC 0.998`) in 20-repeat CV (`n=39`).
  - However, protocol audit revealed **`86.4%` of Healthy videos were recorded at 30 FPS (`4.87 s` mean)** while **`98.0%` of KOA videos were recorded at 50 FPS (`10.44 s` mean)**, with zero duration overlap at 50 FPS (`3.96–5.50 s` vs `6.06–24.58 s`).
  - Furthermore, `mean_abs_change` was calculated per frame without multiplying by FPS (~`1.67×` larger step at 30 FPS than 50 FPS at identical angular velocity). A metadata-only Random Forest (`fps`, `duration`, `sequence`) scored **`98.6%–98.7%`** (`AUC 0.982–1.000`), proving the binary score is protocol-confounded. FPS-invariant amplitude features (`robust_range`: Healthy ~`55°` vs KOA ~`40°`, `std`: `18°` vs `13°`, `p05`: `123°` vs `136°`) require re-validation after uniform temporal resampling.

### Track 4 — Longitudinal WOMAC Questionnaire Forecasting
- **Scripts:** `machine_learning/womac_questionnaire/` (`prepare_data.py`, `score_current.py`, `train_model.py`, `tune_model.py`, `train_delta_model.py`, `predict.py`, `compare_baseline.py`, `evaluate_baseline.py`, `evaluate_tuned_model.py`, `paired_bootstrap_comparison.py`, `check_dataset.py`, `verify_longitudinal_pairs.py`, `severe_transition_analysis.py`, `severe_model_comparison.py`, `visit_gap_analysis.py`, `extreme_case_audit.py`)
- **Data & Task:** Uses OAI files (`oai_koos_womac01.csv`, `oai_enrollee01.csv`) in long per-participant, per-visit, per-knee format (`cleaned_womac_long.csv`) and constructs consecutive chronological pairs (`longitudinal_womac_pairs.csv`, requiring ≥ `18/24` current items answered). Predicts the **next recorded visit's total WOMAC score (`0–96`)** rather than circularly recomputing the current score.
- **Models & Features:**
  - `score_current.py`: Computes current Pain (`0–20`), Stiffness (`0–8`), Physical Function (`0–68`), and Total WOMAC (`0–96`) from 24 OAI items (`0–4`).
  - `train_model.py`: Baseline `XGBRegressor` on `age_years`, `sex`, `knee_side`, and 24 item scores using participant-level `GroupShuffleSplit` (`test_size=0.20`, `random_state=42`).
  - `tune_model.py`: Adds 5 engineered current-visit summary features (`current_pain`, `current_stiffness`, `current_function`, `current_total`, `current_answered_items`) and runs 5-fold `GroupKFold` `RandomizedSearchCV` (`n_iter=30`, optimizing `neg_mean_absolute_error`).
  - `train_delta_model.py`: Forecasts longitudinal score change (`delta`) and evaluates against the naive current-score persistence baseline and severe-transition subsets via paired participant-level bootstrap (`paired_bootstrap_comparison.py`).

---

## Saved Model Artifacts

The `machine_learning/model file/` directory contains 9 serialized `.pkl` artifacts from Tracks 1–3:

| Artifact (`machine_learning/model file/`) | Track & Algorithm | Training Scope | Validated Result | Caveat |
|---|---|---|---|---|
| [best_model.pkl](machine_learning/model%20file/best_model.pkl) | T1 Logistic Regression | 127 records, 10–15 pose features | `50.0%` (`n=32`) | Experimental; visibility ≠ kinematics |
| [best_tuned_model.pkl](machine_learning/model%20file/best_tuned_model.pkl) | T1 Tuned LR (`C=100`) | 127 records, GridSearchCV | `43.8%` (`n=32`) | Overfit; outperformed by baseline |
| [best_sensor_model.pkl](machine_learning/model%20file/best_sensor_model.pkl) | T2 v1 Logistic Regression | 16,690 windows (`120` train), 144 feats | `28.1%` seq / `25.0%` activity | Trained prior to 9-subject label cleanup |
| `sensor_feature_columns.pkl` / `sensor_label_encoder.pkl` | T2 v1 metadata | 144 channel feature names & classes | — | Companion metadata for v1 sensor pipeline |
| [final_sensor_model.pkl](machine_learning/model%20file/final_sensor_model.pkl) | T2 V2 Balanced LR | 15,580 windows (`112` consistent subjects) | `41.4%` (`n=29`) | Cleanest IMU model; modest signal |
| [final_video_gait_bilateral_svm.pkl](machine_learning/model%20file/final_video_gait_bilateral_svm.pkl) | T3 RBF SVM (`C=1`, balanced) | 111 bilateral videos, 22 features | `76.6%` video / `76.9%` participants | Fit on all 111 bilateral clips; mixed FPS; Early recall `12.5%` |
| `final_video_gait_classes.pkl` / `final_video_gait_feature_columns.pkl` | T3 metadata | 4 classes & 22 feature names | — | Companion metadata for Vision Model 2 |

---

## Frontend Prototype & Hardware Testing Evidence

- **Frontend UI Mockups / Prototypes (`software/frontend/`):**
  - [ml accurecy.jpeg](software/frontend/ml%20accurecy.jpeg): Side-by-side prediction cards for **Sensor Model 1** (144 features; `Bad / Healthy / Moderate` scores) and **Vision Model 2 - Bilateral Gait SVM** (22 features; `Early / Healthy / Moderate / Severe` scores + Video Quality metrics: FPS, total frames, valid bilateral frames, valid interval duration), with explicit non-diagnostic disclaimers.
  - [womac ml.jpeg](software/frontend/womac%20ml.jpeg): Patient assessment card displaying demographics (`Patient ID`, `Assessment Date`, `Sex`, `Age`, `Occupation`), right/left knee **Current WOMAC Scores (`/96`)**, and Pain (`/20`), Stiffness (`/8`), and Physical Function (`/68`) domain table.
  - *Note:* The frontend/backend web application source code is not yet committed under `software/backend/` or `software/frontend/`.
- **Hardware Bench & Brace Testing (`results/hardware_testing/`):**
  - [hardware complete setup.jpeg](results/hardware_testing/hardware%20complete%20setup.jpeg): Knee-brace rig mounting the ESP32 DevKit, dual MPU6050 modules, patellar piezoelectric disc, breadboards, and battery pack.
  - [MPU6050 SENSOR output.png](results/hardware_testing/MPU6050%20SENSOR%20output.png): Live serial readout showing thigh/shank accelerometer & gyroscope values, orientations, relative knee angle, knee flexion, and max flexion/ROM.
  - [pizoelectric sensor output.jpeg](results/hardware_testing/pizoelectric%20sensor%20output.jpeg): Live serial FFT report showing time-domain amplitude statistics, dominant frequency (`5.86 Hz`), spectral centroid (`33.68 Hz`), `5–80 Hz` band power, and threshold event status.
  - [WhatsApp Video 2026-12-05 at 6.06.47 PM.mp4](results/hardware_testing/WhatsApp%20Video%202026-12-05%20at%206.06.47%20PM.mp4): Recorded hardware setup test clip.

---

## Setup & Usage

### 1. Python Environment
Install dependencies from [requirements.txt](machine_learning/sensor%26video_analysis/requirements.txt) (Python with MediaPipe `0.10.21`, OpenCV, scikit-learn `1.7.2`, XGBoost `3.2.0`, SHAP `0.49.1`, pandas, numpy):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r "machine_learning/sensor&video_analysis/requirements.txt"
```
*(Use `requirements-fixed.txt` if you also need `fastapi` and `uvicorn` packages.)*

### 2. Run Standalone MediaPipe Gait Analysis
Edit `VIDEO_PATH` and `OUTPUT_CSV` (and optionally `PIXELS_PER_METER` for calibrated spatial metrics) at the top of [gait_analysis_corrected.py](gait_analysis_corrected.py), then run:

```bash
python gait_analysis_corrected.py
```

### 3. Run Inference with Saved Video Models
Both [predict_from_gait_video.py](machine_learning/sensor%26video_analysis/predict_from_gait_video.py) and [predict_from_video.py](machine_learning/sensor%26video_analysis/predict_from_video.py) expect `models/` to exist in the current working directory. Run from a working directory containing a `models/` copy/junction pointing to `machine_learning/model file/` (or update `MODEL_PATH` / `FEATURE_PATH`):

```bash
# Track 3: Bilateral Knee Gait SVM (22 features; requires >= 2.0 s continuous bilateral visibility >= 0.5)
python "machine_learning/sensor&video_analysis/predict_from_gait_video.py" "path/to/walking_video.mp4"

# Track 1: Experimental Pose-Visibility Baseline (10 features)
python "machine_learning/sensor&video_analysis/predict_from_video.py" "path/to/walking_video.mp4"
```

### 4. Run WOMAC Scoring & Longitudinal Training
The scripts in `machine_learning/womac_questionnaire/` resolve `ROOT = Path(__file__).resolve().parents[1]` (`machine_learning/`).

- **Compute current WOMAC domain scores (no external data needed):**
  ```bash
  python machine_learning/womac_questionnaire/score_current.py
  ```
- **Train & evaluate next-visit forecasting** (requires OAI files `oai_koos_womac01.csv` and `oai_enrollee01.csv` placed in `machine_learning/data/raw/`):
  ```bash
  python machine_learning/womac_questionnaire/prepare_data.py
  python machine_learning/womac_questionnaire/train_model.py
  python machine_learning/womac_questionnaire/tune_model.py
  python machine_learning/womac_questionnaire/predict.py
  ```

### 5. Flash ESP32 Firmware
1. Open [KNEE_ANGLE 1.ino](hardware/mpu6050/KNEE_ANGLE%201.ino) or [pizoelectric_sensor.ino](hardware/piezoelectric/pizoelectric_sensor.ino) in Arduino IDE with ESP32 board support installed.
2. Wire the sensors according to [hardware schematic.jpeg](hardware/circuit_diagrams/hardware%20schematic.jpeg) (note `0x68` and `0x69` I²C addresses for the two MPU6050s, or `GPIO 34` for the piezoelectric transducer).
3. Flash to the ESP32 and open the Serial Monitor at **`115200` baud**.

---

## Known Limitations & Prioritised Next Steps

As concluded in [OA_ML_Overall_Results_Report.pdf](results/model_evaluation/OA_ML_Overall_Results_Report.pdf), current results do **not** yet support clinical screening claims. The prioritised engineering roadmap is:

1. **Temporal Resampling & Velocity Normalization (Track 3):** Resample all 159 knee-angle series to a uniform `30 Hz` grid via cubic interpolation, convert per-frame differences (`mean_abs_change`) to true angular velocity (`deg/s`), and re-validate on fixed `3.0 s` windows and FPS-matched cohorts.
2. **Early-KOA Gait-Cycle Enrichment:** Replace summary statistics with cycle-level gait biomarkers (stance vs. swing duration, heel-strike flexion, peak swing flexion, cadence, left–right phase lag) to raise bilateral Early-KOA recall above `12.5%` (target ≥ `60%`).
3. **Unconfounded Clinical Data Collection:** Collect age-matched IMU cohorts and single-camera, constant-FPS, fixed-walkway gait videos anchored to Kellgren–Lawrence (`KL 0–4`) clinical grades.
4. **Multimodal Late Fusion & Software Integration:** Implement calibrated late fusion in `machine_learning/risk_fusion/` only after each modality validates independently on aligned cohorts, and complete the backend/frontend application under `software/`.

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
