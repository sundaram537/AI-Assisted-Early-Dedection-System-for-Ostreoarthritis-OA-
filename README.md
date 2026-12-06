# Dev names and emails
1.SUNDARAM S S \
2.THENAPPAN S\
3.SAVARI SANTHOSH A\
4.Vishva C\
# 🦵 Multimodal AI-Based Early Osteoarthritis Risk Screening System

An intelligent, low-cost and portable osteoarthritis (OA) risk-screening prototype integrating wearable motion sensors, computer vision, questionnaire-based assessment and machine learning to support preliminary OA risk assessment.

---

## 📌 1. Project Overview

Osteoarthritis (OA) is a degenerative joint condition that affects the cartilage and surrounding structures of joints, particularly the knees. Early identification of movement-related changes and symptoms can support timely clinical evaluation and appropriate healthcare intervention.

The **Multimodal AI-Based Early Osteoarthritis Risk Screening System** is designed to provide an affordable, portable and non-invasive approach for preliminary osteoarthritis risk screening.

The system combines three major sources of information:

1. **Computer Vision:** Uses a smartphone camera and MediaPipe Pose to analyze walking patterns, gait characteristics and posture.
2. **Wearable Sensor Analysis:** Uses ESP32, MPU6050 motion sensors and piezoelectric sensing to capture knee movement and movement-related vibration information.
3. **Questionnaire-Based Assessment:** Collects patient information and symptom responses using a WOMAC-based questionnaire.

Machine learning models process these inputs independently. Their outputs are then intended to be combined through a risk-fusion model to generate an overall screening risk score from 0 to 100.

The system also includes patient registration, questionnaire collection and automated screening report generation through a web-based interface.

The proposed solution aims to support healthcare workers in Primary Health Centres (PHCs), rural health camps and underserved communities.

**This system is intended for preliminary risk screening and does not replace clinical diagnosis or professional medical assessment.**

---

## 🎯 2. Project Objectives

- Develop an affordable and portable osteoarthritis risk-screening prototype.
- Analyze walking patterns and posture using computer vision.
- Monitor knee movement using wearable MPU6050 motion sensors.
- Capture movement-related vibration information using piezoelectric sensing.
- Collect patient symptoms and functional information through a digital questionnaire.
- Develop independent machine learning models for different input modalities.
- Integrate the outputs of the individual models through a multimodal risk-fusion approach.
- Generate an overall risk score between 0 and 100.
- Provide an accessible patient registration and screening report-generation interface.
- Support preliminary screening in rural healthcare environments.

---

## ⚙️ 3. Key Features

### 🧍 3.1 Computer Vision-Based Gait Analysis

Uses smartphone camera input and MediaPipe Pose to identify body landmarks and analyze walking patterns.

Key analysis areas include:

- Walking pattern analysis
- Gait-related movement features
- Body posture assessment
- Left and right movement comparison
- Walking symmetry
- Movement-related characteristics

The extracted gait features are processed using a machine learning model to generate a preliminary assessment.

### 📡 3.2 Wearable Motion Sensor Analysis

Uses an ESP32 microcontroller interfaced with MPU6050 sensors to capture knee movement information.

The wearable prototype uses two MPU6050 sensors and a piezoelectric sensor for one-leg testing.

Key analysis areas include:

- Acceleration measurements
- Angular velocity
- Orientation and movement patterns
- Knee movement characteristics
- Movement intensity
- Sensor-derived features

The acquired sensor data is processed and analyzed using a trained machine learning model.

### 🔊 3.3 Piezoelectric Sensor Analysis

A piezoelectric sensor is incorporated to capture movement-related vibration signals.

The collected signals are processed to extract relevant characteristics for machine learning analysis.

### 📋 3.4 WOMAC Questionnaire-Based Assessment

Uses a digital questionnaire based on the Western Ontario and McMaster Universities Osteoarthritis Index (WOMAC).

The questionnaire collects information related to:

- Pain
- Joint stiffness
- Physical functioning
- Patient-related information

An XGBoost-based model is developed using historical WOMAC data to estimate the next recorded WOMAC score.

This provides an additional questionnaire-based assessment input for the overall screening system.

### 🧠 3.5 Multimodal Machine Learning Integration

The system uses three individual assessment modules:

1. Vision-based gait analysis model.
2. Wearable sensor analysis model.
3. WOMAC questionnaire-based model.

The outputs of these models are intended to be passed to a separate risk-fusion model.

The fusion model is designed to combine the three assessment outputs and generate an overall risk score between 0 and 100.

### 📊 3.6 Overall Risk Score Generation

The final system is designed to present:

- Combined risk score (0–100)
- Preliminary screening risk category
- Patient screening information
- Generated assessment report
- General health and preventive suggestions

### 🌐 3.7 Patient Registration and Web Interface

The web-based interface provides:

- Patient registration
- Patient information management
- Digital questionnaire collection
- Video-based assessment
- Sensor-based assessment
- Model output integration
- Screening report generation

---

## 🛠️ 4. Hardware Components

| Component | Purpose |
|---|---|
| ESP32 Development Board | Microcontroller for wearable sensor acquisition |
| MPU6050 Sensors (2) | Measure acceleration and angular movement |
| Piezoelectric Sensor | Captures movement-related vibration signals |
| Smartphone Camera | Captures walking video for gait analysis |
| Knee Straps | Secure wearable sensors during testing |
| Jumper Wires | Electrical connections |
| USB Power Supply | Powers the ESP32 prototype |
| Laptop / Computer | Runs machine learning and application modules |

### Hardware Prototype Configuration

The initial wearable prototype is designed for one-leg testing.

- Two MPU6050 sensors are used to capture movement information.
- One piezoelectric sensor is used for vibration signal acquisition.
- ESP32 collects and transmits the sensor information for further processing.

---

## 💻 5. Software and Technologies

| Technology | Application |
|---|---|
| Python | Machine learning and application development |
| MediaPipe Pose | Human pose and gait analysis |
| OpenCV | Video processing |
| ESP32 | Wearable sensor interfacing |
| MPU6050 | Motion and orientation sensing |
| Piezoelectric Sensing | Movement-related vibration acquisition |
| XGBoost | WOMAC score prediction |
| Support Vector Machine (SVM) | Vision-based gait classification |
| Machine Learning | Sensor and multimodal assessment |
| NumPy | Numerical processing |
| Pandas | Dataset processing |
| Scikit-learn | Model development and evaluation |
| Joblib | Machine learning model storage |
| Arduino IDE | ESP32 programming |
| Embedded C/C++ | Microcontroller programming |
| HTML, CSS, JavaScript | Web interface |
| Backend Application | Patient data processing and model integration |

---

## 🏗️ 6. System Architecture

The proposed system consists of five major sections:

1. Patient Registration and Questionnaire Collection.
2. Camera-Based Gait Analysis.
3. Wearable Motion and Vibration Sensing.
4. Individual Machine Learning Models.
5. Multimodal Risk Fusion and Report Generation.

### 6.1 Overall System Architecture

The following architecture represents the complete information flow of the proposed system.

```mermaid
flowchart TD
    A["Patient Registration"] --> B["Patient Information"]
    B --> C["WOMAC Questionnaire"]

    C --> D["WOMAC ML Model"]

    E["Smartphone Camera"] --> F["MediaPipe Pose"]
    F --> G["Gait Feature Extraction"]
    G --> H["Vision ML Model"]

    I["ESP32 Wearable System"] --> J["2 MPU6050 Sensors"]
    I --> K["Piezoelectric Sensor"]

    J --> L["Motion Feature Extraction"]
    K --> M["Vibration Feature Extraction"]

    L --> N["Sensor ML Model"]
    M --> N

    D --> O["Multimodal Risk Fusion"]
    H --> O
    N --> O

    O --> P["Overall Risk Score (0-100)"]
    P --> Q["Screening Report"]
    Q --> R["Web Interface"]
```

### 6.2 Individual Machine Learning Modules

| Module | Input | Processing | Output |
|---|---|---|---|
| Vision Analysis | Walking video | MediaPipe Pose and gait feature extraction | Vision model assessment |
| Sensor Analysis | MPU6050 and piezoelectric data | Sensor signal processing and feature extraction | Sensor model assessment |
| WOMAC Analysis | Patient questionnaire and relevant information | XGBoost prediction | Estimated next-visit WOMAC score |
| Risk Fusion | Outputs from the three modules | Combined risk assessment | Overall score (0–100) |

### 6.3 Architecture Description

**Patient Information Module:** Collects patient details and manages registration.

**Questionnaire Module:** Collects symptom-related responses and processes WOMAC information.

**Vision Module:** Extracts gait and posture-related characteristics from walking videos.

**Sensor Module:** Collects motion and vibration data through wearable hardware.

**Machine Learning Module:** Processes the individual inputs using their respective trained models.

**Risk Fusion Module:** Combines the three model outputs to calculate the overall screening risk score.

**Report Generation Module:** Presents the final screening information through the web interface.

---

## 🔄 7. System Working Principle

The complete system operates through the following stages.

### Step 1 – Patient Registration

The healthcare worker registers the patient through the web-based interface and enters the required patient information.

### Step 2 – Questionnaire Collection

The patient completes the digital questionnaire containing information about pain, stiffness and physical functioning.

### Step 3 – Camera-Based Gait Analysis

The patient performs a walking assessment in front of a smartphone camera.

MediaPipe Pose identifies body landmarks and extracts gait-related movement features.

The extracted features are passed to the vision-based machine learning model.

### Step 4 – Wearable Sensor Data Acquisition

The wearable system is attached to the patient's leg.

Two MPU6050 sensors collect acceleration and angular movement information through the ESP32.

The piezoelectric sensor captures movement-related vibration signals.

### Step 5 – Sensor Data Processing

The acquired sensor signals are processed to extract relevant features.

The extracted features are passed to the trained sensor machine learning model for assessment.

### Step 6 – WOMAC-Based Machine Learning Analysis

The questionnaire responses and relevant patient information are processed using the WOMAC-based XGBoost model.

The model estimates the next recorded WOMAC score using historical questionnaire data.

### Step 7 – Multimodal Risk Fusion

The outputs from the vision model, sensor model and WOMAC model are provided to a separate fusion model.

The fusion model is designed to combine these three sources of information and calculate an overall screening risk score from 0 to 100.

### Step 8 – Screening Report Generation

The web application presents the overall screening result and generates a patient assessment report containing the available screening information and general preventive suggestions.

---

## 📁 8. Repository Structure

The repository is organized into separate sections to maintain the hardware programs, machine learning modules, application files, testing results and documentation.

```text
OA-Early-Screening-System/
│
├── hardware/
│   ├── mpu6050/
│   │   └── KNEE_ANGLE.ino
│   │
│   └── piezoelectric/
│       └── piezo_code.ino
│
├── machine_learning/
│   │
│   ├── womac_questionnaire/
│   │   ├── training/
│   │   ├── models/
│   │   └── prediction.py
│   │
│   ├── video_analysis/
│   │   ├── gait_analysis_corrected.py
│   │   └── models/
│   │
│   ├── sensor_analysis/
│   │   ├── training/
│   │   ├── models/
│   │   └── prediction.py
│   │
│   └── risk_fusion/
│       ├── training/
│       ├── models/
│       └── fusion.py
│
├── software/
│   ├── frontend/
│   └── backend/
│
├── results/
│   ├── hardware_testing/
│   ├── model_evaluation/
│   └── sample_reports/
│
├── documentation/
│   ├── system_architecture.png
│   ├── workflow.png
│   └── bill_of_materials.md
│
├── demo/
│   └── prototype_video_link.md
│
├── README.md
└── LICENSE
```

*Note: The above is the recommended organized repository structure. Update filenames and folders to match the actual files committed to GitHub.*

---

## 📊 9. Development Status

The prototype has been developed through separate hardware, software and machine learning modules.

| Module | Development Status |
|---|---|
| ESP32 and MPU6050 interfacing | Completed |
| Piezoelectric sensor interfacing | Completed |
| Knee movement measurement | Completed |
| MediaPipe Pose integration | Working |
| Vision-based ML model | Developed |
| Wearable sensor ML model | Developed |
| WOMAC questionnaire ML model | Developed |
| Patient registration interface | Completed |
| Digital questionnaire interface | Completed |
| Web-based application | Developed |
| Screening report generation | Completed |
| Multimodal risk-fusion integration | In progress |
| Complete system validation | Further testing required |

---

## 🚀 10. Applications

- Preliminary osteoarthritis risk screening.
- Primary Health Centres (PHCs).
- Rural healthcare camps.
- Community health screening programmes.
- Movement and gait assessment.
- Wearable healthcare monitoring research.
- AI-assisted healthcare assessment.
- Remote and resource-limited healthcare environments.

---

## 🔮 11. Future Enhancements

- Improve gait measurement accuracy through calibration and filtering.
- Develop a more comprehensive multimodal risk-fusion model.
- Validate the system using suitable clinical reference data.
- Improve wearable sensor comfort and reliability.
- Develop a dedicated mobile application.
- Add multilingual support for regional healthcare environments.
- Improve offline deployment and local data processing.
- Conduct larger-scale prototype testing.
- Explore integration with healthcare information systems.
- Improve model performance through additional representative datasets.

---

## ⚠️ 12. Medical Disclaimer

This project is an experimental research prototype developed for preliminary osteoarthritis risk screening.

It is not a clinically validated diagnostic system and does not identify or confirm the presence or severity of osteoarthritis.

The WOMAC-based model estimates a future questionnaire score based on historical data. Its prediction should not be interpreted as a clinical diagnosis or confirmed disease progression.

The generated risk score is an experimental screening indicator and must not replace professional medical assessment, radiological examination or treatment recommendations.

All screening results should be interpreted with appropriate healthcare professional guidance.

---

## 👨‍💻 13. Project Information

**Project Title:** Multimodal AI-Based Early Osteoarthritis Risk Screening System

**Project Domain:** Artificial Intelligence | Machine Learning | Computer Vision | Embedded Systems | Wearable Sensors | Healthcare Technology

**Project Type:** Multidisciplinary Hardware and Software Prototype

**Development Platform:** ESP32, Python and Web Technologies

**Competition:** Vishwakarma Awards 2026–27

**Theme:** Frontier Diagnostics – The Next Vital Signs

**Problem Statement:** SIH26004 – AI-Assisted Early Detection System for Osteoarthritis (OA) Risk Markers in North Eastern Region (NER)

---

## 👨‍💻 14. Developer

**Sundaram S**

- GitHub: https://github.com/sundaram537
- LinkedIn: https://linkedin.com/in/sundaram-s-s-19a47b358

---

## 📜 15. License

This project is licensed under the MIT License. Refer to the `LICENSE` file for more information.

---

⭐ If you find this project interesting, consider starring the repository.

**Building affordable AI-assisted healthcare screening solutions through multimodal sensing and intelligent analysis.**
