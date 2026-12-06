# 🦵 Multimodal AI-Based Early Osteoarthritis Risk Screening System

<p align="center">
  <img src="documentation/system_architecture.png"
       alt="Multimodal Osteoarthritis Risk Screening Architecture"
       width="100%">
</p>

<p align="center">
  <b>Three Assessment Pathways | Three Machine Learning Models | One Unified Screening Result</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Healthcare%20AI-blue">
  <img src="https://img.shields.io/badge/Hardware-ESP32-green">
  <img src="https://img.shields.io/badge/Computer%20Vision-MediaPipe-orange">
  <img src="https://img.shields.io/badge/ML-XGBoost%20%7C%20SVM-purple">
  <img src="https://img.shields.io/badge/Competition-Vishwakarma%20Awards%202026--27-red">
</p>

---

## 📌 1. Introduction

Osteoarthritis (OA) is a degenerative joint condition that affects the cartilage and other structures surrounding joints. The knee is one of the commonly affected joints. People experiencing OA-related symptoms may develop pain, stiffness, reduced mobility and changes in their walking patterns.

Identifying these changes at an early stage can support timely clinical evaluation. However, access to specialized healthcare facilities and diagnostic resources can be limited in rural and underserved communities.

The **Multimodal AI-Based Early Osteoarthritis Risk Screening System** is an affordable, portable and non-invasive research prototype designed to support preliminary osteoarthritis risk screening.

Unlike systems that depend on only one source of information, this project combines three different assessment pathways:

- **Computer Vision:** Analyzes walking patterns and posture using a smartphone camera and MediaPipe Pose.
- **Wearable Motion and Vibration Sensing:** Captures knee movement and movement-related vibration using ESP32, MPU6050 sensors and a piezoelectric sensor.
- **Questionnaire-Based Assessment:** Collects pain, stiffness and physical-function information using a digital WOMAC-based questionnaire.

Each pathway has its own machine learning model. The outputs of the three models are intended to be integrated using a separate multimodal risk-fusion model.

The final system is designed to generate an overall experimental screening risk score between 0 and 100 and present the result through a web-based application with automated report generation.

The proposed solution focuses on supporting healthcare workers in Primary Health Centres (PHCs), rural healthcare camps and resource-limited environments.

**The system is intended for preliminary risk screening and research purposes. It is not a replacement for clinical diagnosis or professional medical evaluation.**

---

## 🎯 2. Problem Statement

In many rural and underserved communities, access to specialized osteoarthritis assessment may be limited by the availability of healthcare professionals, diagnostic facilities and affordable screening equipment.

Conventional clinical evaluation may require physical examination and, when appropriate, radiological investigations.

There is a need for an accessible preliminary screening approach that can collect multiple types of patient information and identify relevant symptom and movement patterns.

This project addresses the problem by developing a multimodal system that combines:

1. Patient-reported symptoms.
2. Computer-vision-based gait characteristics.
3. Wearable motion and vibration measurements.
4. Machine-learning-based analysis.

The objective is to provide a unified preliminary screening result that can assist healthcare workers in deciding whether further clinical evaluation may be appropriate.

---

## 🎯 3. Project Objectives

- Develop a low-cost and portable wearable screening prototype.
- Capture knee movement using MPU6050 motion sensors.
- Analyze movement-related vibration using piezoelectric sensing.
- Extract gait and posture-related characteristics using MediaPipe Pose.
- Collect patient information using a digital WOMAC-based questionnaire.
- Develop separate machine learning models for vision, sensor and questionnaire inputs.
- Integrate the three model outputs through a multimodal risk-fusion model.
- Generate an overall screening score between 0 and 100.
- Develop a web-based patient registration and assessment interface.
- Generate patient screening reports automatically.
- Explore an affordable screening approach suitable for rural healthcare environments.

---

## ⚙️ 4. Understanding the Three Assessment Pathways

The main concept of this project is to assess a patient using three different sources of information rather than depending on a single measurement.

### 4.1 Computer Vision-Based Gait Analysis

**Input:** Walking video captured using a smartphone camera.

The system uses MediaPipe Pose to identify human body landmarks from the captured video.

These landmarks are used to extract gait-related characteristics and movement patterns.

The vision module focuses on:

- Body landmark detection.
- Walking pattern analysis.
- Gait-related movement features.
- Posture assessment.
- Left and right movement comparison.
- Walking symmetry.
- Movement-related characteristics.

The extracted features are processed by a vision-based Support Vector Machine (SVM) model.

**Model output:** A vision-based gait assessment result.

The current implementation uses approximately 22 gait-related features for bilateral gait analysis.

### 4.2 Wearable Motion and Vibration Analysis

**Input:** Data collected through the ESP32 wearable prototype.

The wearable hardware uses:

- ESP32 development board.
- Two MPU6050 motion sensors.
- One piezoelectric sensor.

The two MPU6050 sensors capture movement information from different sensor positions on the leg.

The piezoelectric sensor captures movement-related vibration signals.

The ESP32 collects the sensor information for further processing.

**MPU6050 measurements include:**

- X-axis acceleration.
- Y-axis acceleration.
- Z-axis acceleration.
- X-axis angular velocity.
- Y-axis angular velocity.
- Z-axis angular velocity.
- Orientation-related estimates.
- Movement intensity and rotation patterns.

**Piezoelectric signal processing:**

The acquired vibration signal is processed to extract useful characteristics for machine learning analysis.

The sensor-processing pipeline includes relevant signal and statistical features.

The combined sensor information is prepared for the trained sensor machine learning model.

The current sensor analysis pipeline processes 144 features.

**Model output:** A wearable-sensor-based assessment result.

### 4.3 WOMAC Questionnaire-Based Assessment

**Input:** Patient questionnaire responses and relevant patient information.

The system uses a digital questionnaire based on the Western Ontario and McMaster Universities Osteoarthritis Index (WOMAC).

WOMAC is used to assess three major symptom and functional areas:

| Assessment area | Information collected |
|---|---|
| Pain | Patient-reported pain |
| Stiffness | Joint stiffness |
| Physical Function | Difficulty performing daily activities |

The questionnaire-based model uses historical Osteoarthritis Initiative (OAI) questionnaire data.

An XGBoost regression model is trained to estimate the next recorded WOMAC score using previous questionnaire responses and relevant patient information.

The model considers:

- Previous WOMAC responses.
- Age.
- Sex.
- Knee side.
- Historical questionnaire information.

The target is the next recorded WOMAC total score on a 0–96 scale.

**Model output:** An estimated next-visit WOMAC score.

This is a questionnaire-score forecasting model, not a direct diagnosis or a confirmed prediction of disease progression.

---

## 🧠 5. Machine Learning Architecture

The project uses separate machine learning models because each input modality captures different information.

| Machine Learning Model | Input | Algorithm / Method | Output |
|---|---|---|---|
| Vision Analysis | Walking video features | SVM | Gait assessment |
| Sensor Analysis | MPU6050 and piezoelectric features | Trained sensor ML model | Sensor assessment |
| WOMAC Analysis | Questionnaire and patient information | XGBoost Regression | Estimated next WOMAC score |
| Risk Fusion | Three individual model outputs | Separate fusion model | Overall score (0–100) |

### Why use three different models?

A questionnaire provides information about what the patient experiences.

Computer vision provides information about how the patient moves.

Wearable sensors provide additional information about movement and vibration patterns.

These are different types of information. Combining them can provide a broader assessment than relying on only one source.

### 5.1 Vision-Based Model

The vision model processes gait-related features extracted from MediaPipe Pose.

It uses a trained SVM classifier to produce the vision assessment.

### 5.2 Sensor-Based Model

The sensor model processes the extracted features from the wearable hardware.

It analyzes movement and vibration-related characteristics to generate the sensor assessment.

### 5.3 WOMAC-Based Model

The questionnaire model uses XGBoost regression to estimate the next recorded WOMAC score.

It provides an additional patient-reported assessment input.

### 5.4 Multimodal Risk-Fusion Model

This is the central integration stage of the proposed system.

Instead of displaying the three individual predictions as three separate final screening results, their outputs are intended to be supplied to another machine learning model.

The fusion model receives:

1. Vision model output.
2. Sensor model output.
3. WOMAC model output.

It processes these three inputs together to generate a unified screening score between 0 and 100.

The final score is intended to represent the combined screening assessment.

The fusion model is a separate component and should be calibrated and evaluated using suitable labelled data before its score is interpreted as a meaningful risk estimate.

**Current development status:** Individual assessment models are developed; final risk-fusion integration is in progress.

---

## 🏗️ 6. Complete System Architecture

The architecture consists of six major layers:

1. Patient Registration and Data Collection.
2. Computer Vision-Based Assessment.
3. Wearable Sensor-Based Assessment.
4. Questionnaire-Based Assessment.
5. Multimodal Machine Learning and Risk Fusion.
6. Web-Based Result and Report Generation.

### 6.1 Overall Architecture Diagram

The architecture below illustrates how the three independent assessment pathways are processed and integrated.

<p align="center">
  <img src="documentation/system_architecture.png"
       alt="Complete OA System Architecture"
       width="100%">
</p>

### 6.2 Data Flow Explanation

**Layer 1 – Patient Registration**

The healthcare worker registers the patient and enters the required information through the web application.

**Layer 2 – Three Input Pathways**

The system collects information from three independent pathways:

- Smartphone camera for gait analysis.
- ESP32 wearable hardware for motion and vibration sensing.
- Digital WOMAC questionnaire for symptom assessment.

**Layer 3 – Feature Extraction**

Each input is processed separately.

MediaPipe Pose extracts gait-related characteristics, the wearable system extracts sensor features, and the questionnaire module prepares the patient-reported information.

**Layer 4 – Individual Machine Learning Models**

Each pathway is processed using its corresponding trained model.

The result is three individual model outputs.

**Layer 5 – Multimodal Risk Fusion**

The three model outputs are provided to the separate fusion model.

The fusion model combines the three sources to calculate the intended overall screening score.

**Layer 6 – Result and Report Generation**

The web application presents the screening result and generates the patient report.

### 6.3 Simplified Information Flow

```text
                 PATIENT REGISTRATION
                          |
             +------------+------------+
             |            |            |
          VIDEO        WEARABLE     QUESTIONNAIRE
             |            |            |
         MediaPipe     ESP32 +      WOMAC Data
           Pose       Sensors          |
             |        MPU6050          |
             |        Piezoelectric    |
             |            |            |
        Gait Features  Sensor Features  |
             |            |            |
          Vision        Sensor        WOMAC
           SVM           ML          XGBoost
             |            |            |
             +------------+------------+
                          |
                  THREE MODEL OUTPUTS
                          |
                MULTIMODAL RISK FUSION
                          |
                  OVERALL RISK SCORE
                       (0–100)
                          |
                 SCREENING REPORT
                          |
                  WEB APPLICATION
```

---

## 🔄 7. Complete System Working Principle

The complete project operates through the following stages.

### Step 1 – Patient Registration

The healthcare worker opens the web application and registers the patient.

The system collects the necessary patient information and creates a screening session.

### Step 2 – Digital Questionnaire

The patient completes the WOMAC-based questionnaire.

The responses provide information about pain, stiffness and physical functioning.

The questionnaire data is prepared for the WOMAC machine learning model.

### Step 3 – Camera-Based Gait Assessment

The patient performs a walking assessment in front of a smartphone camera.

The recorded video is processed using MediaPipe Pose.

Body landmarks are identified and gait-related characteristics are extracted.

These features are passed to the trained SVM model.

### Step 4 – Wearable Sensor Assessment

The wearable prototype is attached to the patient's leg.

The ESP32 collects measurements from two MPU6050 sensors and the piezoelectric sensor.

The MPU6050 sensors capture acceleration and angular movement information.

The piezoelectric sensor captures movement-related vibration information.

### Step 5 – Sensor Feature Extraction

The collected sensor data is processed to obtain relevant movement and vibration characteristics.

The extracted sensor features are supplied to the trained sensor machine learning model.

### Step 6 – Individual Model Predictions

Three separate models process the three assessment pathways:

- Vision SVM produces the gait assessment output.
- Sensor ML model produces the wearable assessment output.
- WOMAC XGBoost model estimates the next recorded questionnaire score.

### Step 7 – Multimodal Risk Fusion

The three individual model outputs are intended to be passed to the separate multimodal risk-fusion model.

The fusion model combines these inputs to calculate a unified screening score between 0 and 100.

This is the final integration stage of the system.

### Step 8 – Screening Report Generation

The web application presents the overall screening information.

The generated report is intended to include:

- Patient information.
- Questionnaire assessment.
- Vision-based assessment.
- Sensor-based assessment.
- Combined screening score.
- Preliminary risk category.
- General preventive suggestions.

The report supports healthcare-worker review and further clinical evaluation when appropriate.

---

## 🛠️ 8. Hardware Components

The project uses a low-cost wearable prototype built around an ESP32 microcontroller.

| Hardware Component | Quantity | Purpose |
|---|---:|---|
| ESP32 Development Board | 1 | Sensor data acquisition and communication |
| MPU6050 | 2 | Acceleration and angular movement measurement |
| Piezoelectric Sensor | 1 | Movement-related vibration sensing |
| Knee Straps | As required | Secure sensor placement |
| Jumper Wires | As required | Electrical connections |
| Smartphone | 1 | Walking video capture |
| Laptop / Computer | 1 | Machine learning and application execution |

### 8.1 ESP32 Microcontroller

ESP32 acts as the central controller for the wearable sensor system.

It collects the information from the connected sensors and provides the data for further processing.

### 8.2 MPU6050 Motion Sensors

The MPU6050 is a six-axis inertial measurement unit containing:

- Three-axis accelerometer.
- Three-axis gyroscope.

Two MPU6050 sensors are used in the initial one-leg prototype to capture movement at two sensor positions.

### 8.3 Piezoelectric Sensor

The piezoelectric sensor converts mechanical deformation and vibration into an electrical signal.

The signal is conditioned and acquired for further processing.

### 8.4 Smartphone Camera

A smartphone camera is used to capture the patient's walking video.

The video is processed using MediaPipe Pose for gait-related feature extraction.

---

## 💻 9. Software and Technologies

| Technology | Purpose |
|---|---|
| Python | Machine learning and data processing |
| MediaPipe Pose | Human pose estimation |
| OpenCV | Video processing |
| ESP32 | Embedded sensor acquisition |
| Arduino IDE | ESP32 programming |
| Embedded C/C++ | Hardware programming |
| MPU6050 | Motion measurement |
| Piezoelectric Sensing | Vibration acquisition |
| SVM | Vision-based gait classification |
| XGBoost | WOMAC score prediction |
| Scikit-learn | Machine learning development |
| NumPy | Numerical computation |
| Pandas | Dataset processing |
| Joblib | Model serialization |
| HTML / CSS / JavaScript | Web interface technologies |

---

## 📊 10. Dataset and Model Development

### 10.1 WOMAC Dataset

The questionnaire model uses historical data from the Osteoarthritis Initiative (OAI).

The dataset is processed to create longitudinal questionnaire records.

Previous questionnaire information is used as input, while the next recorded WOMAC total score is used as the prediction target.

The target score ranges from 0 to 96.

The model uses XGBoost regression to estimate the next recorded score.

### 10.2 Vision Model Data

The vision-based model uses gait-related features extracted from walking videos through the MediaPipe Pose pipeline.

The current implementation uses approximately 22 gait-related features for bilateral gait analysis.

These features are passed to an SVM model.

### 10.3 Wearable Sensor Data

The wearable sensor model uses features obtained from the MPU6050 and piezoelectric sensing pipeline.

The current sensor analysis implementation processes 144 features.

The trained model analyzes the extracted sensor information to produce its assessment output.

### 10.4 Model Evaluation

Each model should be evaluated independently using suitable test data and appropriate performance metrics.

The fusion model requires its own evaluation using the combined outputs and suitable reference labels.

Individual model performance should not be treated as proof of clinical screening accuracy.

---

## 🌐 11. Web Application

The web application acts as the user-facing platform for the complete screening workflow.

It connects patient registration, assessment modules, machine learning processing and report generation.

### Main Application Modules

**1. Patient Registration**

Collects and manages patient information.

**2. Questionnaire Interface**

Provides the digital WOMAC-based questionnaire.

**3. Video Assessment**

Allows the patient walking video to be processed by the vision model.

**4. Sensor Assessment**

Processes the wearable sensor data using the sensor ML model.

**5. Machine Learning Integration**

Connects the individual assessment modules and the risk-fusion component.

**6. Result Page**

Displays the available model results and the intended combined screening score.

**7. Report Generation**

Generates a patient assessment report containing the screening information.

---

## 📁 12. Repository Structure

```text
AI-Assisted-Early-Dedection-System-for-Ostreoarthritis-OA-/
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
│   │   ├── dataset/
│   │   ├── training/
│   │   └── models/
│   │
│   ├── video_analysis/
│   │   ├── gait_analysis_corrected.py
│   │   └── models/
│   │
│   ├── sensor_analysis/
│   │   ├── training/
│   │   └── models/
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
│   └── system_architecture.png
│
├── README.md
└── LICENSE
```

*Note: This is the intended logical organization of the project. Folder and filename entries should be adjusted to match the actual committed files. Do not upload empty folders or claim that unimplemented modules are complete.*

---

## 🚀 13. Installation and Execution

### Prerequisites

- Python 3.10 or a compatible version for the project's dependencies.
- Arduino IDE.
- ESP32 board support package.
- Required Python libraries.
- Smartphone camera or webcam.
- ESP32 wearable hardware.
- Laptop or desktop computer.

### Step 1 – Clone the Repository

```bash
git clone https://github.com/sundaram537/AI-Assisted-Early-Dedection-System-for-Ostreoarthritis-OA-.git
```

### Step 2 – Open the Project Folder

```bash
cd AI-Assisted-Early-Dedection-System-for-Ostreoarthritis-OA-
```

### Step 3 – Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4 – Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### Step 5 – Install Dependencies

If the repository contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

Otherwise, install the dependencies specified by the individual modules.

### Step 6 – Configure the ESP32

1. Open Arduino IDE.
2. Select the appropriate ESP32 board.
3. Connect the wearable sensors.
4. Upload the corresponding sensor programs.
5. Verify the sensor readings.

### Step 7 – Run the Application

Follow the execution instructions provided in the frontend and backend folders.

The exact startup commands depend on the application entry-point files and configuration.

---

## 📈 14. Development Progress

The prototype has been developed through separate hardware, machine learning and software modules.

| Module | Status |
|---|---|
| ESP32 and MPU6050 interfacing | Completed |
| Piezoelectric sensor interfacing | Completed |
| Knee movement measurement | Completed |
| MediaPipe Pose integration | Working |
| Vision-based ML model | Developed |
| Wearable sensor ML model | Developed |
| WOMAC questionnaire ML model | Developed |
| Patient registration | Completed |
| Digital questionnaire | Completed |
| Web application | Developed |
| Screening report generation | Completed |
| Multimodal risk-fusion integration | In progress |
| Complete system validation | Pending further testing |

---

## 🎯 15. Expected Outcomes

The proposed system aims to provide:

- An affordable wearable sensor prototype for knee movement assessment.
- Camera-based gait and posture analysis.
- Questionnaire-based symptom assessment.
- Independent machine learning analysis of three input modalities.
- A unified experimental screening score between 0 and 100.
- A web-based patient registration and assessment platform.
- Automated patient screening report generation.

The overall goal is to make preliminary OA risk assessment more accessible and support healthcare workers in resource-limited environments.

---

## 🔮 16. Future Enhancements

- Complete and validate the multimodal risk-fusion model.
- Improve gait measurement accuracy through calibration and filtering.
- Improve sensor placement and wearable comfort.
- Expand testing to additional participants.
- Validate model outputs against appropriate clinical reference assessments.
- Improve offline operation and local data storage.
- Add multilingual support for regional healthcare environments.
- Develop a dedicated mobile application.
- Explore integration with primary healthcare systems.
- Conduct larger-scale prototype testing.

---

## ⚠️ 17. Medical Disclaimer

This project is an experimental research prototype intended for preliminary osteoarthritis risk screening.

It is not a clinically validated diagnostic system and cannot confirm the presence, stage or severity of osteoarthritis.

The WOMAC model estimates a future recorded questionnaire score using historical data. This should not be interpreted as a clinical prediction of disease progression.

The overall 0–100 score is an experimental screening output. Its clinical meaning depends on proper fusion-model development, calibration and validation.

The system does not replace professional medical assessment, radiological examination or treatment recommendations.

All results should be interpreted by qualified healthcare professionals.

---

## 🏆 18. Project Information

| Detail | Information |
|---|---|
| Project Title | Multimodal AI-Based Early Osteoarthritis Risk Screening System |
| Domain | Healthcare AI and Multimodal Sensing |
| Hardware Platform | ESP32 |
| Computer Vision | MediaPipe Pose |
| Machine Learning | SVM and XGBoost |
| Sensor Technology | MPU6050 and Piezoelectric Sensor |
| Application | Web-Based Screening Platform |
| Competition | Vishwakarma Awards 2026–27 |
| Theme | Frontier Diagnostics – The Next Vital Signs |
| Problem Statement | SIH26004 |
| Focus | OA Risk Markers in North Eastern Region (NER) |

---

## 👨‍💻 19. Developer

**Sundaram S**

- GitHub: https://github.com/sundaram537
- LinkedIn: https://linkedin.com/in/sundaram-s-s-19a47b358

---

## 📜 20. License

This project is licensed under the MIT License. Refer to the `LICENSE` file for details.

---

<p align="center">
  <b>Combining Computer Vision, Wearable Sensing and Artificial Intelligence for Accessible Healthcare Screening.</b>
</p>

<p align="center">
  ⭐ If you find this project interesting, consider starring this repository!
</p>