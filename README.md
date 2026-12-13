# 🧠 Facial Expression Recognition System

### Real-Time Facial Expression Recognition Using Deep Learning and Computer Vision

<p align="center">
  <b>An AI/ML-based application for real-time facial expression classification using Python, TensorFlow, CNN and OpenCV.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv" alt="OpenCV">
  <img src="https://img.shields.io/badge/Model-CNN-purple" alt="CNN">
  <img src="https://img.shields.io/badge/Status-Completed-success" alt="Project Status">
</p>

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Project Objectives](#-project-objectives)
3. [Key Features](#-key-features)
4. [Technologies Used](#-technologies-used)
5. [System Architecture](#-system-architecture)
6. [Dataset Information](#-dataset-information)
7. [CNN Model Architecture](#-cnn-model-architecture)
8. [Project Structure](#-project-structure)
9. [Installation and Setup](#-installation-and-setup)
10. [How to Run](#-how-to-run)
11. [Application Screenshots](#-application-screenshots)
12. [Project Demo Video](#-project-demo-video)
13. [Prediction History and Reports](#-prediction-history-and-reports)
14. [Model Performance](#-model-performance)
15. [Limitations](#-limitations)
16. [Future Enhancements](#-future-enhancements)
17. [Learning Outcomes](#-learning-outcomes)
18. [Author](#-author)

---

## 📖 Project Overview

The **Facial Expression Recognition System** is an Artificial Intelligence and Machine Learning application developed using Python.

The system captures facial images through a webcam, detects faces using OpenCV, and predicts facial expression categories using a trained Convolutional Neural Network (CNN).

The application classifies facial images into seven expression categories and displays the prediction with a confidence score.

It also provides a desktop application with real-time monitoring, prediction history, statistical analysis, dashboards, and report generation.

## 🎯 Project Objectives

- Develop a real-time facial expression recognition application.
- Apply deep learning techniques to image classification.
- Train a CNN model using the FER-2013 dataset.
- Integrate OpenCV for face detection.
- Store prediction results for future analysis.
- Generate statistical dashboards and reports.
- Build a user-friendly desktop application.

## ✨ Key Features

| Feature | Description |
|---|---|
| Real-Time Detection | Detects facial expressions using a webcam. |
| Face Detection | Detects faces using OpenCV Haar Cascade. |
| CNN Classification | Classifies seven expression categories. |
| Confidence Score | Displays the prediction score. |
| Live Monitoring | Continuously records prediction results. |
| Emotion Dashboard | Displays statistics and charts. |
| Prediction History | Stores and displays prediction records. |
| Search and Filter | Filters saved records. |
| Daily Reports | Generates daily prediction summaries. |
| Excel Export | Exports prediction records to Excel. |
| PDF Export | Generates PDF reports. |
| Desktop Interface | Provides a centralized Tkinter application. |

## 🛠 Technologies Used

### Programming Language
- Python 3.12

### AI and Machine Learning
- TensorFlow
- Keras
- Convolutional Neural Network (CNN)
- FER-2013 Dataset

### Computer Vision
- OpenCV
- Haar Cascade Classifier
- NumPy

### Data Analysis and Visualization
- Pandas
- Matplotlib

### Desktop Application
- Tkinter

### Report Generation
- OpenPyXL
- ReportLab

### Development Tools
- Visual Studio Code
- Git
- GitHub
- Python Virtual Environment

---

## 🏗 System Architecture

The application follows a sequence of image-processing and classification steps.

```mermaid
flowchart TD
    A[Webcam Input] --> B[Video Frame Capture]
    B --> C[Face Detection using OpenCV]
    C --> D[Face Region Extraction]
    D --> E[Image Preprocessing]
    E --> F[CNN Model using TensorFlow]
    F --> G[Expression Classification]
    G --> H[Display Prediction and Confidence]
    G --> I[Save Prediction to CSV]
    I --> J[Dashboard and Statistics]
    I --> K[Excel and PDF Reports]
```

### Processing Steps

1. Capture video frames using the webcam.
2. Detect faces using OpenCV.
3. Extract the detected face region.
4. Convert the face image into grayscale.
5. Resize the image to 48 × 48 pixels.
6. Normalize pixel values between 0 and 1.
7. Pass the processed image to the trained CNN.
8. Predict one of seven expression categories.
9. Display the prediction and confidence score.
10. Store prediction records for analysis.

---

## 📂 Dataset Information

**Dataset:** FER-2013 (Facial Expression Recognition 2013)

The FER-2013 dataset contains grayscale facial images belonging to seven expression categories.

### Expression Categories

| Class Index | Expression |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

### Dataset Statistics

| Dataset | Number of Images |
|---|---:|
| Training | 28,709 |
| Testing | 7,178 |
| Total | 35,887 |

### Dataset Directory Structure

```text
emotion_dataset/
│
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
│
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

---

## 🧠 CNN Model Architecture

A Convolutional Neural Network is used to extract facial features and classify expression categories.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Model Type | CNN |
| Input Shape | 48 × 48 × 1 |
| Image Format | Grayscale |
| Convolution Blocks | 3 |
| Convolution Filters | 32, 64, 128 |
| Dense Layer | 256 neurons |
| Output Neurons | 7 |
| Activation Functions | ReLU, Softmax |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Total Parameters | Approximately 619,911 |

### Model Workflow

- Convolution layers extract important image features.
- Batch normalization improves training stability.
- Max pooling reduces image dimensions.
- Flatten converts feature maps into a vector.
- Dense layers learn classification patterns.
- Dropout helps reduce overfitting.
- Softmax produces scores for the seven categories.

### Trained Model Files

- `best_emotion_model.keras`
- `emotion_model.keras`

---

## 📁 Project Structure

```text
Facial_Expression_Recognition_System/
│
├── emotion_dataset/
│   ├── train/
│   └── test/
│
├── models/
│
├── screenshots/
│   ├── main_dashboard.png
│   ├── live_detection.png
│   ├── emotion_dashboard.png
│   ├── emotion_history.png
│   ├── excel_report.png
│   └── pdf_report.png
│
├── best_emotion_model.keras
├── emotion_model.keras
│
├── train_emotion_model.py
├── realtime_emotion_detection.py
├── live_emotion_monitor.py
├── optimized_emotion_detection.py
│
├── main_emotion_application.py
├── emotion_dashboard.py
├── webcam_control.py
├── emotion_settings.py
│
├── view_emotion_history.py
├── search_emotion_history.py
├── emotion_statistics.py
├── emotion_summary.py
├── daily_emotion_report.py
│
├── export_emotion_excel.py
├── export_emotion_pdf.py
│
├── emotion_history.csv
├── live_emotion_monitor.csv
│
├── requirements.txt
└── README.md
```

*This is an illustrative structure. Adjust it to match the actual files in your GitHub repository.*

---

## ⚙ Installation and Setup

### Prerequisites

- Python 3.12
- Visual Studio Code
- Webcam
- Git

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Facial_Expression_Recognition_System
```

### Step 3: Create a Virtual Environment

```bash
python -m venv emotionenv
```

### Step 4: Activate the Environment

For Windows PowerShell:

```powershell
.\emotionenv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

If you do not have a requirements file yet, install the libraries:

```bash
pip install tensorflow opencv-contrib-python numpy pandas matplotlib pillow reportlab openpyxl
```

### Step 6: Verify Installation

```bash
python -c "import tensorflow, cv2, numpy, pandas, matplotlib; print('Libraries installed successfully')"
```

---

## ▶ How to Run

### Run the Main Application

```bash
python main_emotion_application.py
```

### Run Individual Modules

**Real-Time Facial Expression Detection**

```bash
python realtime_emotion_detection.py
```

**Live Emotion Monitoring**

```bash
python live_emotion_monitor.py
```

**Emotion Dashboard**

```bash
python emotion_dashboard.py
```

**View Emotion History**

```bash
python view_emotion_history.py
```

**Search Emotion History**

```bash
python search_emotion_history.py
```

**Emotion Statistics**

```bash
python emotion_statistics.py
```

**Daily Emotion Report**

```bash
python daily_emotion_report.py
```

**Export Excel Report**

```bash
python export_emotion_excel.py
```

**Export PDF Report**

```bash
python export_emotion_pdf.py
```

**Important:** The trained model files and any required dataset files must be available in their expected locations. Run only one webcam application at a time.

---

## 📸 Application Screenshots

The following screenshots demonstrate the application's main features.

### 1. Main Application Dashboard

![Main Application Dashboard](screenshots/main_dashboard.png)

### 2. Real-Time Facial Expression Detection

![Live Facial Expression Detection](screenshots/live_detection.png)

### 3. Emotion Dashboard

![Emotion Dashboard](screenshots/emotion_dashboard.png)

### 4. Prediction History

![Emotion Prediction History](screenshots/emotion_history.png)

### 5. Emotion Statastics Report

![Emotion statastics](screenshots/statastics.png)


---


---

## 📊 Prediction History and Reports

The application stores prediction results in CSV format.

### Example Prediction Records

| Date | Time | Expression | Confidence |
|---|---|---|---:|
| 2026-12-13 | 13:28:39 | Angry | 40.00% |
| 2026-12-13 | 13:28:40 | Sad | 37.88% |
| 2026-12-13 | 13:28:40 | Neutral | 55.44% |
| 2026-12-13 | 13:28:42 | Happy | 58.53% |

### Generated Reports

- Emotion prediction history.
- Daily expression summary.
- Emotion statistics charts.
- Excel report.
- PDF report.

### Report Files

- `emotion_detection_report.xlsx`
- PDF prediction report.
- Daily summary CSV.

---

## 📈 Model Performance

The CNN model was trained and evaluated using the FER-2013 dataset.

The validation accuracy observed during training was approximately **50–52%**.

The model is an educational implementation and has scope for improvement through better preprocessing, data augmentation, hyperparameter tuning, and advanced CNN architectures.

*Prediction confidence displayed during webcam detection is not the same as overall model accuracy.*

---

## ⚠ Model Limitations

- Predictions depend on lighting, camera quality, and face position.
- Similar facial expressions may be misclassified.
- The model's performance is limited by its training dataset.
- Real-time predictions may vary between individuals.
- Facial expressions do not reliably reveal a person's actual emotional state.

---

## 🚀 Future Enhancements

- Improve model accuracy with additional training data.
- Experiment with advanced deep learning architectures.
- Develop a web application using Django or Flask.
- Integrate MySQL for storing prediction records.
- Add user authentication.
- Improve real-time detection speed.
- Add additional facial landmark analysis.
- Build interactive analytics dashboards.

---

## 📚 Learning Outcomes

This project provided practical experience in:

- Python programming.
- Artificial Intelligence and Machine Learning.
- CNN architecture and deep learning.
- TensorFlow and Keras.
- Image processing and preprocessing.
- Real-time computer vision using OpenCV.
- Data analysis using Pandas.
- Data visualization using Matplotlib.
- GUI development using Tkinter.
- Excel and PDF report generation.
- Building an end-to-end AI/ML application.

---

## 👩‍💻 Author

**Kanna Kavya**

Python | AI/ML | Deep Learning | Computer Vision

---

## ⭐ Acknowledgements

- FER-2013 dataset contributors.
- TensorFlow and Keras documentation.
- OpenCV documentation.
- Python community.

---

<p align="center">
  <b>Facial Expression Recognition System</b>
  <br>
  Developed using Python, Deep Learning and Computer Vision.
</p>