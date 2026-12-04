<div align="center">

# AI-Based Respiratory Sound Analysis for Disease Detection

**End-to-End Mobile & Deep Learning System for Respiratory Disease Classification**

A client-server healthcare application that captures respiratory audio on mobile devices via Flutter and classifies respiratory conditions on a Python/Flask backend using a hybrid CNN-BiLSTM TensorFlow model (`92.15%` test accuracy) trained on MFCC acoustic features.

[![Flutter](https://img.shields.io/badge/Flutter-Mobile-02569B?style=for-the-badge&logo=flutter&logoColor=white)](https://flutter.dev/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-API-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-CNN%2BBiLSTM-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

</div>

---

## Overview

This project delivers an end-to-end respiratory health screening workflow that pairs a **Flutter** mobile capture interface with a **Flask** inference server powered by a hybrid **CNN + BiLSTM** deep learning model (`resp_model.h5`). By offloading acoustic signal processing and neural inference to the backend, the mobile app acts as a responsive clinical audio sensor and results viewer.

Trained and evaluated on **Asthma Detection Dataset v2**, the system achieves **92.15% test accuracy** across **Asthma, Bronchitis, Pneumonia, and Healthy** classes, demonstrating strong resilience even in complex and noisy acoustic recordings.

---

## System Architecture

The system follows a **Client-Server** architecture that separates mobile audio recording from compute-heavy deep learning inference:

- **Backend (`Python / Flask`):**
  - `ai_server.py`: Main REST API server handling audio uploads via `/predict`, signal preprocessing, MFCC feature extraction, and model inference.
  - `resp_model.h5`: Hybrid deep learning model combining **CNN** and **BiLSTM** layers with **92.15% test accuracy**.
  - `requirements.txt`: Backend dependencies (`tensorflow`, `librosa`, `flask`, `flask-cors`).
- **Frontend (`Flutter Mobile App`):**
  - `lib/screens`: Manages audio recording, HTTP POST requests to the backend API, and diagnostic result visualization.
  - `AndroidManifest.xml`: Declares required microphone, network access, and local testing permissions.

---

## Inference & Signal Processing Pipeline

When a respiratory recording reaches `ai_server.py`, it passes through five sequential stages:

1. **Audio Ingestion:** Receives uploaded audio files via HTTP `POST` at the `/predict` endpoint.
2. **Preprocessing:** Resamples audio signals to **16 kHz** and applies amplitude normalization.
3. **Feature Extraction (MFCC):** Extracts **13 Mel-Frequency Cepstral Coefficients (MFCCs)** to capture the spectral and timbral characteristics of respiratory sounds.
4. **Hybrid CNN-BiLSTM Analysis:** Convolutional (`CNN`) layers extract local spectral patterns while Bidirectional LSTM (`BiLSTM`) layers model temporal dynamics across the breathing sequence.
5. **Diagnostic Prediction:** Outputs the predicted class (**Asthma**, **Bronchitis**, **Pneumonia**, or **Healthy**) along with its confidence score.

---

## Technical Configuration & Optimizations

- **Preloaded Model Memory:** `resp_model.h5` is loaded once into memory at server startup rather than per request, keeping inference latency low.
- **Network & Endpoint Routing:** Configured for local network testing with cleartext HTTP enabled on Android for local development, using `10.0.2.2` for Android emulators and the host machine's local IP address for physical devices.

---

## Project Structure

    respiratory-sound-analysis/
    ├── backend/                 # Flask inference server (ai_server.py)
    │   ├── ai_server.py
    │   ├── resp_model.h5
    │   └── requirements.txt
    └── mobile_app/              # Flutter client application
        ├── lib/
        │   └── screens/
        └── android/
            └── app/src/main/AndroidManifest.xml

---

## Getting Started

### Backend Setup (Python / Flask)

    cd backend
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python ai_server.py

### Frontend Setup (Flutter)

    cd mobile_app
    flutter pub get
    flutter run

---

## Academic Publication & Disclaimer

Findings from this research were accepted for publication in **Nonlinear Science and Intelligent Applications** (**ISSN: 3105-7837**).

> **Medical Disclaimer:** This system is intended for research and educational purposes and does not replace professional medical diagnosis or clinical evaluation.
