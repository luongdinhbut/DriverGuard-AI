# 🚗 DriverGuard AI — Driver Phone Usage Detection System

<div align="center">

**Real-time driver monitoring system that detects phone usage while driving using computer vision and deep learning.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF6F00?logo=yolo&logoColor=white)](https://docs.ultralytics.com)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-4285F4?logo=google&logoColor=white)](https://mediapipe.dev)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Risk Classification](#-risk-classification)
- [Configuration](#-configuration)
- [API Endpoints](#-api-endpoints)
- [Evaluation](#-evaluation)

---

## 🔍 Overview

**DriverGuard AI** is a real-time driver monitoring system designed to detect and classify phone usage behaviors while driving. The system combines **YOLOv8** object detection with **MediaPipe** face/hand landmark analysis to identify dangerous behaviors such as texting, calling, or holding a phone while driving.

The pipeline processes video frames through concurrent inference modules, applies rule-based risk classification, and uses temporal smoothing to reduce false positives — delivering reliable real-time alerts through a web-based dashboard.

---

## ✨ Key Features

- **📱 Phone Detection** — Fine-tuned YOLOv8 model for accurate phone detection with support for both `.pt` and `.onnx` backends
- **👤 Face Analysis** — MediaPipe FaceLandmarker for head pose estimation (yaw/pitch) to determine driver attention
- **✋ Hand Tracking** — MediaPipe HandLandmarker to assess hand-phone proximity and phone holding behavior
- **⚡ Concurrent Inference** — YOLO, Face, and Hand analyzers run in parallel using `ThreadPoolExecutor`, reducing latency from `A+B+C` to `~max(A,B,C)`
- **🔄 Dynamic Batching** — GPU-optimized batch processing for higher throughput on CUDA-enabled hardware
- **📊 5-Level Risk Classification** — Rule-based risk engine categorizing behaviors from `Safe` to `Texting`
- **⏱ Temporal Smoothing** — Rolling window filter to suppress flickering and reduce false alerts
- **🎯 Camera Calibration** — Manual and auto-calibration for head pose baseline, improving accuracy across different camera setups
- **🌐 Real-time Web Dashboard** — FastAPI + WebSocket-powered monitoring interface with live video feed, risk gauge, and alert history
- **💾 Session Management** — SQLite-backed session tracking with violation recording and screenshot capture

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Video Source                              │
│                  (Webcam / Video File)                           │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Concurrent Inference                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ PhoneDetector│  │ FaceAnalyzer │  │ HandAnalyzer │          │
│  │   (YOLOv8)   │  │ (MediaPipe)  │  │ (MediaPipe)  │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
└─────────┼─────────────────┼─────────────────┼───────────────────┘
          │                 │                 │
          ▼                 ▼                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Feature Builder                               │
│   phone_held · phone_near_ear · head_looking_road · distances   │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Risk Engine                                  │
│   Rule-based classification → risk_level (0–4)                  │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Temporal Filter                                │
│   Rolling window smoothing · Duration escalation · Cooldown     │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Web Dashboard                                 │
│   FastAPI Backend · WebSocket Stream · Session Management       │
│   Real-time Video Feed · Risk Gauge · Alert History             │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🛠 Tech Stack

| Category | Technology |
|----------|-----------|
| **Object Detection** | YOLOv8 (Ultralytics) — Fine-tuned for phone detection |
| **Face Analysis** | MediaPipe FaceLandmarker (Tasks API) |
| **Hand Tracking** | MediaPipe HandLandmarker (Tasks API) |
| **ONNX Runtime** | Alternative inference backend for phone detection |
| **Deep Learning** | PyTorch 2.5.1 (CUDA 12.1) |
| **Web Backend** | FastAPI + Uvicorn + WebSocket |
| **Database** | SQLAlchemy + SQLite |
| **Computer Vision** | OpenCV 4.13 |
| **Frontend** | Vanilla HTML/CSS/JS + Chart.js |
| **Language** | Python 3.12 |

---

## 📁 Project Structure

```
DriverGuard-AI/
├── inference/                  # Core AI pipeline modules
│   ├── main_pipeline.py        # Entry point — concurrent frame processing
│   ├── phone_detector.py       # YOLOv8 wrapper (auto-detect .pt/.onnx)
│   ├── phone_detector_onnx.py  # ONNX Runtime backend
│   ├── face_analyzer.py        # MediaPipe FaceLandmarker
│   ├── hand_analyzer.py        # MediaPipe HandLandmarker
│   ├── feature_builder.py      # Normalize detector outputs → features
│   ├── risk_engine.py          # Rule-based risk classification (0–4)
│   ├── temporal_filter.py      # Rolling window smoothing & escalation
│   ├── dynamic_batcher.py      # GPU batch processing optimizer
│   ├── calibration.py          # Head pose calibration utilities
│   └── config.py               # All tunable thresholds & parameters
│
├── web/
│   ├── backend/
│   │   ├── app.py              # FastAPI routes + WebSocket endpoint
│   │   ├── camera.py           # Camera/video source handler
│   │   ├── session_manager.py  # Session & violation tracking (SQLite)
│   │   └── models.py           # SQLAlchemy ORM models
│   └── frontend/
│       ├── index.html           # Landing page
│       ├── monitor.html         # Real-time monitoring dashboard
│       ├── history.html         # Session history viewer
│       ├── css/style.css        # UI styles
│       └── js/
│           ├── monitor.js       # WebSocket client & UI logic
│           ├── charts.js        # Chart.js timeline visualization
│           └── alerts.js        # Alert notification system
│
├── models/                     # MediaPipe model files (download required)
│   ├── face_landmarker.task
│   └── hand_landmarker.task
│
├── script/                     # Documentation & presentation scripts
│
├── calibrate.py                # Camera calibration script
├── evaluate_pipeline.py        # Pipeline evaluation & metrics
├── test_pipeline.py            # Pipeline testing utilities
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 🚀 Installation

### Prerequisites

- Python 3.12+
- NVIDIA GPU with CUDA 12.1 (recommended) or CPU-only mode
- Webcam or test video file

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/DriverGuard-AI.git
cd DriverGuard-AI
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS
```

### 3. Install PyTorch (choose one)

**With CUDA 12.1 (GPU):**
```bash
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121
```

**CPU only:**
```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download MediaPipe models

```bash
# Face Landmarker
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# Hand Landmarker
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

### 6. Place your YOLOv8 model

Place your fine-tuned YOLOv8 model file (`best.pt` or `best.onnx`) in the project root directory.

---

## 🎮 Usage

### Start the Web Dashboard

```bash
python -m web.backend.app
```

Then open **http://localhost:8000** in your browser.

### Camera Calibration (Recommended)

Run calibration once after positioning the camera. Look straight ahead for the full duration:

```bash
python calibrate.py --source 0              # Webcam
python calibrate.py --source dashcam.mp4    # Video file
python calibrate.py --duration 5            # Custom duration
```

### Evaluate Pipeline Performance

```bash
python evaluate_pipeline.py
```

---

## ⚠️ Risk Classification

The system classifies driver behavior into 5 risk levels:

| Level | Label | Description | Severity |
|:-----:|-------|-------------|:--------:|
| **0** | `safe` | No phone detected | 0.00 |
| **1** | `phone_visible` | Phone visible but not held | 0.10 |
| **2** | `holding` | Phone held, driver looking at road | 0.35–0.40 |
| **3** | `calling` / `distracted` | Phone near ear OR not looking at road | 0.70–0.75 |
| **4** | `texting` | Phone held + looking down + phone in texting zone | 0.95 |

### Temporal Escalation

| Duration | Action |
|----------|--------|
| < 3s | Monitoring only |
| 3–5s | Gentle warning |
| 5–10s | Elevated warning |
| > 10s | Critical alert |

---

## ⚙️ Configuration

All tunable parameters are centralized in [`inference/config.py`](inference/config.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `YOLO_CONF_THRESHOLD` | 0.35 | YOLO detection confidence threshold |
| `PHONE_HAND_DIST_THRESHOLD` | 0.22 | Max hand-phone distance ratio for "held" |
| `PHONE_EAR_DIST_THRESHOLD` | 0.12 | Max phone-ear distance ratio for "calling" |
| `YAW_SCORE_THRESHOLD` | 0.13 | Head yaw threshold for "looking away" |
| `PITCH_SCORE_THRESHOLD` | 0.075 | Head pitch threshold for "looking down" |
| `SMOOTHING_WINDOW_SEC` | 2.5 | Temporal smoothing window duration |
| `ALERT_COOLDOWN_SEC` | 5.0 | Minimum time between alerts |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Landing page |
| `GET` | `/monitor` | Real-time monitoring dashboard |
| `GET` | `/history` | Session history viewer |
| `POST` | `/api/session/start` | Start a monitoring session |
| `POST` | `/api/session/stop` | Stop the active session |
| `GET` | `/api/session/current` | Get current session status |
| `GET` | `/api/sessions` | List all sessions |
| `GET` | `/api/session/{id}/stats` | Detailed session statistics |
| `GET` | `/api/settings` | Get current configuration |
| `PUT` | `/api/settings` | Update configuration |
| `WS` | `/ws/monitor` | WebSocket stream for real-time frames |

---

## 📊 Evaluation

The system includes a comprehensive evaluation pipeline (`evaluate_pipeline.py`) that generates:

- Per-frame risk level analysis
- Precision/recall metrics on annotated video samples
- Latency breakdown per module (YOLO, Face, Hand, Feature, Risk, Temporal)
- FPS benchmarks for different hardware configurations

---

## 📄 License

This project is developed for academic purposes.

---

<div align="center">

**Built with ❤️ using YOLOv8, MediaPipe, and FastAPI**

</div>
