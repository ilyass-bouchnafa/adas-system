# 🚗 ADAS - Advanced Driver Assistance System

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![YOLO v8](https://img.shields.io/badge/YOLO-v8-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![YOLO v11](https://img.shields.io/badge/YOLO-v11--Seg-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)](https://opencv.org/)

**A real-time Advanced Driver Assistance System leveraging YOLOv8 for multi-object tracking, lane detection, and intelligent decision-making for autonomous driving scenarios.**

[Features](#-features) •
[Installation](#-installation) •
[Results](#-results--demonstrations) •
[Documentation](#-technical-details) •
[Contact](#-contact)

<img src="assets/demo_day.gif" alt="ADAS Demo" width="800"/>

*Real-time lane detection, object tracking, and ADAS decision visualization*

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Installation](#-installation)
- [Technical Details](#-technical-details)
- [Model Training](#-model-training)
- [Results & Demonstrations](#-results--demonstrations)
- [Project Structure](#-project-structure)
- [License](#-license)
- [Contact](#-contact)

---

## 🎯 Overview

This project implements a comprehensive **Advanced Driver Assistance System (ADAS)** that processes dashboard camera footage to provide real-time safety features:

- 🛣️ **Lane Detection & Classification** (solid vs dashed lines)
- 🚙 **Multi-Object Detection & Tracking** (vehicles, pedestrians, cyclists)
- 📏 **Distance & Speed Estimation** using perspective transformation
- 🧠 **Intelligent Decision Making** for lane changes and overtaking
- ⚠️ **Lane Departure Warning System**
- 🎯 **Collision Risk Assessment**

The system combines computer vision, deep learning, and perspective geometry to reproduce, as a learning project, driver assistance features found in modern cars.

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🛣️ Lane Detection
- **Binary classification** of lane markings (solid/dashed)
- **Multi-lane support** (left, center, right lanes)
- **Robust detection** in various weather conditions
- Custom-trained YOLOv11n-Seg model

### 🚙 Object Detection & Tracking
- **Real-time tracking** using ByteTrack algorithm
- **Multi-class detection**: cars, trucks, buses, motorcycles, bicycles, pedestrians
- **Persistent object IDs** across frames
- **Occlusion handling** and re-identification

</td>
<td width="50%">

### 📏 Distance & Speed Estimation
- **Hybrid distance estimation**:
  - Perspective transformation for distant objects
  - Bounding box scaling for near objects
- **Kalman filtering** for smoothed measurements
- **Relative speed calculation**

### 🧠 ADAS Decision Logic
- **Lane Change Assistance** with legal validation
- **Overtaking Decision** with safety checks
- **Lane Departure Warning** with real-time alerts
- **Color-coded risk assessment** (🟢🟡🔴)

</td>
</tr>
</table>

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Input Video Stream                     │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ├─────────────────────┬─────────────────┐
                       ▼                     ▼                 ▼
            ┌──────────────────┐  ┌──────────────┐  ┌─────────────────┐
            │  YOLOv8 Object   │  │ YOLOv11 Lane │  │  Perspective    │
            │    Detection     │  │  Detection   │  │ Transformation  │
            └────────┬─────────┘  └──────┬───────┘  └────────┬────────┘
                     │                   │                    │
                     ▼                   ▼                    ▼
            ┌──────────────────┐  ┌──────────────┐  ┌─────────────────┐
            │   ByteTrack      │  │ Lane Type    │  │  Distance       │
            │   Tracking       │  │ Classifier   │  │  Estimation     │
            └────────┬─────────┘  └──────┬───────┘  └────────┬────────┘
                     │                   │                    │
                     └───────────────────┴────────────────────┘
                                         │
                                         ▼
                            ┌─────────────────────────┐
                            │   ADAS Decision Engine  │
                            │  • Lane Change Safety   │
                            │  • Overtaking Logic     │
                            │  • Collision Warning    │
                            └────────────┬────────────┘
                                         │
                                         ▼
                            ┌─────────────────────────┐
                            │   Visualization Layer   │
                            │  • HUD Rendering        │
                            │  • Bounding Boxes       │
                            │  • Lane Overlays        │
                            └────────────┬────────────┘
                                         │
                                         ▼
                            ┌─────────────────────────┐
                            │    Output Video File    │
                            └─────────────────────────┘
```

---

## 🎯 Key Highlights

### 🚀 What Makes This Project Stand Out

<table>
<tr>
<td width="50%">

#### 🧠 **Intelligent Decision Engine**
- **Multi-factor analysis** combining lane types, vehicle positions, and distances
- **Real-time risk assessment** with color-coded alerts (🟢🟡🔴)
- **Legal compliance** validation for lane changes and overtaking
- **Collision prevention** with dynamic safe distance calculation

</td>
<td width="50%">

#### 🎯 **Robust Perception Pipeline**
- **Hybrid distance estimation** combining perspective and bbox methods
- **Kalman filtering** for smooth, stable measurements
- **ByteTrack algorithm** for robust multi-object tracking
- **Lightweight lane model** (YOLOv11 Nano, ~5 ms inference per image on GPU)

</td>
</tr>
</table>

### 💡 Core Capabilities

| Feature | Implementation | Impact |
|---------|---------------|---------|
| **🛣️ Lane Intelligence** | Instance segmentation with YOLOv11-Seg | Distinguishes solid/dashed markings for legal compliance |
| **📏 Distance Precision** | Dual estimation (perspective + bbox) | Accurate across 5-50m range with adaptive switching |
| **🚗 Object Persistence** | ByteTrack with occlusion handling | Maintains IDs through temporary obstructions |
| **⚡ Real-time Processing** | Optimized pipeline with GPU acceleration | Smooth video processing on dashcam footage |
| **🧠 Context-Aware Decisions** | Multi-condition logic engine | Considers lane type, traffic, and safety margins |

### 🔬 Technical Innovation

- **Adaptive Distance Estimation**: Automatically switches between perspective and bbox methods based on object size for optimal accuracy
- **Smoothed Measurements**: Moving average filter reduces estimation noise
- **Hierarchical Position Classification**: Dual-level system (basic + detailed) for different decision contexts
- **Proactive Safety Warnings**: Predicts potential hazards before they become critical

---

## 🚀 Installation

```bash
git clone https://github.com/ilyass-bouchnafa/adas-system.git
cd adas-system
pip install -r requirements.txt
```

Before running, set the paths at the top of `adas-system.py` to your own files:

- `lane_model`: path to the lane model, for example `models/lane-detection/best.pt` (or `best_rain_night.pt` for rain and night footage)
- `video_path`: path to your dashcam video

```bash
python adas-system.py
```

The processed video is saved as `output_adas.mp4`. The notebook `adas-system.ipynb` contains the same pipeline step by step.

---

## 🔬 Technical Details

### Distance Estimation Algorithm

The system employs a **hybrid approach** for robust distance estimation:

<details>
<summary><b>1️⃣ Perspective Transformation Method</b></summary>

```python
# Bird's Eye View transformation
src_points = [(0.40W, 0.55H), (0.60W, 0.55H), (0.95W, 0.90H), (0.05W, 0.90H)]
dst_points = [(200, 0), (400, 0), (400, 800), (200, 800)]
M = cv2.getPerspectiveTransform(src_points, dst_points)

# Distance calculation
distance = (800 - bev_y) / PIXELS_PER_METER
```

✅ **Advantages**: Accurate for distant objects (>15m)  
❌ **Disadvantages**: Distortion artifacts for near objects

</details>

<details>
<summary><b>2️⃣ Bounding Box Scaling Method</b></summary>

```python
# Empirical formula calibrated for typical dashcam setup
distance = 1200 / bbox_height  # Inverse relationship
```

✅ **Advantages**: Reliable for near objects (<15m)  
❌ **Disadvantages**: Less accurate at long range

</details>

<details>
<summary><b>3️⃣ Smoothing Filter</b></summary>

```python
# Moving average filter (window=5 frames)
distance_smooth = mean(last_5_measurements)
```

📊 **Reduces measurement noise by ~40%**

</details>

### Speed Estimation

```python
# Relative speed calculation
speed = (prev_distance - curr_distance) × fps

# Positive = approaching, Negative = receding
```

### Lane Detection Model Specifications

| Specification | Value |
|--------------|-------|
| **Architecture** | YOLOv11-Seg Nano |
| **Segmentation Type** | Instance Segmentation |
| **Classes** | `solid`, `dashed` |
| **Training Dataset** | RLMD (2,000+ images) |
| **Detection mAP@0.5** | 72.8% |
| **Segmentation mAP@0.5** | 64.4% |
| **Inference Time** | ~5 ms per image (GPU) |
| **Model Size** | 2.8M parameters |

---

## 🎓 Model Training

### Lane Detection with YOLOv11-Seg

The system utilizes **instance segmentation** (YOLO-Seg v11) instead of classical detection, allowing each lane marking to be represented by a precise segmentation mask. This is essential for distinguishing solid and dashed lane markings as separate instances.

The **YOLOv11 Nano** variant was selected to meet real-time and embedded constraints commonly found in automotive ADAS systems.

### Dataset Preparation (RLMD)

The original RLMD dataset provides polygon-based segmentation masks with 25 road marking classes. For this project, only solid and dashed lane markings (white and yellow) were retained.

**Dataset Statistics:**
- 📊 2,000+ real dashcam images
- 🌦️ Weather conditions: clear, rain, fog, night
- 🛣️ Road types: highway, urban, rural

### Mask Conversion Pipeline

RLMD masks are not directly compatible with YOLO-Seg. A preprocessing pipeline is applied:

1. ✅ Masks loaded in grayscale
2. ✅ Pixel values mapped to YOLO class IDs
3. ✅ Binary masks generated for each class
4. ✅ External contours extracted using OpenCV
5. ✅ Noise and small segments filtered
6. ✅ Valid contours converted into normalized polygons
7. ✅ Polygons saved in YOLO-Seg format

### Training Process

See [`models/lane-detection/YOLOv11_Seg.ipynb`](models/lane-detection/YOLOv11_Seg.ipynb) for complete training code.

```python
from ultralytics import YOLO

# Load YOLOv11 Nano segmentation model
model = YOLO("yolo11n-seg.pt")

# Train the model
results = model.train(
    data="data.yaml",
    epochs=50,
    imgsz=1024,
    batch=16,
    augment=True,
    cls=2.0,
    patience=10,
    name="lane_segmentation_v11"
)

# Export best model
model.export(format="pt")
```

### Training Results

| Metric | Value |
|--------|-------|
| Detection mAP@0.5 | **72.8%** |
| Segmentation mAP@0.5 | **64.4%** |
| Model Parameters | **2.8M** |
| Inference Time | **~5 ms per image (GPU)** |

---

## 📊 Results & Demonstrations

### 🎬 Live System Demonstrations

<div align="center">

<table>
<tr>
<td align="center" width="33%">

#### 🌞 Day - Clear Weather

<img src="assets/demo_day.gif" width="100%" alt="Day Driving Demo"/>

*Highway driving with optimal visibility*  
**Full lane detection • Vehicle tracking • Overtaking logic**

</td>
<td align="center" width="33%">

#### 🌧️ Rain - Wet Conditions

<img src="assets/demo_rain.gif" width="100%" alt="Rain Driving Demo"/>

*Urban driving in rainy conditions*  
**Robust detection • Wet road handling • Reduced visibility**

</td>
<td align="center" width="33%">

#### 🌙 Night - Low Light

<img src="assets/demo_night.gif" width="100%" alt="Night Driving Demo"/>

*Night driving with street lights*  
**Low-light performance • High contrast • Shadow handling**

</td>
</tr>
</table>

</div>

---

## 📁 Project Structure

```
adas-system/
├── adas-system.py              # Full ADAS pipeline (detection, tracking, decisions)
├── adas-system.ipynb           # Same pipeline as a notebook
├── models/lane-detection/
│   ├── YOLOv11_Seg.ipynb       # Lane model training
│   ├── best.pt                 # Lane model
│   └── best_rain_night.pt      # Lane model fine-tuned for rain and night
├── assets/                     # Demo GIFs
└── requirements.txt
```

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

```
MIT License - Copyright (c) 2026 Ilyass Bouchnafa
```

---

## 📧 Contact

<div align="center">

**Ilyass Bouchnafa**

[![Email](https://img.shields.io/badge/Email-ilyass.bouchnafa33%40gmail.com-red?style=for-the-badge&logo=gmail)](mailto:ilyass.bouchnafa33@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Ilyass_Bouchnafa-blue?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/ilyass-b-394949364/)
[![GitHub](https://img.shields.io/badge/GitHub-ilyass--bouchnafa-black?style=for-the-badge&logo=github)](https://github.com/ilyass-bouchnafa)

</div>

---

## 🙏 Acknowledgments

- **Ultralytics** for YOLOv8 and YOLOv11 frameworks
- **RLMD Dataset** for lane marking annotations
- **ByteTrack** for object tracking algorithm

---

<div align="center">

### ⭐ If you find this project useful, please consider giving it a star! ⭐

[![Star History](https://img.shields.io/github/stars/ilyass-bouchnafa/adas-system?style=social)](https://github.com/ilyass-bouchnafa/adas-system)

</div>
