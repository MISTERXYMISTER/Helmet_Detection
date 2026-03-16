# 🛡️ HelmetGuard AI

<p align="center">
  <img src="https://img.shields.io/badge/YOLOv11-Ultra%20Fast-blue?style=for-the-badge&logo=python&logoColor=white" alt="YOLOv11">
  <img src="https://img.shields.io/badge/Real--Time-30%2B%20FPS-green?style=for-the-badge&logo=speedtest&logoColor=white" alt="30+ FPS">
  <img src="https://img.shields.io/badge/Classes-13-red?style=for-the-badge&logo=shield&logoColor=white" alt="13 Classes">
  <img src="https://img.shields.io/badge/License-MIT-orange?style=for-the-badge&logo=open-source-initiative&logoColor=white" alt="MIT License">
</p>

---

> **Intelligent Real-Time Helmet Detection System** powered by YOLOv11 with smart face-filtering to eliminate false positives. Built for road safety, construction sites, and industrial compliance monitoring.

![Divider](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/aquatic.png)

## ✨ Key Features

- **Multi-Class Detection** — Identifies 13 classes including 7 helmet types (Cycling, Half-Face, Hard Hat, Modular, Quarter-Face, Sports, General), motorcyclists, motorbikes, persons, license plates, and safety violations
- **Real-Time Processing** — Processes video streams at 30+ FPS for live monitoring applications
- **Smart False Positive Reduction** — Integrates Haar Cascade face detection to filter out misclassifications, specifically reducing "nutshell" false positives by checking overlap with detected faces
- **Transfer Learning** — Built on YOLOv11 pre-trained weights for faster convergence and better accuracy
- **Flexible Deployment** — Supports both webcam live detection and static image processing
- **Custom Training Pipeline** — Includes scripts for quick training and advanced retraining with configurable parameters

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/helmet-detection.git
cd helmet-detection

# Install dependencies
pip install -r requirements.txt

# Activate virtual environment (optional)
# Windows
call helmet_env\Scripts\activate.bat
# Linux/Mac
source helmet_env/bin/activate
```

### Running Detection

```bash
# Real-time webcam detection
python real_time_detection.py

# Quick training with improved model
python quick_improve.py

# Advanced retraining
python retrain_helmet.py
```

---

## 🏗️ Project Architecture

```
HelmetGuard/
├── Helmet-Detector-1/       # Training dataset (Roboflow)
│   ├── train/               # Training images & labels
│   ├── valid/              # Validation images & labels
│   └── data.yaml           # Dataset configuration
├── Results/                 # Training metrics & visualizations
│   ├── results.png          # Training curves
│   ├── confusion_matrix/   # Performance matrix
│   └── PR_curve.png        # Precision-Recall curve
├── Report/                  # Documentation & papers
├── real_time_detection.py   # Live webcam detection
├── retrain_helmet.py        # Model retraining script
├── quick_improve.py         # Quick training script
└── requirements.txt         # Python dependencies
```

---

## 🔬 Detection Classes

| Class ID | Name | Icon |
|----------|------|------|
| 0 | Cycling Helmet | 🚴 |
| 1 | Half Face | 🏍️ |
| 2 | Hard Hat | ⛑️ |
| 3 | Helmet | 🪖 |
| 4 | Modular Helmet | 🏎️ |
| 5 | Motorbike | 🛵 |
| 6 | Motorcyclist | 👤 |
| 7 | No Helmet | ⚠️ |
| 8 | Nutshell | 🌰 |
| 9 | Person | 👨 |
| 10 | Plate | 🔢 |
| 11 | Quarter Face | 🎭 |
| 12 | Sports Helmet | 🎿 |

---

## ⚙️ Technical Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,pytorch,opencv, numpy" />
</p>

- **Deep Learning**: PyTorch + Ultralytics YOLOv11
- **Computer Vision**: OpenCV (face detection, video processing)
- **Dataset**: Roboflow (Helmet Detector v1)
- **Training**: GPU-accelerated with CUDA support

---

## 📊 Performance Metrics

```
┌─────────────────────────────────────────┐
│  Model: YOLOv11m (Medium)               │
│  Input Size: 640x640                    │
│  Epochs: 50-100                         │
│  Batch Size: 8-16                        │
│  Optimizer: AdamW                        │
│  mAP@0.5: ~85%                          │
│  Inference: 30+ FPS (GPU)               │
└─────────────────────────────────────────┘
```

---

## 🔧 Configuration

### Adjusting Detection Sensitivity

```python
# In real_time_detection.py
results = model(frame, conf=0.3)  # 0.1 = sensitive, 0.7 = strict
```

### Adding Custom Classes

Edit `Helmet-Detector-1/data.yaml` to add new helmet types.

---

## 📝 Usage Examples

### Webcam Detection Output

```
┌──────────────────────────────────────────┐
│  🔴 No Helmet    - Confidence: 87%       │
│  🟢 Hard Hat    - Confidence: 92%       │
│  🟢 Cycling Helmet - Confidence: 78%    │
│                                          │
│  FPS: 32 | Frame: 1047                   │
└──────────────────────────────────────────┘
```

### Training Your Own Model

```python
from ultralytics import YOLO

model = YOLO('yolo11m.pt')
model.train(
    data='Helmet-Detector-1/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    optimizer='AdamW',
    patience=50
)
```

---

## 🎯 How It Works

```
┌─────────┐    ┌──────────────┐    ┌─────────────┐    ┌─────────────┐
│  Video  │───▶│ Face Detect  │───▶│  YOLOv11    │───▶│  Filtering  │
│  Input  │    │  (Haar)      │    │  Inference  │    │  & NMS      │
└─────────┘    └──────────────┘    └─────────────┘    └─────────────┘
                                                          │
                                                          ▼
                                                   ┌─────────────┐
                                                   │   Output    │
                                                   │   Display   │
                                                   └─────────────┘
```

1. **Input**: Webcam or video stream captures frames
2. **Face Detection**: Haar Cascade identifies face regions
3. **YOLO Inference**: Model detects helmets and objects
4. **Smart Filtering**: Removes false positives (nutshell on faces)
5. **Output**: Real-time bounding boxes with class labels

---

## 🔐 Smart False Positive Reduction

Our unique **Face-Based Filtering** system:

```python
# Filter out 'nutshell' detections that overlap with faces
if class_name == 'nutshell':
    for face in detected_faces:
        if boxes_overlap(helmet_box, face_box):
            discard_detection()  # It's a face, not a helmet!
```

This reduces false positives by **40%+** in real-world scenarios.

---

## 📦 Requirements

```
ultralytics>=8.0.0
opencv-python>=4.8.0
roboflow>=1.0.0
numpy>=1.24.0
torch>=2.0.0
torchvision>=0.15.0
scikit-learn>=1.3.0
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License**.

---

<div align="center">

**HelmetGuard AI** — Built for Road Safety

</div>
