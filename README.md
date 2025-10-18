# Cassava Vision: Real-Time Root Detection, Classification & Measurement System

This project implements a **real-time cassava detection and classification pipeline** for crop research and yield estimation.  
It integrates **object detection (SSD MobileNet)**, **autoencoder verification**, **CNN-based color classification**, **geometric shape analysis**, and **volume estimation** — all accessible via a **PyQt5 desktop GUI**.

---

## 🌾 Overview
The system detects cassava roots in a live webcam feed, verifies authenticity using an autoencoder, classifies root **color and shape**, and estimates physical parameters like **length, thickness, and volume (cm³)** using a calibrated camera model.

It is designed for **real-time agricultural quality assessment** and supports **session logging** by variety and plot.

---

## 🧩 Core Features
- **SSD MobileNet** for cassava detection  
- **Autoencoder verification** to reject false positives  
- **CNN for color classification** (white, yellow, light brown, dark brown)  
- **Shape classification** based on geometric descriptors  
- **Physical measurements** using camera calibration (length, thickness, volume)  
- **Session-based logging** by variety and plot  
- **PyQt5 GUI** with real-time visualization and automatic image saving  

---

## 🗂 Project Structure
```
cassava-vision/
│
├── cassava_gui.py                     # Main application (GUI + pipeline)
├── cassava_color_cnn.h5               # Trained CNN color classifier
├── cassava_autoencoder.h5             # Verification model
├── frozen_inference_graph.pb          # SSD MobileNet detection model
├── ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt  # Detection config
├── calibration.json                   # Camera focal length calibration
├── detection_labels.txt               # Detection labels
├── classification_labels.txt          # Color class labels
├── requirements.txt                   # Dependencies
├── README.md                          # Documentation
└── cassava_logs/                      # Session logs (auto-created)
```

---

## ⚙️ Installation & Setup
### 1️⃣ Clone the repository
```bash
git clone https://github.com/<your-username>/cassava-vision.git
cd cassava-vision
```

### 2️⃣ Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📸 Run the Application
```bash
python cassava_gui.py
```

### On startup:
1. Perform **camera calibration** using a reference object.  
2. Select or create a **cassava variety and plot** session.  
3. The live detection window will launch automatically.  

Detected cassavas are automatically:
- Verified via autoencoder,
- Classified by color and shape,
- Measured for length, thickness, and volume,
- Saved as cropped images with measurements logged to `measurements.csv`.

---

## 🧮 Measurement & Calibration
Camera calibration determines the focal length using a known object:
```json
{
  "focal_length": 1996.5017594962285
}
```
The system uses this to convert pixel measurements into centimeters.

---

## 🔬 Model Details
| Model | Role | Framework |
|--------|------|------------|
| SSD MobileNet | Cassava Detection | OpenCV DNN |
| Autoencoder | Cassava Verification | Keras |
| CNN | Color Classification | Keras |
| Shape Analysis | Morphological | OpenCV |

---

## 💾 Outputs
Each session automatically stores:
- **Images** → `/cassava_logs/<variety>/<plot>/images/`  
- **Measurements** → `/cassava_logs/<variety>/<plot>/measurements.csv`  
- **Config** → `/cassava_logs/<variety>/<plot>/config.json`

Example CSV:
| timestamp | length_cm | thickness_cm | volume_cm3 | shape | color | conf | ae_error |
|------------|------------|---------------|-------------|--------|--------|-----------|
| 2025-10-18T14:22:05 | 12.5 | 3.2 | 100.3 | Cylindrical | Light Brown | 0.94 | 0.011 |

---

## 🧾 Requirements
All dependencies are listed in `requirements.txt`.  
Typical packages include:
```
opencv-python
tensorflow
keras
numpy
pandas
matplotlib
PyQt5
scikit-learn
```

Install via:
```bash
pip install -r requirements.txt
```

---

## 🧠 Future Work
- Integrate disease/stress detection modules  
- Add export to database / cloud dashboard  
- Extend to multi-class cassava grading  

---

## 👨‍💻 Author
**Adeoluwa Oyinlola**  
Applied AI & Data Science | Machine Vision Researcher  

---

## 🪪 License
Licensed under the [MIT License](https://opensource.org/licenses/MIT).
