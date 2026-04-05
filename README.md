# 🚀 Smart CCTV Analyzer

### 🧠 Real-Time Intelligent Video & Surveillance Analysis System

Smart CCTV Analyzer is an AI-powered computer vision system for real-time object detection and scene understanding using live camera feeds or recorded video. It detects objects such as humans, vehicles, animals, and more, identifies their colors, and generates structured logs that can be exported to CSV for deeper analysis.

---

## ✨ Features

* 🎯 Real-time object detection (human, car, animals, birds, etc.)
* 🎨 Color recognition for detected objects
* 📹 Supports multiple input sources:

  * Webcam (live camera)
  * Video files
  * RTSP/IP camera streams
* 🧾 Structured logging (JSONL → CSV-ready)
* 🖥️ Headless mode for server environments
* ⚙️ Performance tuning for CPU/GPU
* 🚨 Event-based insights (crowd detection, unusual activity)

---

## 📌 Use Cases

* 🏙️ CCTV surveillance & monitoring
* 🚗 Traffic and vehicle analysis
* 🏪 Retail/store analytics
* 🔐 Security monitoring
* 🌆 Smart city systems
* 🐾 Wildlife observation

---

## ⚙️ Installation

```bash
# 1. Create virtual environment
python -m venv venv

# Activate environment
# Linux/Mac:
source venv/bin/activate

# Windows:
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

### ⚡ Optional: GPU Support

Install PyTorch with CUDA support:
https://pytorch.org/get-started/locally/

---

## ▶️ Usage

### 📷 Webcam Input

```bash
python main.py --source webcam
```

### 🎬 Video File

```bash
python main.py --source path/to/video.mp4
```

### 🌐 RTSP Stream

```bash
python main.py --source rtsp://192.168.1.10:554/live
```

---

## 🔧 Advanced Usage

```bash
# Run without display + save logs
python main.py --source webcam --no-display --save-log

# Higher accuracy + GPU + custom confidence
python main.py --source webcam --model yolov8s.pt --device 0 --conf 0.5

# Skip frames for better performance
python main.py --source webcam --skip 2
```

---

## ⚡ Performance Tuning

| Scenario         | Recommendation                         |
| ---------------- | -------------------------------------- |
| 🐢 Low-end CPU   | `--model yolov8n.pt --skip 2`          |
| ⚖️ Mid-range CPU | `--model yolov8s.pt`                   |
| 🚀 GPU available | `--device 0 --model yolov8m.pt`        |
| 📡 RTSP latency  | Reduce buffer size in `video_input.py` |

---

## 📊 Model Comparison

| Model      | Size  | Speed (CPU)              |
| ---------- | ----- | ------------------------ |
| yolov8n.pt | 6 MB  | ~20 FPS                  |
| yolov8s.pt | 22 MB | ~12 FPS                  |
| yolov8m.pt | 52 MB | ~6 FPS (GPU recommended) |

📥 Models are automatically downloaded on first run.

---

## 🧾 Logging Format

Each session log is saved in:

```bash
logs/session_*.jsonl
```

### 📌 Example

```json
{
  "time": "14:23:01",
  "fps": 18.3,
  "counts": {"human": 3, "vehicle": 1},
  "colors": {"human": {"Blue": 2, "Red": 1}},
  "classes": {"vehicle": {"car": 1}},
  "events": ["3 vehicles seen in last 10s"]
}
```

---

## 📤 Exporting to CSV

Logs can be easily converted into CSV for:

* 📊 Excel / Google Sheets
* 📈 Data analysis tools
* 📑 Reporting dashboards

---

## 🔮 Future Enhancements

* 🌐 Web dashboard for live monitoring
* 📩 Alert system (email/SMS notifications)
* 🗺️ Heatmaps & movement tracking
* ☁️ Cloud deployment support

---

## 🛠️ Tech Stack

* 🐍 Python
* 🎥 OpenCV
* 🤖 YOLOv8
* 🔢 NumPy

---

## 📄 License

Specify your license here (MIT recommended)

---

## 👨‍💻 Author

Dibyangshu Ghosh
