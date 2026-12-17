# VISION-X | AI-Powered Smart Object Detection & Sorting System

A modular, portfolio-grade computer vision and virtual robotic sorting dashboard built with **Python**, **Streamlit**, **Ultralytics YOLOv8**, **OpenCV**, **Pandas**, **NumPy**, and **Plotly**.

---

## Key Features

- **Real AI Object Detection:** Uses pretrained `YOLOv8n` (`yolov8n.pt`, COCO 80-class dataset) for real-time bounding-box detection on uploaded JPG/PNG images or live webcam captures.
- **Smart Sorting Simulation:** A software-level state machine that routes real YOLO detection labels across an animated virtual conveyor belt into configurable bins (*Recyclables*, *Electronics*, *Food & Organic*, *Office & General*, *Unassigned*).
- **Live Analytics Dashboard:** Interactive dark-themed Plotly charts (category distribution, confidence histogram, detection timeline, category share) computed strictly from real session detections—no mock data.
- **Detection History & Export:** In-memory session log with CSV export and annotated PNG downloads.
- **Clean Modular Architecture:** Strict separation between UI (`app.py`), inference (`modules/detector.py`), sorting logic (`modules/sorting_simulator.py`), and analytics (`modules/analytics.py`).

---

## Project Structure

```text
vision-x/
├── app.py                      # Streamlit UI & session orchestration
├── requirements.txt            # Minimal Python dependencies
├── README.md                   # Documentation & interview guide
├── .gitignore
├── modules/
│   ├── __init__.py
│   ├── detector.py             # Input validation, YOLOv8 inference, bbox rendering
│   ├── sorting_simulator.py    # Bin mapping rules & animated conveyor belt
│   └── analytics.py            # Session DataFrames & Plotly chart builders
├── assets/
├── outputs/
└── tests/
    └── test_vision_x.py        # pytest unit test suite
    **Live Demo:** [Launch VISION-X on Render](https://your-vision-x-url.onrender.com)
*(Note: Hosted on Render's free tier, so the app may take ~30–60 seconds to wake up if it has been idle.)*