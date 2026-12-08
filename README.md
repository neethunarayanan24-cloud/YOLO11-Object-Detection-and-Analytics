# Real-Time Object Detection and Tracking using YOLO11

An end-to-end computer vision portfolio project using Ultralytics YOLO11, OpenCV, PyTorch, Pandas, and Streamlit.

## Features

- Pretrained YOLO11 image detection
- Video frame-by-frame object detection
- Annotated video export
- Multi-object tracking using ByteTrack
- Structured detection and tracking CSV files
- FPS and inference latency analysis
- Optional custom dataset training and evaluation
- Streamlit image/video demo
- Batch image detection and webcam snapshots
- Video object tracking, unique counts and a count-over-time chart
- Nano, Small and Medium models
- Class filter, confidence and overlap thresholds, display options
- Export annotated images, H.264 video (no audio) and CSV reports

## Quick start: Google Colab

1. Open `notebooks/YOLO11_Real_Time_Object_Detection.ipynb` in Google Colab.
2. Select a GPU runtime if available.
3. Run cells from top to bottom.
4. Upload an image and video when prompted.
5. Review annotated outputs and CSV reports.

Colab is a remote runtime. `cv2.VideoCapture(0)` does not normally access your local laptop webcam. The notebook includes an optional browser-based webcam recording cell.

## Run the Streamlit app locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app downloads `yolo11n.pt` on first run if it is not already available.

## Project structure

```text
YOLO11_Real_Time_Object_Detection/
├── notebooks/
│   └── YOLO11_Real_Time_Object_Detection.ipynb
├── src/
│   ├── detection.py
│   ├── video.py
│   └── tracking.py
├── outputs/
├── reports/
├── app.py
├── requirements.txt
└── README.md
```

## Metrics and interpretation

- **Confidence:** model confidence for a predicted box.
- **IoU:** overlap ratio between two boxes.
- **Precision / Recall:** detection quality measures evaluated against ground-truth labels.
- **mAP50 / mAP50-95:** standard object detection evaluation metrics.
- **Inference FPS:** reciprocal of measured inference time. It is not necessarily end-to-end video playback FPS.

Do not report mAP for an unlabeled test video. Use a labeled validation/test dataset for quantitative accuracy evaluation.

## Custom training

The notebook includes optional transfer learning code. Prepare a YOLO-format dataset and update the `DATA_YAML` path. Check dataset class names, splits, and label files before training.

## Suggested GitHub portfolio description

"Developed an end-to-end object detection and tracking pipeline using YOLO11 and OpenCV. Implemented image and video inference, ByteTrack-based multi-object tracking, structured prediction exports, and inference performance analysis. Built a Streamlit interface for interactive image and video demonstrations."

## Limitations

- The pretrained models recognise the 80 COCO classes only.
- Unique counts can be too high if an object is hidden and then reappears.
- Long videos are slow without a GPU.
