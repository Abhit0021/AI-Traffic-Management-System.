# AI-Based Predictive and Adaptive Traffic Management System

An academic prototype that detects and tracks vehicles in a traffic video using **YOLOv8n + ByteTrack**, creates traffic observations, forecasts demand with scikit-learn, and compares **fixed-time** and **predictive adaptive** signal control in a four-way intersection simulation.

> **Important:** This is a research/academic simulation. It does not connect to or control real traffic signals. Simulation results are not field measurements.

## Features

- Vehicle detection for COCO classes: car, motorcycle, bus and truck.
- Multi-object tracking with ByteTrack and line-crossing counts.
- Traffic observation windows and density estimation.
- `TESTING` mode to run the complete pipeline on an uploaded traffic video.
- `COLLECTION` mode for periodic camera snapshots and a rolling 48-hour observation dataset.
- Chronological train/validation/test splitting for forecasting, plus a naive baseline.
- Four-way intersection logic with non-conflicting North–South and East–West phases.
- Yellow and all-red clearance intervals.
- Fixed-time versus predictive adaptive controller comparison using identical simulated arrivals.
- Dashboard/report and optional self-tests.

## Repository structure

```text
AI-Traffic-Management-System/
├── src/
│   └── traffic_management.py       # Exported Python source code
├── notebooks/
│   └── AI_Based_Predictive_Adaptive_Traffic_Management.ipynb  # Full Colab notebook
├── Dataset/                  # Created by the notebook at runtime
├── Backups/                  # Created by the notebook at runtime
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

`Dataset/` and `Backups/` are generated when the notebook runs; they are not committed because they may contain collected observations and large files.

## Where is the code?

- **Python source:** [`src/traffic_management.py`](src/traffic_management.py) — executable code cells exported from the notebook in one file.
- **Full notebook:** [`notebooks/AI_Based_Predictive_Adaptive_Traffic_Management.ipynb`](notebooks/AI_Based_Predictive_Adaptive_Traffic_Management.ipynb) — best way to run the project in Google Colab, including video upload and interactive outputs.

The Python export is provided for browsing and code review. The notebook is the recommended entry point because some workflows use Colab-specific upload/camera and display features.

## Run in Google Colab (recommended)

1. Download or clone this repository.
2. Open `notebooks/AI_Based_Predictive_Adaptive_Traffic_Management.ipynb` in Google Colab.
3. Select **Runtime → Run all**.
4. In the operating-mode cell, select `TESTING`.
5. When prompted, upload a traffic video (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` or `.m4v`).
6. Let the notebook finish. Review the detection/tracking output, forecasts, controller comparison and final dashboard.

A fixed camera looking down on the road is recommended. A 1–5 minute clip is a practical starting point. You can also set `VIDEO_PATH` in the configuration cell to a video already stored in Google Drive.

## Run locally

The notebook is designed primarily for Google Colab. To run it locally, install the dependencies below, launch Jupyter, and open the notebook:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

You may need to adapt the notebook's Google Colab upload/camera cells for your local environment. For GPU acceleration, install a PyTorch build compatible with your CUDA setup by following the official PyTorch installation selector.

## Operating modes

| Mode | Purpose |
|---|---|
| `TESTING` | Upload a video and run the detection-to-control demonstration without requiring previously collected data. |
| `COLLECTION` | Capture periodic camera snapshots and maintain a rolling 48-hour observation dataset. |

Colab cannot guarantee uninterrupted 48-hour execution. Runtime timeouts, idle limits and browser/camera availability can interrupt collection. For continuous collection, use an always-on computer or edge device and a suitable camera.

## Methodology notes and limitations

- The pretrained YOLO model uses COCO classes. Auto-rickshaws and bicycles are not separate target classes and may be missed or mislabelled.
- Frame-level visible vehicles, unique tracked vehicles and accumulated detections are different measures; accumulated detections must not be interpreted as unique vehicles.
- Line-crossing counts can be affected by occlusion and tracking ID switches.
- The forecasting dataset may be small. The notebook uses chronological splits and compares against a naive next-equals-current baseline; a short dataset does not establish long-term forecasting reliability.
- For approaches without real video observations, demand can be entered or simulated. Those values are not camera detections.
- The intersection controller is a simplified model. It assumes two safe phases (North–South and East–West), with yellow and all-red clearance. Turning movements do not have separate phases.
- Queueing and controller comparison results are simulation estimates, not real-world traffic engineering validation.

## Main technologies

- Python
- Google Colab / Jupyter
- Ultralytics YOLOv8
- ByteTrack (`lap`)
- OpenCV
- NumPy and pandas
- scikit-learn
- Matplotlib
- joblib

## Reproducibility

The notebook installs a pinned Ultralytics version. Traffic video input, runtime hardware, model downloads and stochastic simulation can affect outputs. Record your input video, runtime configuration and random seeds (where applicable) when reporting results.

## License

This repository is provided under the MIT License. See [`LICENSE`](LICENSE).
