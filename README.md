# GlucoSense 🩸

> **Non-invasive blood glucose estimation** using photoplethysmography (PPG) signals and a Dual-Branch CNN + Tabular Fusion deep learning model.

GlucoSense is a full-stack research-to-product system that spans embedded hardware firmware, a signal processing pipeline, an ML training framework, and an Android companion app.

---

## 📁 Repository Structure

```
Clutch_Fr/
├── firmware/                            # ESP32 Arduino firmware
│   └── serial_monitor.ino              # Multi-sensor acquisition & serial output
│
├── frontend/                            # Android companion app (Kotlin)
│   └── app/src/main/
│       ├── AndroidManifest.xml
│       ├── java/com/glucosense/         # Kotlin source files
│       └── res/                         # Layouts, drawables, navigation
│
├── ml_models/                           # Python ML training & benchmarking
│   ├── deepfusion_model/                # CNN + Tabular fusion model
│   │   ├── config.py                   # Paths & hyperparameter defaults
│   │   ├── model.py                    # Keras model definition
│   │   ├── glucose_model.py            # Glucose predictor wrapper
│   │   ├── data_pipeline.py            # Data loading & windowing
│   │   ├── train.py                    # Training entry point
│   │   ├── internals.py                # Layer internals export
│   │   ├── metrics_utils.py            # RMSE, MAE, Clarke EGA helpers
│   │   ├── feature_ablation/           # Feature ablation study runner
│   │   └── artifacts/                  # Saved models, logs, reports, splits
│   └── benchmark_suite/                # Baseline model benchmarks
│       ├── models.py                   # XGBoost, LightGBM, LSTM baselines
│       ├── shared_pipeline.py          # Shared data loading & split logic
│       └── run_benchmarks.py           # Benchmark entry point
│
├── vitaldb/                             # PPG signal processing pipeline
│   ├── extract_vitaldb.py              # Downloads & extracts VitalDB cases
│   ├── noise_filter_vitaldb_segments.py # 12-step noise filtering pipeline
│   ├── clean_dataset.py                # Dataset cleaning & metadata alignment
│   └── dataset/                        # Processed data (not tracked in git)
│
├── requirements.txt                     # Full pip dependency list
├── environment.yml                      # Conda environment definition
├── run_dashboard.bat                   # Windows launcher for Streamlit dashboard
├── .gitignore
└── README.md
```

---

## 🧠 How It Works

### 1. Hardware Layer — `firmware/`
An **ESP32 microcontroller** reads data from a multi-sensor array:
- **MAX86916** — PPG (IR + Red + Green + Blue channels)
- **BH1750** — Ambient light sensor
- **DS18B20** — Skin temperature sensor
- **ISM330DHCX** — IMU (Accelerometer + Gyroscope)
- **MMC5983MA** — Magnetometer

The firmware outputs a structured JSON stream over USB serial at 100 Hz.

### 2. Signal Processing — `vitaldb/`
A **12-step noise filtering pipeline** processes raw 5-minute PPG segments (500 Hz) from the [VitalDB](https://vitaldb.net) clinical database:

| Step | Operation |
|------|-----------|
| 1 | Flatline / dead signal rejection |
| 2 | Spike & glitch removal (MAD-based) |
| 3 | Powerline notch filter (50 Hz IIR) |
| 4 | DC offset removal |
| 5 | Baseline wander removal (30s moving average) |
| 6 | 4th-order Butterworth bandpass (0.5–8.0 Hz) |
| 7 | Sub-window motion artifact zeroing |
| 8 | Z-score normalisation |
| 9 | Polyphase resampling (100 Hz → 500 Hz) |
| 10 | Peak detection & rhythm check |
| 11 | 33-feature HRV & morphology extraction |
| 12 | Composite quality scoring & tier assignment |

Segments are tiered into **High (Tier 2)**, **Medium (Tier 1)**, and **Low / rejected (Tier 0)**.

### 3. Machine Learning — `ml_models/`
A **Dual-Branch Fusion Neural Network** (Keras/TensorFlow) predicts blood glucose (mg/dL):

```
PPG Waveform (10,000 samples)          Tabular Features (33,)
        │                                       │
  5× Conv1D + BN                        3× Dense + BN
  GlobalAveragePooling                  Dense (64)
  Dense (256, 30% dropout)                      │
        │                                       │
        └──────────── Concatenate ──────────────┘
                           │
                    Fusion Dense (256 → 128)
                           │
                  Linear Output → Glucose (mg/dL)
```

**Training**: Huber loss, Adam optimizer, Monte Carlo dropout for uncertainty estimation.  
**Baselines** (`benchmark_suite/`): XGBoost, LightGBM, Ridge, SVR, and LSTM on shared data splits.

### 4. Android App — `frontend/`
A **Kotlin Android app** (API 26+, Material Design) that:
- Displays real-time glucose readings
- Shows trend charts (MPAndroidChart)
- Stores history locally (Room database)
- Supports biometric authentication
- Sends alerts and notifications

---

## ⚡ Quick Start

### Prerequisites
- Python 3.13+
- Conda (recommended) or pip
- Android Studio (Hedgehog or newer) — for the app
- Arduino IDE 2.x + ESP32 board support — for firmware

### 1. Clone the repository
```bash
git clone https://github.com/anshulkasat/Clutch_Fr.git
cd Clutch_Fr
```

### 2. Set up the Python environment
```bash
# Option A — Conda (recommended)
conda env create -f environment.yml
conda activate glucosense

# Option B — pip
pip install -r requirements.txt
```

### 3. Prepare the dataset
```bash
# Download and extract VitalDB segments
python vitaldb/extract_vitaldb.py

# Run the noise-filtering pipeline (generates the .npy + .csv files)
python vitaldb/noise_filter_vitaldb_segments.py

# Optionally regenerate diagnostic plots
python vitaldb/noise_filter_vitaldb_segments.py --plots
```

> **Note:** The large `.npy` binary files are excluded from git. You must regenerate them locally.

### 4. Train the model

Run from the repo root:

```bash
# Windows
set PYTHONPATH=ml_models

# Linux / macOS
export PYTHONPATH=ml_models

# Smoke test (fast validation)
python -m deepfusion_model.train --smoke-test

# Full training run
python -m deepfusion_model.train

# Run baseline benchmarks
python -m benchmark_suite.run_benchmarks --smoke-test

# Feature ablation study
python -m deepfusion_model.feature_ablation.run_ablation --smoke-test
```

### 5. Run the Streamlit dashboard (Windows)
```bat
run_dashboard.bat
```

### 6. Flash firmware
Open `firmware/serial_monitor.ino` in the Arduino IDE, select your ESP32 board + COM port, and upload.

### 7. Build the Android app
Open `frontend/` in Android Studio and run on a device or emulator (API 26+).

---

## 📦 Dependencies

### Python (key packages)
| Package | Version | Purpose |
|---------|---------|---------|
| TensorFlow | 2.21.0 | Deep learning framework |
| Keras | 3.14.1 | Model API |
| NumPy | 2.4.6 | Numerical arrays |
| SciPy | 1.17.1 | Signal processing filters |
| Pandas | 3.0.3 | Data manipulation |
| scikit-learn | 1.8.0 | Baseline models & preprocessing |
| Streamlit | 1.57.0 | Real-time dashboard |
| Optuna | 4.5.0 | Hyperparameter optimisation |
| pyserial | 3.5 | Serial communication with ESP32 |

### Android
| Library | Purpose |
|---------|---------|
| Kotlin + AndroidX | Core app framework |
| MPAndroidChart | Glucose trend visualisation |
| Room | Local SQLite database |
| Navigation Component | In-app navigation |
| Biometric API | Fingerprint / face authentication |
| Material Design 3 | UI components |

---

## 📊 Model Artifacts

Training outputs are saved to:
```
ml_models/deepfusion_model/artifacts/
├── models/      # Saved Keras models (.keras)
├── logs/        # Training history JSON
├── reports/     # Per-fold evaluation metrics
└── splits/      # Train/val/test case manifests
```

Benchmark results: `ml_models/deepfusion_model/artifacts/benchmark_results.json`

---

## 🗂️ Key Files Reference

| File | Description |
|------|-------------|
| `firmware/serial_monitor.ino` | ESP32 multi-sensor firmware |
| `vitaldb/noise_filter_vitaldb_segments.py` | 12-step PPG signal processing pipeline |
| `vitaldb/extract_vitaldb.py` | VitalDB dataset downloader |
| `ml_models/deepfusion_model/model.py` | Dual-branch Keras model architecture |
| `ml_models/deepfusion_model/train.py` | Model training script |
| `ml_models/deepfusion_model/config.py` | Hyperparameters & path config |
| `ml_models/benchmark_suite/models.py` | Baseline model implementations |
| `frontend/` | Android app source |
| `requirements.txt` | Python pip dependencies |
| `environment.yml` | Conda environment spec |

---

## 🔬 Research Context

GlucoSense targets **non-invasive continuous glucose monitoring (CGM)** using consumer-grade PPG sensors. The approach:
1. Collects multi-modal physiological data via wearable ESP32 hardware.
2. Extracts clinically validated HRV + morphology features alongside raw PPG waveforms.
3. Fuses both signal types in a CNN + tabular deep learning architecture.
4. Estimates blood glucose (mg/dL) without any skin puncture.

---

## 📝 License

This project is part of academic research. Please contact the authors before reuse.

---

*Built with ❤️ by the GlucoSense team.*
