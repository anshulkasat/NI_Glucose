from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PROJECT_ROOT / "vitaldb"
ARTIFACT_DIR = PACKAGE_DIR / "artifacts"
MODELS_DIR = ARTIFACT_DIR / "models"
LOGS_DIR = ARTIFACT_DIR / "logs"
REPORTS_DIR = ARTIFACT_DIR / "reports"
SPLIT_DIR = ARTIFACT_DIR / "splits"

DATASET_NPY = DATA_DIR / "ppg_noisefiltered_segments_final_v2.npy"
DATASET_CSV = DATA_DIR / "quality_report2_final_v2.csv"

DEFAULT_CONFIG = {
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "optimizer_beta_1": 0.9,
    "optimizer_beta_2": 0.999,
    "huber_delta": 10.0,
    "cnn_dropout": 0.30,
    "dense_dropout": 0.20,
    "fusion_dropout": 0.30,
    "random_seed": 42,
    "val_split": 0.15,
    "test_split": 0.15,
    "window_size": 10000,
    "step": 5000,
    "mc_dropout": True,
    "mc_dropout_passes": 30,
    "log_uncertainty": True,
    "smoke_test_rows": 8,
    "smoke_test_epochs": 1,
}
