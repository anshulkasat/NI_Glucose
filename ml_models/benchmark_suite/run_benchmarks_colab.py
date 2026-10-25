from __future__ import annotations

import argparse
import json
import uuid
import time
from pathlib import Path
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deepfusion_model import config as dm_config
from deepfusion_model.config import DEFAULT_CONFIG
from deepfusion_model.metrics_utils import clarke_error_grid, compute_mard, compute_r2


RESULTS_PATH = None


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else np.nan,
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else np.nan,
        "r2": compute_r2(y_true, y_pred),
        "mard_pct": compute_mard(y_true, y_pred),
        **clarke_error_grid(y_true, y_pred),
    }


def _epoch_log_path(model_name: str, logs_dir: Path) -> Path:
    safe_name = model_name.lower().replace(" ", "_").replace("+", "plus").replace("/", "_")
    return logs_dir / f"{safe_name}_epoch_history.csv"


def _make_epoch_logger(model_name: str, logs_dir: Path):
    import tensorflow as tf

    class EpochHistoryLogger(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.run_id = str(uuid.uuid4())
            self.rows = []
            self.best = {
                "best_epoch": None,
                "best_val_loss": None,
                "best_val_mae": None,
                "best_val_rmse": None,
                "best_test_loss": None,
                "best_test_mae": None,
                "best_test_rmse": None,
                "best_clarke_a": None,
                "best_clarke_b": None,
                "best_clarke_c": None,
                "best_clarke_d": None,
                "best_clarke_e": None,
                "best_clarke_zone_a": None,
                "best_clarke_zone_b": None,
                "best_clarke_zone_c": None,
                "best_clarke_zone_d": None,
                "best_clarke_zone_e": None,
                "best_test_mard": None,
                "best_test_r2": None,
                "best_model_pat": None,
                "best_model_sca": None,
            }

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            current_val_loss = logs.get("val_loss")
            if current_val_loss is not None and (
                self.best["best_val_loss"] is None or current_val_loss < self.best["best_val_loss"]
            ):
                self.best["best_epoch"] = epoch + 1
                self.best["best_val_loss"] = current_val_loss
                self.best["best_val_mae"] = logs.get("val_mae")
                self.best["best_val_rmse"] = logs.get("val_rmse")
            self.rows.append(
                {
                    "epoch": epoch + 1,
                    "learning_rate": float(logs.get("learning_rate")) if logs.get("learning_rate") is not None else None,
                    "loss": logs.get("loss"),
                    "mae": logs.get("mae"),
                    "rmse": logs.get("rmse"),
                    "val_loss": logs.get("val_loss"),
                    "val_mae": logs.get("val_mae"),
                    "val_rmse": logs.get("val_rmse"),
                    "row_type": "epoch",
                    "run_id": self.run_id,
                    "is_best_epoch": False,
                    "best_epoch": self.best["best_epoch"],
                    "best_loss": self.best["best_val_loss"],
                    "best_val_mae": self.best["best_val_mae"],
                    "best_val_rmse": self.best["best_val_rmse"],
                    "best_test_loss": self.best["best_test_loss"],
                    "best_test_mae": self.best["best_test_mae"],
                    "best_test_rmse": self.best["best_test_rmse"],
                    "best_clarke_a": self.best["best_clarke_a"],
                    "best_clarke_b": self.best["best_clarke_b"],
                    "best_clarke_c": self.best["best_clarke_c"],
                    "best_clarke_d": self.best["best_clarke_d"],
                    "best_clarke_e": self.best["best_clarke_e"],
                    "best_clarke_zone_a": self.best["best_clarke_zone_a"],
                    "best_clarke_zone_b": self.best["best_clarke_zone_b"],
                    "best_clarke_zone_c": self.best["best_clarke_zone_c"],
                    "best_clarke_zone_d": self.best["best_clarke_zone_d"],
                    "best_clarke_zone_e": self.best["best_clarke_zone_e"],
                    "best_test_mard": self.best["best_test_mard"],
                    "best_test_r2": self.best["best_test_r2"],
                    "best_model_pat": self.best["best_model_pat"],
                    "best_model_sca": self.best["best_model_sca"],
                    "resumed_at": None,
                    "resumed_from_epoch": None,
                    "ended_reason": None,
                }
            )

        def finalize(self, y_true, y_pred):
            from deepfusion_model.metrics_utils import clarke_error_grid, compute_mard, compute_r2

            test_metrics = {
                "test_loss": float(np.mean((y_true - y_pred) ** 2)) if len(y_true) else np.nan,
                "test_mae": float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else np.nan,
                "test_rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else np.nan,
                "test_mard": compute_mard(y_true, y_pred),
                "test_r2": compute_r2(y_true, y_pred),
            }
            test_metrics.update(clarke_error_grid(y_true, y_pred))
            summary = {
                "epoch": "summary",
                "learning_rate": None,
                "loss": None,
                "mae": None,
                "rmse": None,
                "val_loss": None,
                "val_mae": None,
                "val_rmse": None,
                "row_type": "test",
                "run_id": self.run_id,
                "is_best_epoch": False,
                "best_epoch": self.best["best_epoch"],
                "best_loss": self.best["best_val_loss"],
                "best_val_mae": self.best["best_val_mae"],
                "best_val_rmse": self.best["best_val_rmse"],
                "best_test_loss": test_metrics["test_loss"],
                "best_test_mae": test_metrics["test_mae"],
                "best_test_rmse": test_metrics["test_rmse"],
                "best_clarke_a": test_metrics["zone_a"],
                "best_clarke_b": test_metrics["zone_b"],
                "best_clarke_c": test_metrics["zone_c"],
                "best_clarke_d": test_metrics["zone_d"],
                "best_clarke_e": test_metrics["zone_e"],
                "best_clarke_zone_a": test_metrics["zone_a"],
                "best_clarke_zone_b": test_metrics["zone_b"],
                "best_clarke_zone_c": test_metrics["zone_c"],
                "best_clarke_zone_d": test_metrics["zone_d"],
                "best_clarke_zone_e": test_metrics["zone_e"],
                "best_test_mard": test_metrics["test_mard"],
                "best_test_r2": test_metrics["test_r2"],
                "best_model_pat": None,
                "best_model_sca": None,
                "resumed_at": None,
                "resumed_from_epoch": None,
                "ended_reason": "completed",
            }
            self.rows.append(summary)

        def flush(self):
            logs_dir.mkdir(parents=True, exist_ok=True)
            path = _epoch_log_path(model_name, logs_dir)
            columns = [
                "epoch",
                "learning_rate",
                "loss",
                "mae",
                "rmse",
                "val_loss",
                "val_mae",
                "val_rmse",
                "row_type",
                "run_id",
                "is_best_epoch",
                "best_epoch",
                "best_loss",
                "best_val_mae",
                "best_val_rmse",
                "best_test_loss",
                "best_test_mae",
                "best_test_rmse",
                "best_clarke_a",
                "best_clarke_b",
                "best_clarke_c",
                "best_clarke_d",
                "best_clarke_e",
                "best_clarke_zone_a",
                "best_clarke_zone_b",
                "best_clarke_zone_c",
                "best_clarke_zone_d",
                "best_clarke_zone_e",
                "best_test_mard",
                "best_test_r2",
                "best_model_pat",
                "best_model_sca",
                "resumed_at",
                "resumed_from_epoch",
                "ended_reason",
            ]
            lines = [",".join(columns)]
            for row in self.rows:
                lines.append(
                    ",".join(
                        "" if row.get(key) is None else str(row.get(key))
                        for key in columns
                    )
                )
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return path

    return EpochHistoryLogger()


def _run_one(name: str, runner, data, smoke_test: bool = False, logs_dir: Path | None = None) -> dict:
    print(f"[START] {name}", flush=True)
    start = time.perf_counter()
    callbacks = []
    epoch_logger = None
    is_dl = name in {"1D-CNN Waveform", "CNN-LSTM", "XGBoost + CNN", "1D CNN + Attention"}
    if logs_dir is not None and is_dl:
        epoch_logger = _make_epoch_logger(name, logs_dir)
        callbacks.append(epoch_logger)

    runner_kwargs = {
        "random_state": int(DEFAULT_CONFIG["random_seed"]),
        "smoke_test": smoke_test,
    }
    if is_dl and callbacks:
        runner_kwargs["callbacks"] = callbacks

    preds = runner(data, **runner_kwargs)
    runtime = time.perf_counter() - start
    epoch_log_file = None
    if epoch_logger is not None:
        epoch_logger.finalize(data.y_test, preds)
        epoch_log_file = str(epoch_logger.flush())
    result = {
        "model": name,
        "metrics": _metrics(data.y_test, preds),
        "runtime_sec": round(runtime, 3),
        "split_manifest": str(data.split_manifest_path),
        "shared_windowing": {
            "window_size": DEFAULT_CONFIG["window_size"],
            "step": DEFAULT_CONFIG["step"],
        },
        "status": "ok",
    }
    if epoch_log_file:
        result["epoch_log_file"] = epoch_log_file
    print(
        f"[DONE] {name} runtime_sec={result['runtime_sec']} "
        f"mae={result['metrics']['mae']:.4f} rmse={result['metrics']['rmse']:.4f}",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--data-dir", type=str, default=None, help="Root folder that contains the dataset/ directory.")
    parser.add_argument("--dataset-npy", type=str, default=None, help="Full path to ppg_noisefiltered_segments_final_v2.npy")
    parser.add_argument("--dataset-csv", type=str, default=None, help="Full path to quality_report2_final_v2.csv")
    parser.add_argument("--reports-dir", type=str, default=None, help="Directory where results JSON will be written.")
    parser.add_argument("--logs-dir", type=str, default=None, help="Directory where per-epoch DL logs will be written.")
    args = parser.parse_args()

    if args.data_dir:
        data_dir = Path(args.data_dir)
        dm_config.DATA_DIR = data_dir
        dm_config.DATASET_DIR = data_dir / "dataset"
    if args.dataset_npy:
        dm_config.DATASET_NPY = Path(args.dataset_npy)
    if args.dataset_csv:
        dm_config.DATASET_CSV = Path(args.dataset_csv)
    if args.reports_dir:
        dm_config.REPORTS_DIR = Path(args.reports_dir)
    logs_dir = Path(args.logs_dir) if args.logs_dir else dm_config.REPORTS_DIR / "epoch_logs"

    from benchmark_suite.models import run_cnn_attention, run_cnn_lstm, run_gpr, run_wave_cnn, run_xgboost_cnn
    from benchmark_suite.shared_pipeline import load_shared_data, shared_window_counts

    global RESULTS_PATH
    RESULTS_PATH = dm_config.REPORTS_DIR / "benchmark_colab_results.json"

    data = load_shared_data()
    counts = shared_window_counts(data)

    registry = [
        ("1D-CNN Waveform", run_wave_cnn),
        ("CNN-LSTM", run_cnn_lstm),
        ("XGBoost + CNN", run_xgboost_cnn),
        ("1D CNN + Attention", run_cnn_attention),
        ("GPR", run_gpr),
    ]

    results = {
        "smoke_test": bool(args.smoke_test),
        "shared_split_manifest": str(data.split_manifest_path),
        "shared_windowing": {"window_size": DEFAULT_CONFIG["window_size"], "step": DEFAULT_CONFIG["step"]},
        "window_counts": counts,
        "models": [],
        "epoch_logs_dir": str(logs_dir),
    }

    for name, runner in registry:
        try:
            results["models"].append(_run_one(name, runner, data, smoke_test=bool(args.smoke_test), logs_dir=logs_dir))
        except Exception as exc:
            results["models"].append(
                {
                    "model": name,
                    "status": "failed",
                    "error": str(exc),
                    "split_manifest": str(data.split_manifest_path),
                    "shared_windowing": {
                        "window_size": DEFAULT_CONFIG["window_size"],
                        "step": DEFAULT_CONFIG["step"],
                    },
                }
            )
            print(f"[FAIL] {name} error={exc}", flush=True)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
