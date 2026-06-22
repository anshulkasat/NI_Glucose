from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from deepfusion_model.config import DEFAULT_CONFIG, REPORTS_DIR
from deepfusion_model.metrics_utils import clarke_error_grid, compute_mard, compute_r2

from benchmark_suite.models import (
    run_cnn_attention,
    run_cnn_lstm,
    run_gpr,
    run_lightgbm,
    run_mlp,
    run_random_forest,
    run_svr,
    run_wave_cnn,
    run_xgboost,
    run_xgboost_cnn,
)
from benchmark_suite.shared_pipeline import load_shared_data, shared_window_counts


RESULTS_PATH = REPORTS_DIR / "benchmark_smoke_results.json"


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else np.nan,
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else np.nan,
        "r2": compute_r2(y_true, y_pred),
        "mard": compute_mard(y_true, y_pred),
        **clarke_error_grid(y_true, y_pred),
    }


def _run_one(name: str, runner: Callable, data, smoke_test: bool = False) -> dict:
    start = time.perf_counter()
    preds = runner(data, random_state=int(DEFAULT_CONFIG["random_seed"]), smoke_test=smoke_test)
    runtime = time.perf_counter() - start
    metrics = _metrics(data.y_test, preds)
    return {
        "model": name,
        "metrics": metrics,
        "runtime_sec": round(runtime, 3),
        "split_manifest": str(data.split_manifest_path),
        "shared_windowing": {
            "window_size": DEFAULT_CONFIG["window_size"],
            "step": DEFAULT_CONFIG["step"],
        },
        "status": "ok",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    data = load_shared_data()
    counts = shared_window_counts(data)

    registry = [
        ("Random Forest", run_random_forest),
        ("XGBoost", run_xgboost),
        ("LightGBM", run_lightgbm),
        ("SVR", run_svr),
        ("MLP", run_mlp),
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
    }

    model_runners = registry if args.smoke_test else registry
    for name, runner in model_runners:
        try:
            results["models"].append(_run_one(name, runner, data, smoke_test=bool(args.smoke_test)))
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

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
