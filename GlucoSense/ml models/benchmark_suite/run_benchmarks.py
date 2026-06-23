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


# ---------------------------------------------------------------------------
# DL runners expose trainable parameter counts when called with return_params=True.
# Sklearn runners do not accept that kwarg — listed here so _run_one knows which
# models to query for parameter counts.
# ---------------------------------------------------------------------------
_DL_RUNNERS = {run_wave_cnn, run_cnn_lstm, run_cnn_attention, run_xgboost_cnn}


RESULTS_PATH = REPORTS_DIR / "benchmark_smoke_results.json"


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute the full reporting suite: MAE, RMSE, R², MARD, Clarke A–E %."""
    return {
        "mae": float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else np.nan,
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else np.nan,
        "r2": compute_r2(y_true, y_pred),
        "mard_pct": compute_mard(y_true, y_pred),
        **clarke_error_grid(y_true, y_pred),
    }


def _count_trainable_params(runner: Callable, data, random_state: int, smoke_test: bool) -> int | None:
    """Build the Keras model and return its trainable parameter count.

    Only called for DL runners. Returns None for sklearn models.
    The model is built but not trained — parameter count is architecture-only.
    """
    import importlib
    tf = importlib.import_module("tensorflow")
    keras = importlib.import_module("tensorflow.keras")
    layers = importlib.import_module("tensorflow.keras.layers")

    from benchmark_suite.models import (
        _build_wave_cnn, _build_cnn_lstm, _build_cnn_attention,
    )

    tf.keras.utils.set_random_seed(random_state)
    timesteps = data.X_wave_train.shape[1]
    tab_dim = data.X_tabular_train.shape[1]

    try:
        if runner is run_wave_cnn:
            m = _build_wave_cnn(keras, layers, timesteps)
        elif runner is run_cnn_lstm:
            m = _build_cnn_lstm(keras, layers, timesteps, tab_dim)
        elif runner is run_cnn_attention:
            m = _build_cnn_attention(keras, layers, timesteps, tab_dim)
        elif runner is run_xgboost_cnn:
            # XGBoost+CNN: report only the CNN extractor params (XGBoost has no
            # traditional "parameter" count in the neural-net sense)
            m = _build_wave_cnn(keras, layers, timesteps)
        else:
            return None
        return int(np.sum([np.prod(v.shape) for v in m.trainable_weights]))
    except Exception:
        return None


def _run_one(name: str, runner: Callable, data, smoke_test: bool = False) -> dict:
    is_dl = runner in _DL_RUNNERS

    # --- Count trainable parameters (DL only, before training) ---
    trainable_params = None
    if is_dl:
        trainable_params = _count_trainable_params(
            runner, data,
            random_state=int(DEFAULT_CONFIG["random_seed"]),
            smoke_test=smoke_test,
        )

    # --- Train + predict, measure wall-clock runtime ---
    start = time.perf_counter()
    preds = runner(data, random_state=int(DEFAULT_CONFIG["random_seed"]), smoke_test=smoke_test)
    runtime = time.perf_counter() - start

    metrics = _metrics(data.y_test, preds)
    return {
        "model": name,
        "metrics": metrics,
        "n_test_samples": int(len(data.y_test)),
        "runtime_sec": round(runtime, 3),
        # trainable_parameters is an integer for DL models, null for sklearn models
        "trainable_parameters": trainable_params,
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
        ("LightGBM", run_lightgbm),
        ("XGBoost", run_xgboost),
        ("Random Forest", run_random_forest),
        ("MLP", run_mlp),
        ("SVR", run_svr),
    ]

    results = {
        "smoke_test": bool(args.smoke_test),
        "shared_split_manifest": str(data.split_manifest_path),
        "shared_windowing": {"window_size": DEFAULT_CONFIG["window_size"], "step": DEFAULT_CONFIG["step"]},
        "window_counts": counts,
        "n_test_samples": int(len(data.y_test)),
        "models": [],
    }

    for name, runner in registry:
        print(f"[START] {name}", flush=True)
        try:
            model_result = _run_one(name, runner, data, smoke_test=bool(args.smoke_test))
            results["models"].append(model_result)
            print(
                f"[DONE] {name} runtime_sec={model_result['runtime_sec']} "
                f"mae={model_result['metrics']['mae']:.4f} rmse={model_result['metrics']['rmse']:.4f}",
                flush=True,
            )
        except Exception as exc:
            results["models"].append(
                {
                    "model": name,
                    "status": "failed",
                    "error": str(exc),
                    "trainable_parameters": None,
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
