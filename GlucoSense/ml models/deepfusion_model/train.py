from __future__ import annotations

import argparse
import csv
import json
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from .config import *
from .data_pipeline import *
from .data_pipeline import count_window_samples
from .internals import export_model_internals
from .metrics_utils import clarke_error_grid, compute_mard, compute_r2
from .model import build_fusion_model, compile_model


def _ensure_dirs():
    for d in [ARTIFACT_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR, SPLIT_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def _save_split_manifest(manifest: dict) -> Path:
    path = SPLIT_DIR / "case_split_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def _filter_rows(rows, limit):
    return rows[: max(1, min(len(rows), limit))]


def _epoch_log_path() -> Path:
    return LOGS_DIR / "deepfusion_epoch_history.csv"


def _json_report_path() -> Path:
    return REPORTS_DIR / "train_summary.json"


class RichTrainingLogger(Callback):
    def __init__(self, total_epochs: int, batch_size: int, train_samples: int, val_samples: int, test_samples: int):
        super().__init__()
        self.run_id = str(uuid.uuid4())
        self.total_epochs = total_epochs
        self.batch_size = batch_size
        self.train_samples = train_samples
        self.val_samples = val_samples
        self.test_samples = test_samples
        self.rows = []
        self.current_epoch_start = None
        self.epoch_durations = []
        self.best = {
            "best_epoch": None,
            "best_val_loss": None,
            "best_val_mae": None,
            "best_val_rmse": None,
        }

    def on_train_begin(self, logs=None):
        print(f"Training started at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        print(f"Run ID: {self.run_id}", flush=True)
        print(f"Training samples: {self.train_samples}", flush=True)
        print(f"Validation samples: {self.val_samples}", flush=True)
        print(f"Test samples: {self.test_samples}", flush=True)
        print(f"Batch size: {self.batch_size}", flush=True)
        print(f"Epoch count: {self.total_epochs}", flush=True)

    def on_epoch_begin(self, epoch, logs=None):
        self.current_epoch_start = time.perf_counter()
        print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting epoch {epoch + 1}/{self.total_epochs}", flush=True)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        duration = None
        if self.current_epoch_start is not None:
            duration = time.perf_counter() - self.current_epoch_start
            self.epoch_durations.append(duration)

        val_loss = logs.get("val_loss")
        if val_loss is not None and (self.best["best_val_loss"] is None or val_loss < self.best["best_val_loss"]):
            self.best["best_epoch"] = epoch + 1
            self.best["best_val_loss"] = val_loss
            self.best["best_val_mae"] = logs.get("val_mae")
            self.best["best_val_rmse"] = logs.get("val_rmse")

        row = {
            "epoch": epoch + 1,
            "learning_rate": logs.get("learning_rate"),
            "loss": logs.get("loss"),
            "mae": logs.get("mae"),
            "rmse": logs.get("rmse"),
            "val_loss": logs.get("val_loss"),
            "val_mae": logs.get("val_mae"),
            "val_rmse": logs.get("val_rmse"),
            "run_id": self.run_id,
            "row_type": "epoch",
            "is_best_epoch": self.best["best_epoch"] == epoch + 1,
            "best_epoch": self.best["best_epoch"],
            "best_val_loss": self.best["best_val_loss"],
            "best_val_mae": self.best["best_val_mae"],
            "best_val_rmse": self.best["best_val_rmse"],
            "test_loss": None,
            "test_mae": None,
            "test_rmse": None,
            "test_mard": None,
            "test_r2": None,
            "test_clarke_zone_a": None,
            "test_clarke_zone_b": None,
            "test_clarke_zone_c": None,
            "test_clarke_zone_d": None,
            "test_clarke_zone_e": None,
            "best_model_pat": None,
            "best_model_sca": None,
            "resumed_at": None,
            "resumed_from_epoch": None,
            "ended_reason": None,
            "epoch_duration_sec": duration,
        }
        self.rows.append(row)

        print(
            f"Epoch {epoch + 1}/{self.total_epochs} "
            f"loss={logs.get('loss', float('nan')):.4f} "
            f"mae={logs.get('mae', float('nan')):.4f} "
            f"rmse={logs.get('rmse', float('nan')):.4f} "
            f"val_loss={logs.get('val_loss', float('nan')):.4f} "
            f"val_mae={logs.get('val_mae', float('nan')):.4f} "
            f"val_rmse={logs.get('val_rmse', float('nan')):.4f} "
            f"duration_sec={duration:.2f}" if duration is not None else "",
            flush=True,
        )

    def finalize(self, *, test_metrics: dict, ended_reason: str):
        self.rows.append(
            {
                "epoch": "summary",
                "learning_rate": None,
                "loss": None,
                "mae": None,
                "rmse": None,
                "val_loss": None,
                "val_mae": None,
                "val_rmse": None,
                "run_id": self.run_id,
                "row_type": "test",
                "is_best_epoch": False,
                "best_epoch": self.best["best_epoch"],
                "best_val_loss": self.best["best_val_loss"],
                "best_val_mae": self.best["best_val_mae"],
                "best_val_rmse": self.best["best_val_rmse"],
                "test_loss": test_metrics.get("test_loss"),
                "test_mae": test_metrics.get("test_mae"),
                "test_rmse": test_metrics.get("test_rmse"),
                "test_mard": test_metrics.get("test_mard"),
                "test_r2": test_metrics.get("test_r2"),
                "test_clarke_zone_a": test_metrics.get("zone_a"),
                "test_clarke_zone_b": test_metrics.get("zone_b"),
                "test_clarke_zone_c": test_metrics.get("zone_c"),
                "test_clarke_zone_d": test_metrics.get("zone_d"),
                "test_clarke_zone_e": test_metrics.get("zone_e"),
                "best_model_pat": None,
                "best_model_sca": None,
                "resumed_at": None,
                "resumed_from_epoch": None,
                "ended_reason": ended_reason,
                "epoch_duration_sec": None,
            }
        )

    def flush(self) -> Path:
        _ensure_dirs()
        path = _epoch_log_path()
        columns = [
            "epoch",
            "learning_rate",
            "loss",
            "mae",
            "rmse",
            "val_loss",
            "val_mae",
            "val_rmse",
            "run_id",
            "row_type",
            "is_best_epoch",
            "best_epoch",
            "best_val_loss",
            "best_val_mae",
            "best_val_rmse",
            "test_loss",
            "test_mae",
            "test_rmse",
            "test_mard",
            "test_r2",
            "test_clarke_zone_a",
            "test_clarke_zone_b",
            "test_clarke_zone_c",
            "test_clarke_zone_d",
            "test_clarke_zone_e",
            "best_model_pat",
            "best_model_sca",
            "resumed_at",
            "resumed_from_epoch",
            "ended_reason",
            "epoch_duration_sec",
        ]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.rows)
        return path


def _evaluate_all_windows(eval_model, ppg, X_tab, target, test_rows, config):
    all_test_ppg, all_test_tab, all_test_y = collect_preview_window_arrays(
        ppg,
        X_tab,
        target,
        test_rows,
        window_size=config["window_size"],
        step=config["step"],
        max_windows=10_000,
    )
    preds = eval_model.predict([all_test_ppg, all_test_tab], verbose=0).reshape(-1) if len(all_test_ppg) else np.array([])
    zones = clarke_error_grid(all_test_y, preds) if len(all_test_y) else {}
    return all_test_y, preds, zones


def _print_val_prediction_probe(model, val_ppg, val_tab, val_y, y_scaler: StandardScaler):
    if len(val_ppg) == 0:
        print("Validation prediction probe skipped: no validation windows", flush=True)
        return
    probe_n = min(32, len(val_ppg))
    probe_preds_scaled = model.predict([val_ppg[:probe_n], val_tab[:probe_n]], verbose=0).reshape(-1)
    probe_preds = _inverse_y(probe_preds_scaled, y_scaler)
    probe_y = np.asarray(val_y[:probe_n], dtype=np.float32).reshape(-1)
    print("Validation prediction probe:", flush=True)
    print(
        f"y_val_probe min={float(np.min(probe_y)):.3f} max={float(np.max(probe_y)):.3f} mean={float(np.mean(probe_y)):.3f}",
        flush=True,
    )
    print(
        f"y_pred_probe min={float(np.min(probe_preds)):.3f} max={float(np.max(probe_preds)):.3f} mean={float(np.mean(probe_preds)):.3f}",
        flush=True,
    )
    print(f"y_pred_probe_first5={probe_preds[:5].tolist()}", flush=True)


def _to_1d(array) -> np.ndarray:
    return np.asarray(array, dtype=np.float32).reshape(-1)


def _inverse_y(y_scaled: np.ndarray, y_scaler: StandardScaler) -> np.ndarray:
    return y_scaler.inverse_transform(_to_1d(y_scaled).reshape(-1, 1)).reshape(-1)


def _fit_and_eval(config: dict, smoke_test: bool = False):
    _ensure_dirs()
    set_all_seeds(int(config["random_seed"]))
    ppg, df = load_and_validate(DATASET_NPY, DATASET_CSV)
    weights = compute_sample_weights(df)
    feature_df, target, cleaned_df = prepare_tabular_data(df)
    train_rows, val_rows, test_rows, split_manifest = split_rows_by_case(
        cleaned_df, config["val_split"], config["test_split"], seed=int(config["random_seed"])
    )
    split_path = _save_split_manifest(split_manifest)
    feature_frame = feature_df.iloc[train_rows] if not smoke_test else feature_df.iloc[_filter_rows(train_rows.tolist(), config["smoke_test_rows"])]
    scaler = fit_scaler(feature_frame.values)
    X_tab = scaler.transform(feature_df.values).astype(np.float32)

    if smoke_test:
        train_rows = np.array(_filter_rows(train_rows.tolist(), config["smoke_test_rows"]))
        val_rows = np.array(_filter_rows(val_rows.tolist(), max(2, config["smoke_test_rows"] // 2)))
        test_rows = np.array(_filter_rows(test_rows.tolist(), max(2, config["smoke_test_rows"] // 2)))

    y_train = target[train_rows]
    y_val = target[val_rows]
    y_test = target[test_rows]
    print("Target sanity checks before training:", flush=True)
    print(
        f"y_train min={float(np.min(y_train)):.3f} max={float(np.max(y_train)):.3f} mean={float(np.mean(y_train)):.3f}",
        flush=True,
    )
    print(
        f"y_val min={float(np.min(y_val)):.3f} max={float(np.max(y_val)):.3f} mean={float(np.mean(y_val)):.3f}",
        flush=True,
    )
    print(
        f"y_test min={float(np.min(y_test)):.3f} max={float(np.max(y_test)):.3f} mean={float(np.mean(y_test)):.3f}",
        flush=True,
    )
    print(
        f"NaNs in y_train={int(np.isnan(y_train).sum())} y_val={int(np.isnan(y_val).sum())} y_test={int(np.isnan(y_test).sum())}",
        flush=True,
    )
    print(
        f"Infs in y_train={int(np.isinf(y_train).sum())} y_val={int(np.isinf(y_val).sum())} y_test={int(np.isinf(y_test).sum())}",
        flush=True,
    )
    print(
        f"train_rows shape={train_rows.shape} val_rows shape={val_rows.shape} test_rows shape={test_rows.shape}",
        flush=True,
    )

    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).reshape(-1).astype(np.float32)
    y_scaled_full = y_scaler.transform(target.reshape(-1, 1)).reshape(-1).astype(np.float32)

    model = build_fusion_model(ppg_input_shape=(config["window_size"], 1), tabular_input_dim=X_tab.shape[1], config=config)
    model = compile_model(model, config=config)

    train_ds = build_tf_dataset(
        ppg, X_tab, y_scaled_full, weights, train_rows,
        window_size=config["window_size"], step=config["step"], batch_size=config["batch_size"], shuffle=True
    ).repeat()
    val_weights = np.ones_like(weights, dtype=np.float32)
    val_ppg, val_tab, val_y = collect_preview_window_arrays(
        ppg,
        X_tab,
        y_scaled_full,
        val_rows,
        window_size=config["window_size"],
        step=config["step"],
        max_windows=10_000,
    )
    test_ds = build_tf_dataset(
        ppg, X_tab, y_scaled_full, val_weights, test_rows,
        window_size=config["window_size"], step=config["step"], batch_size=config["batch_size"], shuffle=False
    )

    epochs = int(config["smoke_test_epochs"] if smoke_test else config["epochs"])
    if smoke_test:
        steps_per_epoch = 1
        validation_steps = None
    else:
        steps_per_epoch = max(1, count_window_samples(ppg, train_rows, config["window_size"], config["step"]) // max(1, config["batch_size"]))
        validation_steps = None

    ckpt_path = MODELS_DIR / "best_model.keras"
    rich_logger = RichTrainingLogger(
        total_epochs=epochs,
        batch_size=int(config["batch_size"]),
        train_samples=int(len(train_rows)),
        val_samples=int(len(val_rows)),
        test_samples=int(len(test_rows)),
    )
    callbacks = [
        ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            patience=int(config["reduce_lr_on_plateau_patience"]),
            factor=0.5,
        ),
        rich_logger,
    ]

    _print_val_prediction_probe(model, val_ppg, val_tab, _inverse_y(val_y, y_scaler), y_scaler)

    train_start = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=([val_ppg, val_tab], val_y) if len(val_ppg) else None,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1,
    )
    train_wall_sec = time.perf_counter() - train_start

    eval_model = tf.keras.models.load_model(str(ckpt_path), compile=False) if ckpt_path.exists() else model
    eval_model = compile_model(eval_model, config=config)
    test_eval = eval_model.evaluate(test_ds, verbose=0, return_dict=True)

    all_test_y_scaled, preds_scaled, zones = _evaluate_all_windows(eval_model, ppg, X_tab, y_scaled_full, test_rows, config)
    all_test_y = _inverse_y(all_test_y_scaled, y_scaler)
    preds = _inverse_y(preds_scaled, y_scaler)
    zones = clarke_error_grid(all_test_y, preds) if len(all_test_y) else {}

    preview_ppg, preview_tab, preview_y = collect_preview_window_arrays(
        ppg, X_tab, target, test_rows,
        window_size=config["window_size"], step=config["step"], max_windows=512
    )
    uncertainty = {}
    if config.get("mc_dropout", False) and len(preview_ppg):
        mc_passes = int(config.get("mc_dropout_passes", 30))
        mc_samples = []
        for _ in range(mc_passes):
            mc_samples.append(eval_model([preview_ppg, preview_tab], training=True).numpy().reshape(-1))
        mc_stack = np.stack(mc_samples, axis=0)
        mc_mean = mc_stack.mean(axis=0)
        mc_std = mc_stack.std(axis=0)
        quality = []
        if "quality_tier" in cleaned_df.columns:
            for row_idx in test_rows:
                row = np.asarray(ppg[row_idx]).reshape(-1)
                max_start = row.shape[0] - config["window_size"]
                if max_start < 0:
                    continue
                n_windows = len(range(0, max_start + 1, config["step"]))
                quality.extend([float(cleaned_df.iloc[row_idx]["quality_tier"])] * n_windows)
            quality = np.asarray(quality[: len(mc_std)], dtype=float)
        else:
            quality = np.array([])
        corr = float(np.corrcoef(mc_std, quality)[0, 1]) if len(quality) and np.std(quality) > 0 and np.std(mc_std) > 0 else 0.0
        uncertainty = {
            "mc_dropout_passes": mc_passes,
            "prediction_mean": mc_mean.tolist(),
            "prediction_std": mc_std.tolist(),
            "quality_tier_correlation": corr,
        }

    test_metrics = {
        "test_loss": float(test_eval.get("loss", np.nan)),
        "test_mae": float(np.mean(np.abs(all_test_y - preds)) if len(all_test_y) else np.nan),
        "test_rmse": float(np.sqrt(np.mean((all_test_y - preds) ** 2)) if len(all_test_y) else np.nan),
        "test_mard": compute_mard(all_test_y, preds) if len(all_test_y) else np.nan,
        "test_r2": compute_r2(all_test_y, preds) if len(all_test_y) else np.nan,
        "zone_a": zones.get("zone_a", np.nan),
        "zone_b": zones.get("zone_b", np.nan),
        "zone_c": zones.get("zone_c", np.nan),
        "zone_d": zones.get("zone_d", np.nan),
        "zone_e": zones.get("zone_e", np.nan),
    }
    rich_logger.finalize(test_metrics=test_metrics, ended_reason="completed")
    log_path = rich_logger.flush()

    best_epoch = rich_logger.best["best_epoch"]
    summary = {
        "train_rows": int(len(train_rows)),
        "val_rows": int(len(val_rows)),
        "test_rows": int(len(test_rows)),
        "batch_size": int(config["batch_size"]),
        "epoch_count": int(epochs),
        "epochs_ran": int(len(history.history.get("loss", []))),
        "best_epoch": best_epoch,
        "best_val_loss": rich_logger.best["best_val_loss"],
        "best_val_mae": rich_logger.best["best_val_mae"],
        "best_val_rmse": rich_logger.best["best_val_rmse"],
        "train_wall_sec": float(train_wall_sec),
        "seconds_per_epoch": float(train_wall_sec / max(1, len(history.history.get("loss", [])))),
        "steps_per_epoch": int(steps_per_epoch),
        "validation_steps": int(validation_steps) if validation_steps is not None else None,
        "test_loss": float(test_eval.get("loss", np.nan)),
        "test_mae": float(np.mean(np.abs(all_test_y - preds)) if len(all_test_y) else np.nan),
        "test_rmse": float(np.sqrt(np.mean((all_test_y - preds) ** 2)) if len(all_test_y) else np.nan),
        "test_mard": compute_mard(all_test_y, preds) if len(all_test_y) else np.nan,
        "mard_pct": compute_mard(all_test_y, preds) if len(all_test_y) else np.nan,
        "test_r2": compute_r2(all_test_y, preds) if len(all_test_y) else np.nan,
        "n_test_windows": int(len(all_test_y)),
        "trainable_parameters": int(np.sum([np.prod(v.shape) for v in eval_model.trainable_weights])),
        "clarke": zones,
        "split_manifest": str(split_path),
        "model_path": str(ckpt_path),
        "training_log_path": str(log_path),
        "feature_columns": list(feature_df.columns),
        "run_id": rich_logger.run_id,
        "status": "ok",
    }
    if uncertainty:
        summary["uncertainty"] = uncertainty

    final_model = MODELS_DIR / f"glucose_model_{int(time.time())}.keras"
    eval_model.save(final_model)
    scaler_path = MODELS_DIR / f"scaler_{int(time.time())}.pkl"
    joblib.dump({"scaler": scaler, "columns": list(feature_df.columns)}, scaler_path)
    summary["scaler_path"] = str(scaler_path)
    internals_path = REPORTS_DIR / "internals_smoke.json"
    export_model_internals(eval_model, {"note": "smoke"}, internals_path)
    _json_report_path().write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nTraining complete", flush=True)
    print(f"Total epochs completed: {summary['epochs_ran']}", flush=True)
    print(f"Best epoch: {summary['best_epoch']}", flush=True)
    print(f"Best validation loss: {summary['best_val_loss']}", flush=True)
    print(f"Best validation MAE: {summary['best_val_mae']}", flush=True)
    print(f"Best validation RMSE: {summary['best_val_rmse']}", flush=True)
    print(f"Test MAE: {summary['test_mae']}", flush=True)
    print(f"Test RMSE: {summary['test_rmse']}", flush=True)
    print(f"Test R2: {summary['test_r2']}", flush=True)
    print(f"Test MARD: {summary['test_mard']}", flush=True)
    print(f"Clarke zones: {zones}", flush=True)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    cfg = DEFAULT_CONFIG.copy()
    result = _fit_and_eval(cfg, smoke_test=args.smoke_test)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
