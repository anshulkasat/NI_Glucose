from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from .config import *
from .data_pipeline import *
from .data_pipeline import count_window_samples
from .metrics_utils import clarke_error_grid, compute_mard, compute_r2
from .internals import export_model_internals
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


def _fit_and_eval(config: dict, smoke_test: bool = False):
    _ensure_dirs()
    set_all_seeds(int(config["random_seed"]))
    ppg, df = load_and_validate(DATASET_NPY, DATASET_CSV)
    weights = compute_sample_weights(df)
    feature_df, target, cleaned_df = prepare_tabular_data(df)
    train_rows, val_rows, test_rows, split_manifest = split_rows_by_case(cleaned_df, config["val_split"], config["test_split"], seed=int(config["random_seed"]))
    split_path = _save_split_manifest(split_manifest)
    feature_frame = feature_df.iloc[train_rows] if not smoke_test else feature_df.iloc[_filter_rows(train_rows.tolist(), config["smoke_test_rows"])]
    scaler = fit_scaler(feature_frame.values)
    X_tab = scaler.transform(feature_df.values).astype(np.float32)
    if smoke_test:
        train_rows = np.array(_filter_rows(train_rows.tolist(), config["smoke_test_rows"]))
        val_rows = np.array(_filter_rows(val_rows.tolist(), max(2, config["smoke_test_rows"] // 2)))
        test_rows = np.array(_filter_rows(test_rows.tolist(), max(2, config["smoke_test_rows"] // 2)))
    model = build_fusion_model(ppg_input_shape=(config["window_size"], 1), tabular_input_dim=X_tab.shape[1], config=config)
    model = compile_model(model, config=config)
    train_ds = build_tf_dataset(ppg, X_tab, target, weights, train_rows, window_size=config["window_size"], step=config["step"], batch_size=config["batch_size"], shuffle=True).repeat()
    val_ds = build_tf_dataset(ppg, X_tab, target, weights, val_rows, window_size=config["window_size"], step=config["step"], batch_size=config["batch_size"], shuffle=False).repeat()
    test_ds = build_tf_dataset(ppg, X_tab, target, weights, test_rows, window_size=config["window_size"], step=config["step"], batch_size=config["batch_size"], shuffle=False)
    epochs = int(config["smoke_test_epochs"] if smoke_test else config["epochs"])
    if smoke_test:
        steps_per_epoch = 1
        validation_steps = 1
    else:
        steps_per_epoch = max(1, count_window_samples(ppg, train_rows, config["window_size"], config["step"]) // max(1, config["batch_size"]))
        validation_steps = max(1, count_window_samples(ppg, val_rows, config["window_size"], config["step"]) // max(1, config["batch_size"]))
    ckpt_path = MODELS_DIR / f"best_model_{int(time.time())}.keras"
    callbacks = [
        ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True),
        EarlyStopping(
            monitor="val_loss",
            patience=int(config["early_stopping_patience"]),
            restore_best_weights=bool(config.get("early_stopping_restore_best_weights", True)),
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            patience=int(config["reduce_lr_on_plateau_patience"]),
            factor=0.5,
        ),
        CSVLogger(str(LOGS_DIR / "training_log.csv")),
    ]
    train_start = time.perf_counter()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, steps_per_epoch=steps_per_epoch, validation_steps=validation_steps, callbacks=callbacks, verbose=0)
    train_wall_sec = time.perf_counter() - train_start
    eval_model = tf.keras.models.load_model(str(ckpt_path), compile=False) if ckpt_path.exists() else model
    eval_model = compile_model(eval_model, config=config)
    test_eval = eval_model.evaluate(test_ds, verbose=0, return_dict=True)
    # Collect ALL test windows for consistent metric computation.
    # Previously R2/MARD/Clarke used only 32 preview windows while MAE/RMSE
    # used the full test set via model.evaluate() — this mismatch made R2/MARD/Clarke
    # unrepresentative.  We now use a large cap (10 000) to cover the full test set.
    all_test_ppg, all_test_tab, all_test_y = collect_preview_window_arrays(
        ppg, X_tab, target, test_rows,
        window_size=config["window_size"],
        step=config["step"],
        max_windows=10_000,
    )
    preds = eval_model.predict([all_test_ppg, all_test_tab], verbose=0).reshape(-1) if len(all_test_ppg) else np.array([])
    zones = clarke_error_grid(all_test_y, preds) if len(all_test_y) else {}

    # Smaller preview subset (512 windows) used only for MC-dropout uncertainty
    # so we don't run 30 forward passes over thousands of windows.
    preview_ppg, preview_tab, preview_y = collect_preview_window_arrays(
        ppg, X_tab, target, test_rows,
        window_size=config["window_size"],
        step=config["step"],
        max_windows=512,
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
    summary = {
        "train_rows": len(train_rows), "val_rows": len(val_rows), "test_rows": len(test_rows),
        "train_wall_sec": float(train_wall_sec),
        "seconds_per_epoch": float(train_wall_sec / max(1, len(history.history.get("loss", [])))),
        "steps_per_epoch": int(steps_per_epoch),
        # MAE and RMSE from model.evaluate() over the full test tf.data.Dataset
        "test_loss": float(test_eval.get("loss", np.nan)),
        "test_mae": float(test_eval.get("mae", np.nan)),
        "test_rmse": float(test_eval.get("rmse", np.nan)),
        # MARD, R2, Clarke computed on ALL test windows (consistent with MAE/RMSE)
        "test_mard": compute_mard(all_test_y, preds) if len(all_test_y) else np.nan,
        "mard_pct": compute_mard(all_test_y, preds) if len(all_test_y) else np.nan,
        "test_r2": compute_r2(all_test_y, preds) if len(all_test_y) else np.nan,
        "n_test_windows": int(len(all_test_y)),
        # Trainable parameter count
        "trainable_parameters": int(np.sum([np.prod(v.shape) for v in eval_model.trainable_weights])),
        "clarke": zones,
        "epochs_ran": len(history.history.get("loss", [])),
        "split_manifest": str(split_path),
        "model_path": str(ckpt_path),
        "feature_columns": list(feature_df.columns),
    }
    if uncertainty:
        summary["uncertainty"] = uncertainty
    final_model = MODELS_DIR / f"glucose_model_{int(time.time())}.keras"
    eval_model.save(final_model)
    scaler_path = MODELS_DIR / f"scaler_{int(time.time())}.pkl"
    import joblib
    joblib.dump({"scaler": scaler, "columns": list(feature_df.columns)}, scaler_path)
    summary["scaler_path"] = str(scaler_path)
    internals_path = REPORTS_DIR / "internals_smoke.json"
    export_model_internals(eval_model, {"note": "smoke"}, internals_path)
    (REPORTS_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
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
