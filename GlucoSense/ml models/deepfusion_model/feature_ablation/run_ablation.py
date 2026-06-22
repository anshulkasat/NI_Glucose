from __future__ import annotations

import argparse
import json
import time

import numpy as np

from deepfusion_model.config import DEFAULT_CONFIG, MODELS_DIR, REPORTS_DIR
from deepfusion_model.data_pipeline import (
    build_tf_dataset,
    collect_preview_window_arrays,
    compute_sample_weights,
    fit_scaler,
    load_and_validate,
    prepare_tabular_data,
    set_all_seeds,
    split_rows_by_case,
)
from deepfusion_model.model import build_fusion_model, compile_model
from deepfusion_model.metrics_utils import clarke_error_grid, compute_mard, compute_r2


FEATURE_GROUPS = {
    "demographics": ["age", "sex", "height_cm", "weight_kg", "bmi"],
    "hr_stats": ["hr_mean", "hr_std", "hr_min", "hr_max"],
    "spo2_stats": ["spo2_mean", "spo2_std", "spo2_min", "spo2_max"],
    "temp_stats": ["temp_mean", "temp_std", "temp_min", "temp_max"],
    "quality_metrics": ["noise_power_pct", "signal_absent", "filter_diverged"],
    "rhythm_consistency": ["irregular_rr_pct", "hr_inconsistent", "irregular_rhythm"],
    "hrv_metrics": ["ibi_mean", "hr_variability", "sdnn", "rmssd", "pnn50"],
    "wave_morphology": ["pulse_width", "systolic_amplitude", "diastolic_notch"],
    "estimated_vitals": ["heart_rate", "perfusion_index", "spo2"],
}


def _filter_rows(rows: np.ndarray, limit: int) -> np.ndarray:
    return np.asarray(rows[: max(1, min(len(rows), limit))], dtype=int)


def _run_group_smoke(group_name: str, removed_cols: list[str]) -> dict:
    set_all_seeds(int(DEFAULT_CONFIG["random_seed"]))
    ppg, df = load_and_validate(DEFAULT_CONFIG["__dataset_npy"], DEFAULT_CONFIG["__dataset_csv"])  # type: ignore[index]
    feature_df, target, cleaned_df = prepare_tabular_data(df)
    feature_df = feature_df.drop(columns=[c for c in removed_cols if c in feature_df.columns])
    weights = compute_sample_weights(df)
    train_rows, val_rows, test_rows, _ = split_rows_by_case(
        cleaned_df,
        DEFAULT_CONFIG["val_split"],
        DEFAULT_CONFIG["test_split"],
        seed=int(DEFAULT_CONFIG["random_seed"]),
    )
    train_rows = _filter_rows(train_rows, int(DEFAULT_CONFIG["smoke_test_rows"]))
    val_rows = _filter_rows(val_rows, max(2, int(DEFAULT_CONFIG["smoke_test_rows"]) // 2))
    test_rows = _filter_rows(test_rows, max(2, int(DEFAULT_CONFIG["smoke_test_rows"]) // 2))
    scaler = fit_scaler(feature_df.iloc[train_rows].values)
    X_tab = scaler.transform(feature_df.values).astype(np.float32)
    model = build_fusion_model(
        ppg_input_shape=(DEFAULT_CONFIG["window_size"], 1),
        tabular_input_dim=X_tab.shape[1],
        config=DEFAULT_CONFIG,
    )
    model = compile_model(model, config=DEFAULT_CONFIG)
    train_ds = build_tf_dataset(
        ppg,
        X_tab,
        target,
        weights,
        train_rows,
        window_size=DEFAULT_CONFIG["window_size"],
        step=DEFAULT_CONFIG["step"],
        batch_size=DEFAULT_CONFIG["batch_size"],
        shuffle=True,
    ).repeat()
    val_ds = build_tf_dataset(
        ppg,
        X_tab,
        target,
        weights,
        val_rows,
        window_size=DEFAULT_CONFIG["window_size"],
        step=DEFAULT_CONFIG["step"],
        batch_size=DEFAULT_CONFIG["batch_size"],
        shuffle=False,
    ).repeat()
    fit_start = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(DEFAULT_CONFIG["smoke_test_epochs"]),
        steps_per_epoch=1,
        validation_steps=1,
        verbose=0,
    )
    fit_wall_sec = time.perf_counter() - fit_start
    preview_ppg, preview_tab, preview_y = collect_preview_window_arrays(
        ppg,
        X_tab,
        target,
        test_rows,
        window_size=DEFAULT_CONFIG["window_size"],
        step=DEFAULT_CONFIG["step"],
        max_windows=8,
    )
    preds = model.predict([preview_ppg, preview_tab], verbose=0).reshape(-1) if len(preview_ppg) else np.array([])

    # Compute full metric suite so ablation groups are comparable
    if len(preview_y) and len(preds):
        mae = float(np.mean(np.abs(preview_y - preds)))
        rmse = float(np.sqrt(np.mean((preview_y - preds) ** 2)))
        r2 = compute_r2(preview_y, preds)
        mard_pct = compute_mard(preview_y, preds)
        clarke = clarke_error_grid(preview_y, preds)
    else:
        mae = rmse = r2 = mard_pct = float("nan")
        clarke = {"zone_a": 0.0, "zone_b": 0.0, "zone_c": 0.0, "zone_d": 0.0, "zone_e": 0.0}

    return {
        "group": group_name,
        "removed_columns": removed_cols,
        "remaining_tabular_features": int(X_tab.shape[1]),
        "train_rows": int(len(train_rows)),
        "val_rows": int(len(val_rows)),
        "test_rows": int(len(test_rows)),
        "n_test_windows": int(len(preview_y)),
        "epochs_ran": int(len(history.history.get("loss", []))),
        "fit_wall_sec": float(fit_wall_sec),
        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mard_pct": mard_pct,
            **clarke,
        },
        "retrained": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    from deepfusion_model.config import DATASET_CSV, DATASET_NPY

    DEFAULT_CONFIG["__dataset_npy"] = DATASET_NPY  # type: ignore[index]
    DEFAULT_CONFIG["__dataset_csv"] = DATASET_CSV  # type: ignore[index]

    smoke_groups = list(FEATURE_GROUPS.items())[:2] if args.smoke_test else list(FEATURE_GROUPS.items())
    results = {
        "smoke_test": bool(args.smoke_test),
        "groups_ran": [],
        "estimated_model_fits": len(smoke_groups),
    }
    for group_name, cols in smoke_groups:
        results["groups_ran"].append(_run_group_smoke(group_name, cols))

    out = REPORTS_DIR / "ablation_plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
