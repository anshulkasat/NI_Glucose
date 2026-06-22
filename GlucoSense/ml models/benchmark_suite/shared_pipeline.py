from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from deepfusion_model.config import DATASET_CSV, DATASET_NPY, DEFAULT_CONFIG, SPLIT_DIR
from deepfusion_model.data_pipeline import (
    collect_preview_window_arrays,
    compute_sample_weights,
    count_window_samples,
    load_and_validate,
    prepare_tabular_data,
    set_all_seeds,
    split_rows_by_case,
)


@dataclass(frozen=True)
class SharedBenchmarkData:
    ppg: np.ndarray
    feature_df: Any
    target: np.ndarray
    weights: np.ndarray
    cleaned_df: Any
    train_rows: np.ndarray
    val_rows: np.ndarray
    test_rows: np.ndarray
    split_manifest_path: Path
    feature_columns: list[str]
    X_tabular_train: np.ndarray
    X_tabular_test: np.ndarray
    X_wave_train: np.ndarray
    X_wave_test: np.ndarray
    X_wave_train_flat: np.ndarray
    X_wave_test_flat: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


def load_shared_data() -> SharedBenchmarkData:
    set_all_seeds(int(DEFAULT_CONFIG["random_seed"]))
    ppg, df = load_and_validate(DATASET_NPY, DATASET_CSV)
    feature_df, target, cleaned_df = prepare_tabular_data(df)
    weights = compute_sample_weights(df)
    train_rows, val_rows, test_rows, manifest = split_rows_by_case(
        cleaned_df,
        DEFAULT_CONFIG["val_split"],
        DEFAULT_CONFIG["test_split"],
        seed=int(DEFAULT_CONFIG["random_seed"]),
    )
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    split_manifest_path = SPLIT_DIR / "case_split_manifest.json"
    split_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def _first_window_array(row_indices: np.ndarray) -> np.ndarray:
        windows = []
        for row_idx in row_indices:
            row = np.asarray(ppg[row_idx]).reshape(-1)
            if row.shape[0] < DEFAULT_CONFIG["window_size"]:
                continue
            windows.append(row[: DEFAULT_CONFIG["window_size"]].astype(np.float32).reshape(DEFAULT_CONFIG["window_size"], 1))
        return np.asarray(windows, dtype=np.float32)

    X_tabular_train = feature_df.iloc[train_rows].to_numpy(dtype=np.float32)
    X_tabular_test = feature_df.iloc[test_rows].to_numpy(dtype=np.float32)
    X_wave_train = _first_window_array(train_rows)
    X_wave_test = _first_window_array(test_rows)
    X_wave_train_flat = X_wave_train.reshape(X_wave_train.shape[0], -1) if len(X_wave_train) else np.empty((0, DEFAULT_CONFIG["window_size"]), dtype=np.float32)
    X_wave_test_flat = X_wave_test.reshape(X_wave_test.shape[0], -1) if len(X_wave_test) else np.empty((0, DEFAULT_CONFIG["window_size"]), dtype=np.float32)
    return SharedBenchmarkData(
        ppg=ppg,
        feature_df=feature_df,
        target=target,
        weights=weights,
        cleaned_df=cleaned_df,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        split_manifest_path=split_manifest_path,
        feature_columns=list(feature_df.columns),
        X_tabular_train=X_tabular_train,
        X_tabular_test=X_tabular_test,
        X_wave_train=X_wave_train,
        X_wave_test=X_wave_test,
        X_wave_train_flat=X_wave_train_flat,
        X_wave_test_flat=X_wave_test_flat,
        y_train=target[train_rows],
        y_test=target[test_rows],
    )


def shared_window_counts(data: SharedBenchmarkData) -> dict[str, int]:
    return {
        "train_windows": count_window_samples(
            data.ppg, data.train_rows, DEFAULT_CONFIG["window_size"], DEFAULT_CONFIG["step"]
        ),
        "val_windows": count_window_samples(
            data.ppg, data.val_rows, DEFAULT_CONFIG["window_size"], DEFAULT_CONFIG["step"]
        ),
        "test_windows": count_window_samples(
            data.ppg, data.test_rows, DEFAULT_CONFIG["window_size"], DEFAULT_CONFIG["step"]
        ),
    }


def shared_preview(data: SharedBenchmarkData, row_indices: np.ndarray, max_windows: int = 64):
    scaler_frame = data.feature_df.iloc[data.train_rows]
    from deepfusion_model.data_pipeline import fit_scaler

    scaler = fit_scaler(scaler_frame.values)
    x_tab = scaler.transform(data.feature_df.values).astype(np.float32)
    return collect_preview_window_arrays(
        data.ppg,
        x_tab,
        data.target,
        row_indices,
        window_size=DEFAULT_CONFIG["window_size"],
        step=DEFAULT_CONFIG["step"],
        max_windows=max_windows,
    )
