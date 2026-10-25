from __future__ import annotations
from pathlib import Path
import json
import random
from typing import Iterator, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS = ["caseid", "subjectid", "dt_seconds", "glucose_mgdl", "label", "age", "sex", "height_cm", "weight_kg", "bmi"]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ModuleNotFoundError:
        pass


def load_and_validate(npy_path: Path, csv_path: Path) -> Tuple[np.ndarray, pd.DataFrame]:
    ppg = np.load(Path(npy_path), mmap_mode="r")
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(ppg) != len(df):
        raise ValueError(f"Row-count mismatch: {len(ppg)} vs {len(df)}")
    return ppg, df


def prepare_tabular_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    working = df.copy().reset_index(drop=True)
    working.columns = [str(c).strip() for c in working.columns]
    target = working["glucose_mgdl"].astype(np.float32).to_numpy()
    drop_cols = {"glucose_mgdl", "caseid", "subjectid", "dt_seconds", "label", "label_name", "window_idx", "subject_id", "charttime", "rec_name", "segment", "segment_idx", "sqi", "sqi_pass", "quality_tier", "ambient_light_spike", "spo2"}
    feature_df = working.drop(columns=[c for c in drop_cols if c in working.columns]).copy()
    for column in feature_df.columns:
        if pd.api.types.is_numeric_dtype(feature_df[column]):
            continue
        if column.lower() in {"sex", "gender"}:
            vals = feature_df[column].astype(str).str.strip().str.lower()
            feature_df[column] = np.where(vals.str.startswith("m"), 1.0, np.where(vals.str.startswith("f"), 0.0, 2.0))
        else:
            feature_df[column] = pd.to_numeric(feature_df[column].astype(str).str.strip(), errors="coerce")
    feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
    feature_df = feature_df.fillna(feature_df.median(numeric_only=True)).fillna(0.0)
    return feature_df.astype(np.float32), target.astype(np.float32), working


def split_rows_by_case(df: pd.DataFrame, val_ratio: float, test_ratio: float, seed: int = 42):
    if "caseid" not in df.columns:
        raise ValueError("caseid column is required")
    caseids = df["caseid"].to_numpy()
    unique = np.unique(caseids)
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)
    val_cases = set(unique[:n_val])
    test_cases = set(unique[n_val:n_val + n_test])
    train_cases = set(unique[n_val + n_test:])
    train_rows = np.where(np.isin(caseids, list(train_cases)))[0]
    val_rows = np.where(np.isin(caseids, list(val_cases)))[0]
    test_rows = np.where(np.isin(caseids, list(test_cases)))[0]
    if set(caseids[train_rows]) & set(caseids[val_rows]) or set(caseids[train_rows]) & set(caseids[test_rows]) or set(caseids[val_rows]) & set(caseids[test_rows]):
        raise AssertionError("caseid leakage detected across splits")
    manifest = {
        "train_caseids": sorted(map(int, set(caseids[train_rows]))),
        "val_caseids": sorted(map(int, set(caseids[val_rows]))),
        "test_caseids": sorted(map(int, set(caseids[test_rows]))),
    }
    return train_rows, val_rows, test_rows, manifest


def compute_sample_weights(df: pd.DataFrame) -> np.ndarray:
    base = df.get("sqi", pd.Series(1.0)).astype(float)
    sqi_pass = df.get("sqi_pass", pd.Series(True)).astype(bool)
    quality_tier = df.get("quality_tier", pd.Series(4)).astype(float)
    base = base.copy()
    base[~sqi_pass] *= 0.5
    out = (base * (quality_tier / 4.0)).clip(lower=0.01)
    return out.values.astype(float)


def count_window_samples(ppg_array: np.ndarray, row_indices: np.ndarray, window_size: int, step: int) -> int:
    total = 0
    for row_idx in row_indices:
        row = np.asarray(ppg_array[row_idx]).reshape(-1)
        max_start = row.shape[0] - window_size
        if max_start < 0:
            continue
        total += len(range(0, max_start + 1, step))
    return total


def _window_generator(ppg_array, feature_matrix, target, weights, row_indices, window_size, step):
    for row_idx in row_indices:
        if row_idx >= len(target) or row_idx >= len(feature_matrix) or row_idx >= len(weights):
            continue
        row = np.asarray(ppg_array[row_idx]).reshape(-1)
        max_start = row.shape[0] - window_size
        if max_start < 0:
            continue
        tab_row = np.asarray(feature_matrix[row_idx], dtype=np.float32)
        y_value = np.asarray(target[row_idx], dtype=np.float32)
        w_value = np.asarray(weights[row_idx], dtype=np.float32)
        for start in range(0, max_start + 1, step):
            window = row[start:start + window_size].astype(np.float32)
            std = window.std()
            if std > 1e-6:
                window = (window - window.mean()) / std
            else:
                window = window - window.mean()
            yield (window.reshape(window_size, 1), tab_row), y_value, w_value


def build_tf_dataset(ppg_array, feature_matrix, target, weights, row_indices, *, window_size=10000, step=5000, batch_size=32, shuffle=True):
    import tensorflow as tf

    num_features = int(feature_matrix.shape[1])
    sig = ((tf.TensorSpec((window_size, 1), tf.float32), tf.TensorSpec((num_features,), tf.float32)), tf.TensorSpec((), tf.float32), tf.TensorSpec((), tf.float32))
    ds = tf.data.Dataset.from_generator(lambda: _window_generator(ppg_array, feature_matrix, target, weights, row_indices, window_size, step), output_signature=sig)
    if shuffle:
        ds = ds.shuffle(1024, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def collect_preview_window_arrays(ppg_array, feature_matrix, target, row_indices, *, window_size=10000, step=5000, max_windows=512):
    ppg_windows, tab_rows, y_values = [], [], []
    for row_idx in row_indices:
        if row_idx >= len(target) or row_idx >= len(feature_matrix):
            continue
        row = np.asarray(ppg_array[row_idx]).reshape(-1)
        max_start = row.shape[0] - window_size
        if max_start < 0:
            continue
        tab_row = np.asarray(feature_matrix[row_idx], dtype=np.float32)
        y_value = np.asarray(target[row_idx], dtype=np.float32)
        for start in range(0, max_start + 1, step):
            window = row[start:start + window_size].astype(np.float32)
            std = window.std()
            if std > 1e-6:
                window = (window - window.mean()) / std
            else:
                window = window - window.mean()
            ppg_windows.append(window.reshape(window_size, 1))
            tab_rows.append(tab_row)
            y_values.append(y_value)
            if len(ppg_windows) >= max_windows:
                return np.asarray(ppg_windows), np.asarray(tab_rows), np.asarray(y_values)
    return np.asarray(ppg_windows), np.asarray(tab_rows), np.asarray(y_values)


def fit_scaler(X_tab_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_tab_train)
    return scaler
