from __future__ import annotations
from glob import glob
from pathlib import Path
import json
import tempfile
import shutil
import zipfile
import joblib
import numpy as np
import tensorflow as tf


def _resolve_latest_artifact(base_dir: Path, patterns: list[str], kind: str) -> Path:
    candidates = []
    for pattern in patterns:
        candidates.extend(Path(path) for path in glob(str(base_dir / "models" / pattern)))
    candidates = [p for p in candidates if p.is_file()]
    if not candidates:
        raise FileNotFoundError(f"No {kind} artifact found in {base_dir / 'models'}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _prepare_keras_model_path(model_path: Path) -> Path:
    model_path = Path(model_path)
    if model_path.is_file() and model_path.suffix == ".keras":
        return model_path
    if model_path.is_dir():
        temp_file = Path(tempfile.mkstemp(suffix=".keras")[1])
        with zipfile.ZipFile(temp_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in model_path.rglob("*"):
                if item.is_file():
                    zf.write(item, arcname=item.relative_to(model_path))
        return temp_file
    if model_path.is_file() and model_path.suffix == ".zip":
        temp_file = Path(tempfile.mkstemp(suffix=".keras")[1])
        shutil.copyfile(model_path, temp_file)
        return temp_file
    return model_path


class GlucosePredictor:
    def __init__(self, model_path: str | None = None, scaler_path: str | None = None, mc_dropout: bool = True, mc_passes: int = 30):
        base_dir = Path(__file__).resolve().parent
        self.mc_dropout = mc_dropout
        self.mc_passes = int(mc_passes)
        if model_path is None:
            model_path = _resolve_latest_artifact(base_dir, ["glucose_model*.keras", "best_model*.keras"], "model")
        if scaler_path is None:
            scaler_path = _resolve_latest_artifact(base_dir, ["scaler_*.pkl"], "scaler")
        model_path = _prepare_keras_model_path(Path(model_path))
        self.model = tf.keras.models.load_model(str(model_path), compile=False)
        payload = joblib.load(str(scaler_path))
        self.scaler = payload["scaler"]
        self.columns = payload["columns"]
        self.window_size = self.model.inputs[0].shape[1]

    def predict(self, ppg_window: np.ndarray, tabular_features: dict) -> dict:
        x_ppg = np.asarray(ppg_window, dtype=np.float32).reshape(1, self.window_size, 1)
        tab_vector = []
        for col in self.columns:
            val = tabular_features.get(col, 0.0)
            if col == "sex" and isinstance(val, str):
                val = 1.0 if val.strip().lower().startswith("m") else 0.0
            tab_vector.append(float(val))
        x_tab = self.scaler.transform([tab_vector]).astype(np.float32)
        if not self.mc_dropout:
            pred = self.model([x_ppg, x_tab], training=False).numpy().reshape(-1)
            return {"mean": float(pred[0]), "std": 0.0, "samples": pred.tolist()}
        samples = []
        for _ in range(self.mc_passes):
            pred = self.model([x_ppg, x_tab], training=True).numpy().reshape(-1)[0]
            samples.append(float(pred))
        return {"mean": float(np.mean(samples)), "std": float(np.std(samples)), "samples": samples}

