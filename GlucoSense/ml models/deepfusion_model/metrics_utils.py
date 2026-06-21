import numpy as np
from typing import Dict


def _clarke_zone_single(reference: float, prediction: float) -> str:
    if (reference < 70 and abs(prediction - reference) <= 20) or (reference >= 70 and abs(prediction - reference) <= 0.2 * reference):
        return "A"
    if (reference >= 180 and prediction <= 70) or (reference <= 70 and prediction >= 180):
        return "E"
    if ((70 <= reference <= 180 and (prediction < 70 or prediction > 180)) or (reference < 70 and 70 <= prediction <= 180) or (reference > 180 and 70 <= prediction <= 180)):
        return "D"
    return "B"


def clarke_error_grid(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    zones = [_clarke_zone_single(float(r), float(p)) for r, p in zip(y_true, y_pred)]
    total = len(zones)
    if total == 0:
        return {"zone_a": 0.0, "zone_b": 0.0, "zone_c": 0.0, "zone_d": 0.0, "zone_e": 0.0}
    return {
        "zone_a": 100.0 * sum(z == "A" for z in zones) / total,
        "zone_b": 100.0 * sum(z == "B" for z in zones) / total,
        "zone_c": 100.0 * sum(z == "C" for z in zones) / total,
        "zone_d": 100.0 * sum(z == "D" for z in zones) / total,
        "zone_e": 100.0 * sum(z == "E" for z in zones) / total,
    }


def compute_mard(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])) * 100.0)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float("nan") if ss_tot == 0 else float(1.0 - ss_res / ss_tot)

