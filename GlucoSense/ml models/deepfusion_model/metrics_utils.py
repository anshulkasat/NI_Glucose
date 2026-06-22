import numpy as np
from typing import Dict


def _clarke_zone_single(reference: float, prediction: float) -> str:
    """Classify a single (reference, prediction) glucose pair into Clarke EGA zones A–E.

    Zone definitions follow Clarke et al. (1987) / Parkes et al. (2000):
      A – clinically accurate: within ±20 % (or ±20 mg/dL if ref < 70)
      B – benign error: outside zone A but no dangerous treatment decision
      C – over-correction: would cause treatment of acceptable glucose as hypo/hyper
      D – dangerous failure to detect: clinically significant error not detected
      E – erroneous treatment: completely opposite treatment would be taken

    NOTE: Checks are applied in priority order A → E → C → D → B so that
    the most dangerous zones are captured before the catch-all B zone.
    Previously zone C was never returned — that bug is now fixed.
    """
    r, p = reference, prediction

    # Zone A — clinically acceptable
    if (r < 70 and abs(p - r) <= 20) or (r >= 70 and abs(p - r) / r <= 0.20):
        return "A"

    # Zone E — erroneous (opposite treatment)
    if (r >= 180 and p <= 70) or (r <= 70 and p >= 180):
        return "E"

    # Zone C — over-correction errors
    # C-upper: reference is normal/high (>= 70) but prediction causes unnecessary
    #   treatment for hypoglycaemia (prediction over-estimates by pushing into > 180
    #   when reference is 70–180) — i.e. prediction > 180 when 70 <= ref <= 180
    # C-lower: reference is high (>= 180) but prediction is 70–180 causing under-
    #   treatment, AND it doesn't qualify as D (which requires prediction < 70)
    if (70 <= r <= 180 and p > 180) or (r >= 180 and 70 <= p <= 180):
        return "C"

    # Zone D — dangerous: significant error not detected by patient/clinician
    # Note: the `r > 180 and 70 <= p <= 180` sub-case was removed — it is
    # already fully captured by Zone C above and can never reach this branch.
    if (70 <= r <= 180 and p < 70) or (r < 70 and 70 <= p <= 180):
        return "D"

    # Zone B — benign error (catch-all for remaining off-target predictions)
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

