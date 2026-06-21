from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from deepfusion_model.config import *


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summary = {"feature_groups": list(FEATURE_GROUPS), "smoke_test": bool(args.smoke_test), "estimated_model_fits": 2 if args.smoke_test else len(FEATURE_GROUPS)}
    out = REPORTS_DIR / "ablation_plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

