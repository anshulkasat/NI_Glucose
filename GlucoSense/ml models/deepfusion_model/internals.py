from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def export_model_internals(model, metrics: dict, out_path: Path) -> dict:
    layer_summaries = []
    for layer in model.layers:
        try:
            output_shape = tuple(layer.compute_output_shape(layer.input_shape)) if hasattr(layer, "input_shape") else None
        except Exception:
            output_shape = None
        layer_summaries.append(
            {
                "name": layer.name,
                "class": layer.__class__.__name__,
                "output_shape": str(output_shape) if output_shape is not None else None,
            }
        )
    summary = {
        "metrics": metrics,
        "parameter_count": int(model.count_params()),
        "layers": layer_summaries,
        "worked_example": {
            "ppg_window_shape": list(model.inputs[0].shape),
            "tabular_shape": list(model.inputs[1].shape),
            "prediction_shape": str(model.output_shape),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
