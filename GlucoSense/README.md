# GlucoSense Benchmark Workspace

## Folders

- `deepfusion_model/` - reproducible CNN + tabular fusion training, inference, internals export, and feature ablation planning
- `benchmark_suite/` - shared-split benchmark harness for tabular-only and waveform-based baselines
- `vitaldb/` - corrected dataset source used by all new experiments

## Shared dataset

- `vitaldb/ppg_noisefiltered_segments_final_v2.npy`
- `vitaldb/quality_report2_final_v2.csv`

## Smoke test commands

```bash
python -m deepfusion_model.train --smoke-test
python -m benchmark_suite.run_benchmarks --smoke-test
python -m deepfusion_model.feature_ablation.run_ablation --smoke-test
```

