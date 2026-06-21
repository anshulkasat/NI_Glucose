# -*- coding: utf-8 -*-
"""
=============================================================================
extract_vitaldb.py
=============================================================================
Downloads PPG waveforms and corresponding glucose levels from the VitalDB
open dataset, matching intraoperative lab draws to the preceding 5 minutes
of continuous PPG data.

Streaming / no RAM cache (~200 GB on disk):
  - One case downloaded at a time; waveform released before the next case.
  - Valid segments written incrementally to a numpy memmap (no all_segs list).
  - metadata.csv appended in batches (no giant meta_rows list in memory).
  - Final ppg_segments.npy is trimmed to the actual segment count on disk.

Output directory layout (relative to this script):
  vitaldb/
  ├── metadata.csv         <- segment-level table (incl. glucose + label)
  ├── ppg_segments.npy     <- (N, 150000) float32
  ├── glucose_values.npy   <- (N,) float32  mg/dL  (derived from metadata)
  └── labels.npy           <- (N,) int  0=normal, 1=high, 2=low

Usage
-----
  python extract_vitaldb.py [--max_cases N]
=============================================================================
"""

import os
import sys
import time
import argparse
import traceback
import io
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

try:
    import vitaldb
except ImportError:
    print("[ERROR] vitaldb not installed. Run:  pip install vitaldb")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = SCRIPT_DIR

PPG_TRACK    = "SNUADC/PLETH"   # 500 Hz photoplethysmography waveform
HR_TRACK     = "Solar8000/HR"   # 1 Hz Heart Rate
SPO2_TRACK   = "Solar8000/PLETH_SPO2" # 1 Hz SpO2
BT_TRACK     = "Solar8000/BT"   # 1 Hz Body Temperature
PPG_FS       = 500              # Hz

SEG_SEC      = 300              # 5 minutes
SEG_LEN      = SEG_SEC * PPG_FS # 150,000 samples

GLUC_LOW     = 70
GLUC_HIGH    = 180

CASES_API    = "https://api.vitaldb.net/cases"
LABS_API     = "https://api.vitaldb.net/labs"
TRKS_API     = "https://api.vitaldb.net/trks"

SEGMENTS_NPY = os.path.join(OUTPUT_DIR, "ppg_segments.npy")
SEGMENTS_MM  = os.path.join(OUTPUT_DIR, "ppg_segments_memmap.dat")
META_CSV     = os.path.join(OUTPUT_DIR, "metadata.csv")
GLUCOSE_NPY  = os.path.join(OUTPUT_DIR, "glucose_values.npy")
LABELS_NPY   = os.path.join(OUTPUT_DIR, "labels.npy")

META_FIELDS = [
    "caseid", "subjectid", "dt_seconds", "glucose_mgdl", "label",
    "age", "sex", "height_cm", "weight_kg", "bmi",
    "hr_mean", "hr_std", "hr_min", "hr_max",
    "spo2_mean", "spo2_std", "spo2_min", "spo2_max",
    "temp_mean", "temp_std", "temp_min", "temp_max",
]

META_FLUSH_EVERY = 200   # append metadata rows every N segments
TRIM_CHUNK       = 32    # cases per chunk when trimming memmap -> final .npy


def glucose_label(g):
    """0 = normal, 1 = high, 2 = low."""
    if g < GLUC_LOW:
        return 2
    if g > GLUC_HIGH:
        return 1
    return 0


def fetch_apis():
    """Fetch cases, labs, and track availability from VitalDB."""
    print("\n[1/5] Fetching metadata APIs ...")

    r = requests.get(CASES_API, timeout=60)
    r.raise_for_status()
    cases_df = pd.read_csv(io.StringIO(r.text))
    cases_df['caseid'] = cases_df['caseid'].astype(int)

    r = requests.get(LABS_API, timeout=60)
    r.raise_for_status()
    labs_df = pd.read_csv(io.StringIO(r.text))
    labs_df = labs_df[labs_df['name'] == 'gluc'].copy()
    labs_df['caseid'] = labs_df['caseid'].astype(int)

    r = requests.get(TRKS_API, timeout=60)
    r.raise_for_status()
    trks_df = pd.read_csv(io.StringIO(r.text))
    ppg_cases = set(trks_df[trks_df['tname'] == PPG_TRACK]['caseid'].astype(int).tolist())

    return cases_df, labs_df, ppg_cases


def download_case_data(caseid, max_retries=3):
    """Download PPG + vitals for one case; returned array is freed by caller."""
    tracks = [PPG_TRACK, HR_TRACK, SPO2_TRACK, BT_TRACK]
    for attempt in range(1, max_retries + 1):
        try:
            vf = vitaldb.VitalFile(caseid, tracks)
            arr = vf.to_numpy(tracks, interval=1.0 / PPG_FS)
            del vf
            if arr is None or arr.ndim == 0 or len(arr) == 0:
                return None
            return arr.astype(np.float32, copy=False)
        except Exception:
            if attempt < max_retries:
                time.sleep(2 ** attempt)
            else:
                return None


def get_stats(arr):
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return None, None, None, None
    return float(np.mean(valid)), float(np.std(valid)), float(np.min(valid)), float(np.max(valid))


class StreamingWriter:
    """Incremental memmap + batched CSV; no segment list in RAM."""

    def __init__(self, max_segments):
        self.max_segments = max_segments
        self.write_idx = 0
        self.meta_buffer = []
        self._meta_header_written = False

        for path in (SEGMENTS_MM, SEGMENTS_NPY + '.tmp'):
            if os.path.exists(path):
                os.remove(path)

        self.X_mm = np.lib.format.open_memmap(
            SEGMENTS_MM, mode='w+', dtype=np.float32, shape=(max_segments, SEG_LEN),
        )

        if os.path.exists(META_CSV):
            os.remove(META_CSV)

    def append_segment(self, seg, meta_row):
        self.X_mm[self.write_idx] = seg
        self.write_idx += 1
        self.meta_buffer.append(meta_row)
        if len(self.meta_buffer) >= META_FLUSH_EVERY:
            self.flush_meta()

    def flush_meta(self):
        if not self.meta_buffer:
            return
        df = pd.DataFrame(self.meta_buffer, columns=META_FIELDS)
        df.to_csv(
            META_CSV,
            mode='a',
            header=not self._meta_header_written,
            index=False,
        )
        self._meta_header_written = True
        self.meta_buffer.clear()

    def finalize(self):
        self.flush_meta()
        del self.X_mm
        self.X_mm = None

        n = self.write_idx
        if n == 0:
            if os.path.exists(SEGMENTS_MM):
                os.remove(SEGMENTS_MM)
            return None

        print(f"      Trimming memmap {self.max_segments:,} -> {n:,} rows on disk ...")
        src = np.memmap(SEGMENTS_MM, dtype=np.float32, mode='r', shape=(self.max_segments, SEG_LEN))
        dst = np.lib.format.open_memmap(
            SEGMENTS_NPY + '.tmp', mode='w+', dtype=np.float32, shape=(n, SEG_LEN),
        )
        for i in range(0, n, TRIM_CHUNK):
            j = min(i + TRIM_CHUNK, n)
            dst[i:j] = src[i:j]
        del src, dst

        if os.path.exists(SEGMENTS_NPY):
            os.remove(SEGMENTS_NPY)
        os.replace(SEGMENTS_NPY + '.tmp', SEGMENTS_NPY)
        os.remove(SEGMENTS_MM)
        return n


def write_label_arrays_from_meta(n_segments):
    """Build small 1D label/glucose arrays from metadata (streaming read)."""
    meta = pd.read_csv(META_CSV)
    if len(meta) != n_segments:
        print(f"  [WARNING] metadata rows ({len(meta):,}) != segments ({n_segments:,})")
    g = meta['glucose_mgdl'].values.astype(np.float32)
    y = meta['label'].values.astype(np.int32)
    np.save(GLUCOSE_NPY, g)
    np.save(LABELS_NPY, y)


def main(max_cases=None):
    cases_df, labs_df, ppg_cases = fetch_apis()

    cases_df = cases_df.dropna(subset=['age', 'sex', 'height', 'weight'])
    valid_demographics_cases = set(cases_df['caseid'])

    labs_df = labs_df[
        labs_df['caseid'].isin(ppg_cases)
        & labs_df['caseid'].isin(valid_demographics_cases)
        & (labs_df['dt'] >= SEG_SEC)
    ]

    target_cases = sorted(labs_df['caseid'].unique().tolist())
    max_segments = len(labs_df)

    print(f"      Total intraoperative glucose labs found: {len(labs_df):,}")
    print(f"      Across {len(target_cases):,} unique cases.")
    print(f"      Max segments (upper bound): {max_segments:,}")
    est_gb = max_segments * SEG_LEN * 4 / (1024 ** 3)
    print(f"      Estimated PPG array size (if all valid): {est_gb:.1f} GB on disk")

    if max_cases is not None:
        target_cases = target_cases[:max_cases]
        labs_df = labs_df[labs_df['caseid'].isin(target_cases)]
        max_segments = len(labs_df)
        print(f"      Limited to first {max_cases} cases for this run.")

    demo_dict = cases_df.set_index('caseid').to_dict('index')

    print(f"\n[2/5] Opening streaming writers (no in-memory segment cache) ...")
    writer = StreamingWriter(max_segments)

    print(f"\n[3/5] Extracting lab-matched PPG segments for {len(target_cases):,} cases ...")
    print(f"      Segment length : {SEG_SEC} s  ({SEG_LEN} samples @ {PPG_FS} Hz)")
    print(f"      Memmap scratch : {os.path.basename(SEGMENTS_MM)}  ({est_gb:.1f} GB pre-allocated on disk)")

    failed_cases = []
    dropped_segments = 0

    for caseid in tqdm(target_cases, unit="case"):
        case_labs = labs_df[labs_df['caseid'] == caseid]

        try:
            sig = download_case_data(caseid)
            if sig is None:
                failed_cases.append(caseid)
                continue
        except Exception as e:
            print(f"\n[WARNING] Error downloading case {caseid}: {e}")
            failed_cases.append(caseid)
            continue

        for _, lab in case_labs.iterrows():
            dt = int(lab['dt'])
            glucose = float(lab['result'])

            end_idx = int(dt * PPG_FS)
            start_idx = end_idx - SEG_LEN

            if start_idx < 0 or end_idx > len(sig):
                dropped_segments += 1
                continue

            seg_all_channels = sig[start_idx:end_idx]
            seg = np.array(seg_all_channels[:, 0], dtype=np.float32, copy=True)

            nan_mask = np.isnan(seg)
            if nan_mask.mean() > 0.20:
                dropped_segments += 1
                continue

            if nan_mask.any():
                seg[nan_mask] = np.nanmean(seg) if not np.all(nan_mask) else 0.0

            hr_mean, hr_std, hr_min, hr_max = get_stats(seg_all_channels[:, 1])
            spo2_mean, spo2_std, spo2_min, spo2_max = get_stats(seg_all_channels[:, 2])
            temp_mean, temp_std, temp_min, temp_max = get_stats(seg_all_channels[:, 3])

            demo = demo_dict[caseid]
            writer.append_segment(seg, {
                "caseid": caseid,
                "subjectid": demo['subjectid'],
                "dt_seconds": dt,
                "glucose_mgdl": glucose,
                "label": glucose_label(glucose),
                "age": demo['age'],
                "sex": demo['sex'],
                "height_cm": demo['height'],
                "weight_kg": demo['weight'],
                "bmi": round(demo['weight'] / (demo['height'] / 100) ** 2, 1) if demo['height'] > 0 else None,
                "hr_mean": hr_mean,
                "hr_std": hr_std,
                "hr_min": hr_min,
                "hr_max": hr_max,
                "spo2_mean": spo2_mean,
                "spo2_std": spo2_std,
                "spo2_min": spo2_min,
                "spo2_max": spo2_max,
                "temp_mean": temp_mean,
                "temp_std": temp_std,
                "temp_min": temp_min,
                "temp_max": temp_max,
            })

        del sig

    print(f"\n[4/5] Finalizing on-disk arrays ...")
    n_valid = writer.finalize()

    if n_valid is None:
        print("[ERROR] No valid segments extracted. Exiting.")
        sys.exit(1)

    print(f"      Writing glucose_values.npy and labels.npy ...")
    write_label_arrays_from_meta(n_valid)

    print(f"\n[5/5] Done! Summary")
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    meta_df = pd.read_csv(META_CSV)
    G = meta_df['glucose_mgdl'].values
    Y = meta_df['label'].values

    print("=" * 60)
    print(f"  Cases processed      : {len(target_cases):,}")
    print(f"  Cases failed/skipped : {len(failed_cases)}")
    print(f"  Lab draws dropped    : {dropped_segments}")
    print(f"  Total valid segments : {n_valid:,}")
    print(f"  ppg_segments.npy     : ({n_valid:,}, {SEG_LEN})  float32")
    print(f"  glucose_values.npy   : ({n_valid:,},)  float32")
    print(f"  labels.npy           : ({n_valid:,},)  int32")
    print(f"\n  Label distribution:")
    for lbl, name in [(0, "Normal (70-180)"), (1, "High (>180)"), (2, "Low (<70)")]:
        cnt = int((Y == lbl).sum())
        print(f"    {name:20s}: {cnt:6,}  ({100 * cnt / len(Y):.1f}%)")
    print(f"\n  Glucose stats (mg/dL):")
    print(f"    mean={G.mean():.1f}  std={G.std():.1f}  min={G.min():.1f}  max={G.max():.1f}")
    print(f"\n  Output files in: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_cases", type=int, default=None)
    args = parser.parse_args()

    try:
        main(max_cases=args.max_cases)
    except KeyboardInterrupt:
        print("\n[Interrupted] Partial outputs may exist (memmap + metadata.csv).")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
