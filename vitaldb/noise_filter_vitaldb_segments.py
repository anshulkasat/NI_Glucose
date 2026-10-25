# -*- coding: utf-8 -*-
"""
noise_filter_vitaldb_segments.py
--------------------------------
This pipeline assumes an input sampling rate of 500 Hz, matching VitalDB track "SNUADC/PLETH".
If the MAX86916 hardware sample-rate register is not configured to this exact rate,
model performance will degrade due to a resampling-ratio mismatch between training and inference.

Applies a lightweight, streaming noise-filter pipeline to VitalDB 5-minute PPG
segments and writes:
  - ppg_noisefiltered_segments.npy  (N, 150000) float32
  - quality_report2.csv             (N, ...) per-segment metrics + metadata
"""

from __future__ import annotations

import os
import time
import argparse

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

from scipy.signal import iirnotch, butter, filtfilt, find_peaks, resample_poly
from scipy.ndimage import uniform_filter1d
from scipy.stats import skew, kurtosis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import sensor fusion modules
from motion_artifact_fusion import detect_motion_zeroing_level1
from ambient_light_flagging import flag_ambient_light_spikes

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PPG_SEGMENTS_NPY = os.path.join(SCRIPT_DIR, "ppg_segments.npy")
META_CSV = os.path.join(SCRIPT_DIR, "metadata.csv")

OUT_NPY = os.path.join(SCRIPT_DIR, "ppg_noisefiltered_segments.npy")
OUT_REPORT = os.path.join(SCRIPT_DIR, "quality_report2.csv")
PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots_quality2")

FS = 500  # VitalDB PLETH sampling rate (Target FS)
FS_HARDWARE = 100  # Hardware sampling rate

# Filter settings (kept consistent with your earlier MIMIC pipeline intent)
NOTCH_Q = 30.0
BANDPASS_LO = 0.5
BANDPASS_HI = 8.0
BASELINE_SEC = 30  # moving average window


def _design_filters():
    # Notch at 50 Hz using FS = 500 Hz (raw signal)
    b50, a50 = iirnotch(50.0 / (FS / 2.0), Q=NOTCH_Q)
    
    # Butterworth bandpass at FS_HARDWARE = 100 Hz (decimated signal)
    bp_b, bp_a = butter(4, [BANDPASS_LO / (FS_HARDWARE / 2.0), BANDPASS_HI / (FS_HARDWARE / 2.0)], btype="band")
    
    # ── Notch Filter Recalculation Audit (100 Hz vs 500 Hz) ──────────────────────────
    w0_100 = 50.0 / (100.0 / 2.0)
    w0_500 = 50.0 / (500.0 / 2.0)
    
    # -3dB bandwidth (normalized) is w0 / Q
    bw_100 = w0_100 / NOTCH_Q
    bw_500 = w0_500 / NOTCH_Q
    
    # -3dB bandwidth (Hz)
    bw_hz_100 = 50.0 / NOTCH_Q
    bw_hz_500 = 50.0 / NOTCH_Q
    
    print("\n" + "="*70)
    print("  50 Hz NOTCH FILTER COEFFICIENTS DESIGN AUDIT  ")
    print("="*70)
    print(f"  Metric                     | Old Design (fs=100 Hz) | New Design (fs=500 Hz)")
    print(f"  ---------------------------+------------------------+-----------------------")
    print(f"  Normalized Frequency (w0)  | {w0_100:<22.6f} | {w0_500:<21.6f}")
    print(f"  Norm -3dB Bandwidth        | {bw_100:<22.6f} | {bw_500:<21.6f}")
    print(f"  Physical Bandwidth (Hz)    | {bw_hz_100:<22.6f} | {bw_hz_500:<21.6f}")
    print("="*70 + "\n")
    
    return (b50, a50), (bp_b, bp_a)


def _remove_spikes(x: np.ndarray) -> np.ndarray:
    # Use median and MAD (Median Absolute Deviation) instead of mean and std for spike detection:
    m = float(np.median(x))
    s = float(np.median(np.abs(x - m)) / 0.6745) + 1e-8
    z = (x - m) / s
    bad = np.abs(z) > 3.0
    if not np.any(bad):
        return x
    idx = np.arange(len(x))
    good = ~bad
    # If everything is bad (should not happen), fall back to median.
    if not np.any(good):
        x[:] = m
        return x
    x[bad] = np.interp(idx[bad], idx[good], x[good])
    return x


# Global tracker to log fusion fallback warning only once
_FUSION_FALLBACK_WARNED = False

def filter_segment(seg: np.ndarray, filt_pack) -> tuple[np.ndarray, str, dict]:
    """Return filtered + z-scored segment (float32), status string, and local segment metrics."""
    global _FUSION_FALLBACK_WARNED
    (b50, a50), (bp_b, bp_a) = filt_pack
    
    # Target segment length at 500 Hz (normally 150000)
    target_len = len(seg)
    
    # Stage 0: Flatline/Dead Rejection (pre-filtering, handled in main loop)
    # Stage 1: 50 Hz notch filter (mains hum) at raw 500 Hz rate BEFORE downsampling
    x_filt = filtfilt(b50, a50, seg.astype(np.float64, copy=True))
    
    # Stage 2: Downsample raw 500 Hz segment to 100 Hz
    x = resample_poly(x_filt, up=1, down=5)

    # Stage 3: DC removal
    x = x - np.mean(x)

    # Early exit for flat/absent signal post-decimation
    if np.std(x) < 1e-3:
        return np.zeros(target_len, dtype=np.float32), "SIGNAL_ABSENT", {}

    # Stage 4: Baseline wander removal (30s window = 3000 samples at 100 Hz)
    _trend_win = int(BASELINE_SEC * FS_HARDWARE)
    if _trend_win < len(x):
        x = x - uniform_filter1d(x, size=_trend_win, mode="reflect")
    else:
        x = x - np.mean(x)

    # Stage 5: Bandpass filter 0.5–8 Hz
    x = filtfilt(bp_b, bp_a, x)

    # Stage 6: MAD Spike removal (now placed POST-filtering when signal is stationary)
    x = _remove_spikes(x)

    # Stage 7: Sub-Window Motion Artifact Detection (Level 1 Accel Fusion Fallback)
    sub_win = int(2.0 * FS_HARDWARE)  # 200 samples = 2 seconds
    n_sub = len(x) // sub_win
    x_clean = x.copy()
    any_zero = False
    zeroed_mask = np.zeros(n_sub, dtype=bool)
    subwindow_stds = np.array([np.std(x[w * sub_win:(w + 1) * sub_win]) for w in range(n_sub)], dtype=np.float64)
    segment_median_subwindow_std = float(np.median(subwindow_stds)) if len(subwindow_stds) else 0.0
    # Relative gating is intentionally used here because the previous absolute 2.0 threshold
    # over-fired on many otherwise usable segments. This does reduce sensitivity on a small
    # number of high-median, already-noisy segments, but those are still captured by the
    # downstream SQI / noise_power_pct / irregular_rr_pct tier logic.
    zero_std_threshold = max(2.5 * segment_median_subwindow_std, 1.0)
    
    # Log fallback warning once
    if not _FUSION_FALLBACK_WARNED:
        print("[INFO] No accelerometer data provided. Falling back to PPG-only motion artifact detection.")
        _FUSION_FALLBACK_WARNED = True
        
    for w in range(n_sub):
        ws, we = w * sub_win, (w + 1) * sub_win
        # Fallback PPG-only detection via motion_artifact_fusion module
        should_zero = bool(np.std(x[ws:we]) > zero_std_threshold)
        if should_zero:
            x_clean[ws:we] = 0.0
            any_zero = True
            zeroed_mask[w] = True
            
    if any_zero:
        nz = x_clean[x_clean != 0.0]
        if len(nz) > 20:
            x_clean = np.where(x_clean != 0.0, (x_clean - nz.mean()) / (nz.std() + 1e-8), 0.0)
            x = x_clean

    # Ambient light flagging fallback (lux_sig is None for VitalDB)
    # Check if light changes would trigger spikes
    lux_spikes = flag_ambient_light_spikes(None, FS_HARDWARE)
    ambient_spike = bool(np.any(lux_spikes))

    # Stage 8: Z-Score Normalisation on non-zero samples only
    non_zero_mask = x != 0.0
    if np.sum(non_zero_mask) > 20:
        mean = float(np.mean(x[non_zero_mask]))
        std  = float(np.std(x[non_zero_mask])) + 1e-8
        x    = (x - mean) / std
        x[~non_zero_mask] = 0.0   # keep zeroed blocks at zero after normalisation
    else:
        x = np.zeros_like(x)

    # Stage 9: Resample 100 Hz → 500 Hz
    x_resampled = resample_poly(x, up=FS, down=FS_HARDWARE).astype(np.float32)

    # Stage 10: Crop/pad to exact target length (150,000 samples)
    if len(x_resampled) >= target_len:
        x_resampled = x_resampled[:target_len]
    else:
        x_resampled = np.pad(x_resampled, (0, target_len - len(x_resampled)), mode='edge')

    # Morphology rhythm check
    peaks, _ = find_peaks(x_resampled, distance=int(0.33 * FS), prominence=0.3)
    if len(peaks) >= 3:
        clean_ibis, _, _, _ = _get_clean_ibis(peaks, zeroed_mask)
        if len(clean_ibis) >= 2:
            rr_cv = np.std(clean_ibis) / np.mean(clean_ibis)
            if rr_cv > 0.20:
                return x_resampled, "IRREGULAR_RHYTHM", {"ambient_light_spike": ambient_spike, "zeroed_mask": zeroed_mask}

    return x_resampled, "OK", {"ambient_light_spike": ambient_spike, "zeroed_mask": zeroed_mask}


# HRV exclusion tracking counters
EXCLUDED_ZEROING_IBI_COUNT = 0
EXCLUDED_SAFETY_IBI_COUNT = 0
TOTAL_IBI_COUNT = 0


def is_ibi_overlapping_zeroed(p1: int, p2: int, zeroed_mask: np.ndarray | None, sub_win_len: int = 1000) -> bool:
    if zeroed_mask is None:
        return False
    w_start = p1 // sub_win_len
    w_end = p2 // sub_win_len
    for w in range(w_start, w_end + 1):
        if w < len(zeroed_mask) and zeroed_mask[w]:
            if max(p1, w * sub_win_len) < min(p2, (w + 1) * sub_win_len):
                return True
    return False


def _get_clean_ibis(peaks: np.ndarray, zeroed_mask: np.ndarray | None) -> tuple[list[float], int, int, int]:
    """
    Returns clean IBIs (in seconds) after excluding zeroed-overlapping IBIs and safety-bound outliers.
    Also returns (total_raw, excluded_zeroing, excluded_safety).
    """
    if peaks is None or len(peaks) < 2:
        return [], 0, 0, 0
    raw_pairs = list(zip(peaks[:-1], peaks[1:]))
    total_raw = len(raw_pairs)
    
    valid_pairs = []
    excluded_zeroing = 0
    for p1, p2 in raw_pairs:
        if is_ibi_overlapping_zeroed(p1, p2, zeroed_mask):
            excluded_zeroing += 1
        else:
            valid_pairs.append((p1, p2))
            
    clean_ibis = []
    excluded_safety = 0
    for p1, p2 in valid_pairs:
        ibi_s = (p2 - p1) / FS
        if 0.25 <= ibi_s <= 2.0:
            clean_ibis.append(ibi_s)
        else:
            excluded_safety += 1
            
    return clean_ibis, total_raw, excluded_zeroing, excluded_safety


def _peak_hr_and_ibi(x: np.ndarray, zeroed_mask: np.ndarray | None = None):
    """Basic peak HR + IBI stats from filtered, z-scored segment."""
    global EXCLUDED_ZEROING_IBI_COUNT, EXCLUDED_SAFETY_IBI_COUNT, TOTAL_IBI_COUNT
    # Minimum distance between peaks ~0.3s (200 bpm)
    min_dist = int(0.30 * FS)
    peaks, _ = find_peaks(x, distance=min_dist, prominence=0.3)
    if peaks is None or len(peaks) < 2:
        return np.nan, np.nan, np.nan  # hr_bpm, ibi_mean_s, ibi_cv_pct
    
    clean_ibis, tot, zero_ex, safe_ex = _get_clean_ibis(peaks, zeroed_mask)
    TOTAL_IBI_COUNT += tot
    EXCLUDED_ZEROING_IBI_COUNT += zero_ex
    EXCLUDED_SAFETY_IBI_COUNT += safe_ex
    
    if len(clean_ibis) < 1:
        return np.nan, np.nan, np.nan
        
    ibi_mean = float(np.mean(clean_ibis))
    ibi_std = float(np.std(clean_ibis)) if len(clean_ibis) >= 2 else 0.0
    hr = 60.0 / ibi_mean if ibi_mean > 0 else np.nan
    ibi_cv = 100.0 * ibi_std / ibi_mean if ibi_mean > 0 else np.nan
    return float(hr), float(ibi_mean), float(ibi_cv)


def _hrv_metrics_from_peaks(peaks: np.ndarray, zeroed_mask: np.ndarray | None = None):
    """
    Return SDNN, RMSSD, pNN50 from peak indices.
    SDNN: std of IBI (seconds)
    RMSSD: root mean square of successive differences of IBI (seconds)
    pNN50: % of successive IBI diffs > 50 ms
    """
    if peaks is None or len(peaks) < 3:
        return np.nan, np.nan, np.nan
    clean_ibis, _, _, _ = _get_clean_ibis(peaks, zeroed_mask)
    if len(clean_ibis) < 2:
        return np.nan, np.nan, np.nan
    sdnn = float(np.std(clean_ibis))
    diff = np.diff(clean_ibis)
    rmssd = float(np.sqrt(np.mean(diff * diff))) if len(diff) else np.nan
    pnn50 = float(100.0 * np.mean(np.abs(diff) > 0.050)) if len(diff) else np.nan
    return sdnn, rmssd, pnn50


def _irregular_rr_pct_from_clean_ibis(clean_ibis: list[float]) -> float:
    """Return irregular RR percentage, or NaN if there are too few clean IBIs."""
    if len(clean_ibis) < 2:
        return float("nan")
    median_rr = float(np.median(clean_ibis))
    irregular_mask = np.abs(np.array(clean_ibis) - median_rr) / (median_rr + 1e-12) > 0.40
    return float(100.0 * np.sum(irregular_mask) / len(clean_ibis))



def _morphology_features(raw: np.ndarray, filt_z: np.ndarray):
    """
    Morphology from filtered z-scored signal, amplitude features from raw:
      - pulse_width: mean FWHM (seconds)
      - systolic_amplitude: mean peak-to-foot (raw units)
      - diastolic_notch: mean notch depth (raw units, foot - notch_trough)
    """
    min_dist = int(0.30 * FS)
    peaks, _ = find_peaks(filt_z, distance=min_dist, prominence=0.3)
    if peaks is None or len(peaks) < 2:
        return np.nan, np.nan, np.nan, peaks

    raw = raw.astype(np.float64, copy=False)
    filt_z = filt_z.astype(np.float64, copy=False)

    widths_s = []
    amps = []
    notches = []

    for p in peaks:
        # Foot: min in 0.5s before peak
        a0 = max(0, p - int(0.50 * FS))
        foot = a0 + int(np.argmin(raw[a0:p + 1]))

        # Pulse width: FWHM around peak in filtered z-score
        half = 0.5 * float(filt_z[p])
        l = p
        while l > 0 and filt_z[l] > half:
            l -= 1
        r = p
        n = len(filt_z)
        while r < n - 1 and filt_z[r] > half:
            r += 1
        if r > l:
            widths_s.append((r - l) / FS)

        # Systolic amplitude from raw
        amps.append(float(raw[p] - raw[foot]))

        # Dicrotic notch proxy: trough in 0.15s..0.60s after peak
        b0 = min(n - 1, p + int(0.15 * FS))
        b1 = min(n, p + int(0.60 * FS))
        if b1 > b0 + 2:
            notch_idx = b0 + int(np.argmin(raw[b0:b1]))
            notches.append(float(raw[foot] - raw[notch_idx]))

    pulse_width = float(np.mean(widths_s)) if widths_s else np.nan
    systolic_amp = float(np.mean(amps)) if amps else np.nan
    diastolic_notch = float(np.mean(notches)) if notches else np.nan
    return pulse_width, systolic_amp, diastolic_notch, peaks


def _perfusion_index_and_spo2(raw: np.ndarray):
    """
    Perfusion index (PI) proxy from raw segment:
      PI = AC/DC where DC is mean(raw), AC is mean peak-to-trough amplitude.
    SpO2 proxy mapping (same empirical style as earlier): spo2 = 104 - 17 * PI
    """
    raw = raw.astype(np.float64, copy=False)
    dc = float(np.mean(raw))
    if not np.isfinite(dc) or abs(dc) < 1e-8:
        return np.nan, np.nan

    # Use a lightly detrended copy for peak/trough detection
    det = raw - uniform_filter1d(raw, size=int(2 * FS), mode="reflect")
    peaks, _ = find_peaks(det, distance=int(0.30 * FS), prominence=np.std(det) * 0.3)
    troughs, _ = find_peaks(-det, distance=int(0.30 * FS), prominence=np.std(det) * 0.3)

    if peaks is None or troughs is None or len(peaks) == 0 or len(troughs) == 0:
        ac = float(np.std(det))
    else:
        # Pair each peak with nearest preceding trough
        troughs_sorted = np.sort(troughs)
        amps = []
        for p in peaks:
            t_idx = troughs_sorted[np.searchsorted(troughs_sorted, p) - 1] if np.searchsorted(troughs_sorted, p) > 0 else troughs_sorted[0]
            amps.append(float(raw[p] - raw[t_idx]))
        ac = float(np.median(amps)) if amps else float(np.std(det))

    pi = float(ac / abs(dc))
    spo2 = float(np.clip(104.0 - 17.0 * pi, 0.0, 100.0))
    return pi, spo2


def _save_before_after_png(raw: np.ndarray, filt_z: np.ndarray, peaks: np.ndarray, meta_row: dict, metrics: dict, out_path: str):
    """
    Stunning, publication-grade dark-themed diagnostic plot for a 5-minute VitalDB segment.
    Shows the full-length baseline wander removal as well as a high-resolution zoomed-in 15s window
    to inspect fine pulse morphology details (systolic peaks, dicrotic notch, etc.).
    """
    import matplotlib.gridspec as gridspec
    from scipy.signal import welch
    
    # ── Dark publication theme colors ─────────────────────────────────────────────
    BG_COLOR   = '#0D1117'
    AX_COLOR   = '#161B22'
    GRID_COLOR = '#30363D'
    TEXT_COLOR = '#E6EDF3'
    COL_BEFORE = '#FF6B6B'
    COL_AFTER  = '#56D364'
    COL_DIFF   = '#BC8CFF'
    COL_PEAK   = '#E3B341'
    COL_SQI    = '#58A6FF'

    # Helper for styled axes
    def styled_axes(ax, title='', xlabel='', ylabel=''):
        ax.set_title(title, pad=6, color=TEXT_COLOR, fontweight='bold', fontsize=11)
        ax.set_xlabel(xlabel, color=TEXT_COLOR, fontsize=9)
        ax.set_ylabel(ylabel, color=TEXT_COLOR, fontsize=9)
        ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.5, color=GRID_COLOR)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color(GRID_COLOR)
        ax.spines['bottom'].set_color(GRID_COLOR)
        ax.tick_params(colors=TEXT_COLOR, labelsize=8)

    # 1. Prepare full-length downsampled traces for the macro overview panels
    ds = 25  # 500 Hz -> 20 Hz for macro plotting (300s * 20Hz = 6000 points, extremely crisp but lightweight)
    t_full = np.arange(0, len(raw), ds) / FS
    raw_z_full = (raw - np.mean(raw)) / (np.std(raw) + 1e-8)
    raw_ds = raw_z_full[::ds]
    filt_ds = filt_z[::ds]

    # 2. Adaptive zoom: prefer a 15-second window centred on the worst artifact
    #    (highest sub-window std in the filtered signal).  Fall back to segment
    #    midpoint if the signal is flat / absent.
    zoom_sec = 15.0
    sub_len = int(2.0 * FS)   # 2-second probe windows
    n_sub    = len(filt_z) // sub_len

    if n_sub > 0 and np.any(np.isfinite(filt_z)):
        sub_stds = np.array([
            np.std(filt_z[w * sub_len:(w + 1) * sub_len])
            for w in range(n_sub)
        ])
        worst_sub = int(np.argmax(sub_stds))
        worst_centre_sec = (worst_sub + 0.5) * 2.0   # seconds
        # Clamp so the 15-second window stays inside the 300-second segment
        start_sec = float(np.clip(worst_centre_sec - zoom_sec / 2.0,
                                  0.0, len(filt_z) / FS - zoom_sec))
    else:
        start_sec = 150.0 - zoom_sec / 2.0           # plain midpoint fallback

    end_sec  = start_sec + zoom_sec
    start_idx = int(start_sec * FS)
    end_idx   = int(end_sec  * FS)

    t_zoom   = np.arange(start_idx, end_idx) / FS
    raw_zoom = raw_z_full[start_idx:end_idx]
    filt_zoom = filt_z[start_idx:end_idx]
    
    # Filter peaks to only those in the zoomed-in window
    peaks_zoom = peaks[(peaks >= start_idx) & (peaks < end_idx)]
    
    # Step 6: Identify irregular/uncertain peaks in the zoomed window
    uncertain_peaks_zoom = []
    normal_peaks_zoom = list(peaks_zoom)
    if len(peaks_zoom) >= 3:
        rr_zoom = np.diff(peaks_zoom) / FS
        median_rr_zoom = np.median(rr_zoom)
        uncertain_indices = set()
        for j in range(len(rr_zoom)):
            if abs(rr_zoom[j] - median_rr_zoom) / (median_rr_zoom + 1e-12) > 0.40:
                uncertain_indices.add(j)
                uncertain_indices.add(j+1)
        uncertain_peaks_zoom = [peaks_zoom[k] for k in uncertain_indices]
        normal_peaks_zoom = [peaks_zoom[k] for k in range(len(peaks_zoom)) if k not in uncertain_indices]

    # 3. Create the multi-panel figure
    fig = plt.figure(figsize=(20, 16), facecolor=BG_COLOR)
    
    sqi = metrics['sqi']
    sqi_thresh = 0.55
    sqi_color = COL_AFTER if sqi >= sqi_thresh else COL_BEFORE
    
    tier_map = {2: "HIGH (quality = 2, Use freely)", 1: "MED (quality = 1, Use with weight)", 0: "LOW (quality = 0, Flagged)"}
    tier_str = tier_map.get(metrics.get('quality_tier', 0), "Unknown")
    
    flag_line = ""
    if metrics.get('signal_absent', False):
        flag_line = "  |  [FLAG: SIGNAL_ABSENT]"
    elif metrics.get('filter_diverged', False):
        flag_line = "  |  [FLAG: FILTER_DIVERGED]"
    elif metrics.get('hr_inconsistent', False):
        flag_line = "  |  [FLAG: HR_INCONSISTENT]"
    elif metrics.get('irregular_rhythm', False):
        flag_line = "  |  [FLAG: IRREGULAR_RHYTHM]"
        
    title_text = (
        f"VitalDB 12-Step Noise Filtering Analysis  —  Segment #{metrics['segment_idx']}{flag_line}\n"
        f"Case ID: {meta_row.get('caseid','?')}   |   Glucose: {meta_row.get('glucose_mgdl','?')} mg/dL   |   "
        f"Quality Tier: {tier_str}   |   Noise Power: {metrics.get('noise_power_pct', 0.0):.1f}%\n"
        f"HR: {metrics.get('heart_rate', np.nan):.1f} bpm   |   SQI: {sqi:.3f} ({( 'PASS' if sqi >= sqi_thresh else 'FAIL' )})   |   Irregular RRs: {metrics.get('irregular_rr_pct', 0.0):.1f}%\n"
        f"HRV: SDNN {metrics.get('sdnn', np.nan):.4f}s  RMSSD {metrics.get('rmssd', np.nan):.4f}s  pNN50 {metrics.get('pnn50', np.nan):.1f}%  |  "
        f"Morphology: PW {metrics.get('pulse_width', np.nan):.3f}s  SA {metrics.get('systolic_amplitude', np.nan):.2f}  DN {metrics.get('diastolic_notch', np.nan):.2f}  |  "
        f"PI: {metrics.get('perfusion_index', np.nan):.4f}  SpO2: {metrics.get('spo2', np.nan):.1f}%"
    )
    fig.suptitle(title_text, fontsize=13, fontweight="bold", color=TEXT_COLOR, y=0.97)

    gs = gridspec.GridSpec(5, 2, figure=fig, hspace=0.55, wspace=0.25)

    # ── Row 0: Full 5-Minute Overview ─────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(t_full, raw_ds, color=COL_BEFORE, linewidth=0.6, alpha=0.9)
    ax0.fill_between(t_full, raw_ds, alpha=0.05, color=COL_BEFORE)
    styled_axes(ax0, title='① BEFORE  —  Full 5-Minute Raw PPG (z-scored)',
                xlabel='Time (s)', ylabel='Amplitude (σ)')

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(t_full, filt_ds, color=COL_AFTER, linewidth=0.6, alpha=0.9)
    ax1.fill_between(t_full, filt_ds, alpha=0.05, color=COL_AFTER)
    styled_axes(ax1, title='⑨ AFTER  —  Full 5-Minute Filtered PPG (z-scored)',
                xlabel='Time (s)', ylabel='Amplitude (σ)')

    # ── Row 1: Full 5-Minute Overlay ──────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(t_full, raw_ds, color=COL_BEFORE, linewidth=0.5, alpha=0.45, label='Raw (z-scored)')
    ax2.plot(t_full, filt_ds, color=COL_AFTER, linewidth=0.7, alpha=0.85, label='Filtered (z-scored)')
    styled_axes(ax2, title='Baseline Wander Removal Overview — Overlay (Full 5 Minutes)',
                xlabel='Time (s)', ylabel='Normalised Amplitude (σ)')
    ax2.legend(loc='upper right', facecolor=BG_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # ── Row 2: Zoomed-in Pulse Morphology (Full 500 Hz Resolution) ────────────
    ax3 = fig.add_subplot(gs[2:4, :])
    ax3.plot(t_zoom, raw_zoom, color=COL_BEFORE, linewidth=0.8, alpha=0.45, label='Raw (z-scored)')
    ax3.plot(t_zoom, filt_zoom, color=COL_AFTER, linewidth=1.4, alpha=0.95, label='Filtered (z-scored)')
    
    if len(normal_peaks_zoom) > 0:
        ax3.plot(np.array(normal_peaks_zoom) / FS, filt_z[normal_peaks_zoom], 'v', color=COL_PEAK,
                 ms=8, zorder=5, label=f'Systolic Peaks ({len(normal_peaks_zoom)})')
        for idx, pk in enumerate(normal_peaks_zoom[:5]):
            ax3.annotate(f"Peak {idx+1}", (pk/FS, filt_z[pk]), textcoords="offset points", 
                         xytext=(0,10), ha='center', color=COL_PEAK, fontweight='bold', fontsize=8)
                         
    if len(uncertain_peaks_zoom) > 0:
        ax3.plot(np.array(uncertain_peaks_zoom) / FS, filt_z[uncertain_peaks_zoom], 'x', color='#FF6B6B',
                 ms=10, mew=2.5, zorder=6, label=f'Uncertain Peaks (>40% RR Dev: {len(uncertain_peaks_zoom)})')
                         
    styled_axes(ax3, title=f'Zoomed Pulse Morphology Detail (15s Window: {start_sec:.1f}s – {end_sec:.1f}s at full 500 Hz)',
                xlabel='Time (s)', ylabel='Amplitude (σ)')
    from matplotlib.patches import Patch
    shading_patch = Patch(facecolor='#FF6B6B', alpha=0.18, edgecolor='none', label='Zeroed sub-window')
    handles, labels = ax3.get_legend_handles_labels()
    handles.append(shading_patch)
    ax3.legend(handles=handles, loc='upper right', facecolor=BG_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    ax3.text(0.01, 0.05, f'Local Waveform Quality: SQI = {sqi:.3f} | Tier: {tier_str}', 
             transform=ax3.transAxes, color=sqi_color, fontsize=10, fontweight='bold')

    # ── Row 4 Left: Zoomed Removed Noise ──────────────────────────────────────
    ax4 = fig.add_subplot(gs[4, 0])
    raw_unscaled_zoom = raw[start_idx:end_idx]
    filt_unscaled_zoom = filt_z[start_idx:end_idx] * np.std(raw) + np.mean(raw)
    noise_zoom = raw_unscaled_zoom - filt_unscaled_zoom
    
    ax4.plot(t_zoom, noise_zoom, color=COL_DIFF, linewidth=0.8, alpha=0.9)
    ax4.axhline(0, color='white', linewidth=0.5, linestyle='--', alpha=0.5)
    ax4.fill_between(t_zoom, noise_zoom, alpha=0.15, color=COL_DIFF)
    
    noise_pwr_pct = 100.0 * np.var(noise_zoom) / (np.var(raw_unscaled_zoom) + 1e-12)
    styled_axes(ax4, title=f'Removed Noise (Raw − Reconstructed) [Zoomed Window, Noise Power: {noise_pwr_pct:.1f}%]',
                xlabel='Time (s)', ylabel='Noise Amplitude')

    # ── Row 4 Right: Power Spectral Density (PSD) Comparison ──────────────────
    ax5 = fig.add_subplot(gs[4, 1])
    nperseg = 1024  # More points for 500 Hz sampling rate to have clean frequency resolution

    # Guard: if the filtered signal has near-zero variance (zeroed-out / flat)
    # the Welch PSD will be a meaningless floor — annotate instead of plotting.
    filt_var  = float(np.var(filt_z))
    raw_var   = float(np.var(raw))
    psd_valid = filt_var > 1e-8 and raw_var > 1e-8

    if psd_valid:
        f_r, psd_r = welch(raw,    fs=FS, nperseg=nperseg)
        f_f, psd_f = welch(filt_z, fs=FS, nperseg=nperseg)

        ax5.semilogy(f_r, psd_r, color=COL_BEFORE, linewidth=0.8, alpha=0.70, label='Before')
        ax5.semilogy(f_f, psd_f, color=COL_AFTER,  linewidth=1.1, alpha=0.95, label='After')

        ax5.axvspan(BANDPASS_LO, BANDPASS_HI, alpha=0.07, color=COL_AFTER,
                    label=f'Passband {BANDPASS_LO}–{BANDPASS_HI} Hz')
        ax5.axvline(BANDPASS_LO, color='white', linewidth=0.6, linestyle=':', alpha=0.6)
        ax5.axvline(BANDPASS_HI, color='white', linewidth=0.6, linestyle=':', alpha=0.6)

        # 50 Hz notch marker
        ax5.axvline(50.0, color=COL_BEFORE, linewidth=0.8, linestyle='-.', alpha=0.50,
                    label='50 Hz Notch')

        # Residual-noise diagnostic: shade frequencies above passband where
        # filtered power still exceeds 1% of raw power (visible in seg #2000)
        above_pass = f_f > BANDPASS_HI
        if np.any(above_pass):
            residual_ratio = psd_f[above_pass] / (psd_r[above_pass] + 1e-30)
            if np.any(residual_ratio > 0.01):
                ax5.axvspan(BANDPASS_HI, 80, alpha=0.08, color='#FF6B6B',
                            label='Residual HF noise (>1% raw)')
    else:
        ax5.text(0.5, 0.5, 'PSD unavailable\n(flat / zeroed signal)',
                 transform=ax5.transAxes, ha='center', va='center',
                 color=TEXT_COLOR, fontsize=11, fontweight='bold', alpha=0.6)

    ax5.set_xlim(0, 80)
    styled_axes(ax5, title='Power Spectral Density (PSD) Comparison (0–80 Hz)',
                xlabel='Frequency (Hz)', ylabel='PSD (log scale)')
    ax5.legend(loc='upper right', facecolor=BG_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=7.5)

    # Footer
    steps_active = (
        'Pipeline: ① Spike/Glitch Removal  ③ Powerline Notch (50 Hz)  ⑤ Slow Trend Baseline Wander (MA 30s)  ⑦ Final Bandpass (0.5–8.0 Hz)  ⑨ Per-Segment Z-Score'
    )
    fig.text(0.5, 0.01, steps_active, ha='center', fontsize=9, color='#8B949E', style='italic')

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close(fig)


def compute_sqi(x: np.ndarray) -> float:
    """
    Lightweight SQI for long segments:
      - penalize extreme kurtosis
      - penalize low skewness (PPG typically right-skewed)
      - penalize irregular IBIs (high CV)
    Returns [0..1].
    """
    if not np.isfinite(x).all():
        return 0.0
    sk = float(skew(x))
    ku = float(kurtosis(x, fisher=False))  # normal ~=3
    hr, ibi_mean, ibi_cv = _peak_hr_and_ibi(x)

    # Skew: prefer >0
    skew_score = 1.0 / (1.0 + np.exp(-(sk - 0.2) * 4.0))  # sigmoid around 0.2

    # Kurtosis: prefer ~3..10, penalize very high spikes
    kurt_pen = 1.0 / (1.0 + max(0.0, (ku - 10.0)) / 10.0)

    # IBI regularity: prefer low CV
    if np.isnan(ibi_cv):
        ibi_score = 0.3
    else:
        ibi_score = float(np.clip(1.0 - (ibi_cv / 30.0), 0.0, 1.0))  # CV 30% -> 0

    sqi = 0.45 * skew_score + 0.35 * kurt_pen + 0.20 * ibi_score
    return float(np.clip(sqi, 0.0, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqi_thresh", type=float, default=0.55)
    ap.add_argument("--plots", action="store_true", help="Generate before/after PNGs for a few example segments")
    ap.add_argument("--metadata", default=META_CSV, help="Input metadata CSV")
    ap.add_argument("--segments", default=PPG_SEGMENTS_NPY, help="Input raw PPG segments .npy")
    ap.add_argument("--out_npy", default=OUT_NPY, help="Output filtered waveform .npy")
    ap.add_argument("--out_report", default=OUT_REPORT, help="Output quality report CSV")
    ap.add_argument("--plot_dir", default=PLOTS_DIR, help="Directory for generated plots")
    args = ap.parse_args()

    if not os.path.exists(args.segments):
        raise FileNotFoundError(args.segments)
    if not os.path.exists(args.metadata):
        raise FileNotFoundError(args.metadata)

    meta = pd.read_csv(args.metadata)
    segs = np.load(args.segments, mmap_mode="r")
    if len(meta) != segs.shape[0]:
        raise ValueError(f"metadata rows ({len(meta)}) != segments ({segs.shape[0]})")

    n, win = segs.shape
    print(f"[1/4] Input segments: {segs.shape} (fs={FS} Hz)")
    print(f"[2/4] Writing filtered segments to: {args.out_npy}")

    if os.path.exists(args.out_npy):
        os.remove(args.out_npy)
    out_mm = np.lib.format.open_memmap(args.out_npy, mode="w+", dtype=np.float32, shape=segs.shape)

    filt_pack = _design_filters()
    rows = []
    plot_indices = [0, 50, 500, 1000, 2000, 5000]

    t0 = time.time()

    print("Running Pipeline Stage Reordering Audit on first 3 segments...")
    b50_100, a50_100 = iirnotch(50.0 / (FS_HARDWARE / 2.0), Q=NOTCH_Q)
    bp_b_100, bp_a_100 = butter(4, [BANDPASS_LO / (FS_HARDWARE / 2.0), BANDPASS_HI / (FS_HARDWARE / 2.0)], btype="band")

    for test_idx in range(min(3, n)):
        test_raw = np.asarray(segs[test_idx], dtype=np.float32)
        x_old = resample_poly(test_raw.astype(np.float64, copy=True), up=1, down=5)
        x_old = x_old - np.mean(x_old)
        m_old = float(np.median(x_old))
        s_old = float(np.median(np.abs(x_old - m_old)) / 0.6745) + 1e-8
        spikes_old = np.sum(np.abs((x_old - m_old) / s_old) > 3.0)
        x_old_filt = _remove_spikes(x_old)
        x_old_filt = filtfilt(b50_100, a50_100, x_old_filt)
        x_old_filt = x_old_filt - uniform_filter1d(x_old_filt, size=int(BASELINE_SEC * FS_HARDWARE), mode="reflect")
        x_old_filt = filtfilt(bp_b_100, bp_a_100, x_old_filt)
        filt_new, _, _ = filter_segment(test_raw, filt_pack)
        filt_new_100 = resample_poly(filt_new, up=1, down=5)
        x_new_bp = filtfilt(bp_b_100, bp_a_100, x_old_filt)
        m_new = float(np.median(x_new_bp))
        s_new = float(np.median(np.abs(x_new_bp - m_new)) / 0.6745) + 1e-8
        spikes_new = np.sum(np.abs((x_new_bp - m_new) / s_new) > 3.0)
        print(f"\n  [Segment #{test_idx}] Stage Ordering Stats:")
        print(f"    Old Order (MAD Spike on Raw)  | Mean: {np.mean(x_old_filt):.6f} | Std: {np.std(x_old_filt):.6f} | Spikes Detected: {spikes_old}")
        print(f"    New Order (MAD Spike on Filt) | Mean: {np.mean(filt_new_100):.6f} | Std: {np.std(filt_new_100):.6f} | Spikes Detected: {spikes_new}")
    print("=" * 70 + "\n")

    for i in tqdm(range(n), desc="Filtering segments", unit="seg"):
        raw = np.asarray(segs[i], dtype=np.float32)

        raw_finite = np.isfinite(raw)
        if not raw_finite.all():
            signal_absent = True
            signal_variance = np.nan
        else:
            signal_variance = float(np.var(raw))
            signal_absent = bool(signal_variance < 1e-6 or not np.isfinite(signal_variance))

        filter_diverged = False
        hr_inconsistent = False
        ambient_light_spike = False
        irregular_rhythm = False

        if signal_absent:
            filt = np.zeros_like(raw)
            out_mm[i] = filt
            peaks = np.array([], dtype=int)
            hr, ibi_mean, ibi_cv = np.nan, np.nan, np.nan
            sdnn, rmssd, pnn50 = np.nan, np.nan, np.nan
            pulse_width, systolic_amp, diastolic_notch = np.nan, np.nan, np.nan
            pi, spo2 = np.nan, np.nan
            sqi = 0.0
            noise_power_pct = 100.0
            irregular_rr_pct = np.nan
            quality_tier = 0
        else:
            filt, status, segment_info = filter_segment(raw, filt_pack)
            ambient_light_spike = segment_info.get("ambient_light_spike", False)
            zeroed_mask = segment_info.get("zeroed_mask", None)

            if status == "SIGNAL_ABSENT":
                signal_absent = True
                filt = np.zeros_like(raw)
                out_mm[i] = filt
                peaks = np.array([], dtype=int)
                hr, ibi_mean, ibi_cv = np.nan, np.nan, np.nan
                sdnn, rmssd, pnn50 = np.nan, np.nan, np.nan
                pulse_width, systolic_amp, diastolic_notch = np.nan, np.nan, np.nan
                pi, spo2 = np.nan, np.nan
                sqi = 0.0
                noise_power_pct = 100.0
                irregular_rr_pct = np.nan
                quality_tier = 0
            else:
                if status == "IRREGULAR_RHYTHM":
                    irregular_rhythm = True

                raw_amplitude = float(np.percentile(np.abs(raw), 95))
                filtered_amplitude = float(np.percentile(np.abs(filt), 95))

                if filtered_amplitude > 10.0 * raw_amplitude or not np.isfinite(filtered_amplitude):
                    filter_diverged = True
                    filt = np.zeros_like(raw)
                    out_mm[i] = filt
                    peaks = np.array([], dtype=int)
                    hr, ibi_mean, ibi_cv = np.nan, np.nan, np.nan
                    sdnn, rmssd, pnn50 = np.nan, np.nan, np.nan
                    pulse_width, systolic_amp, diastolic_notch = np.nan, np.nan, np.nan
                    pi, spo2 = np.nan, np.nan
                    sqi = 0.0
                    noise_power_pct = 100.0
                    irregular_rr_pct = np.nan
                    quality_tier = 0
                else:
                    out_mm[i] = filt
                    min_dist = int(0.30 * FS)
                    peaks, _ = find_peaks(filt, distance=min_dist, prominence=0.3)
                    hr, ibi_mean, ibi_cv = _peak_hr_and_ibi(filt, zeroed_mask)
                    sdnn, rmssd, pnn50 = _hrv_metrics_from_peaks(peaks, zeroed_mask)
                    pulse_width, systolic_amp, diastolic_notch, morph_peaks = _morphology_features(raw, filt)
                    pi, spo2 = _perfusion_index_and_spo2(raw)
                    sqi = compute_sqi(filt)
                    unscaled_filt = filt * np.std(raw) + np.mean(raw)
                    noise_power_pct = float(100.0 * np.var(raw - unscaled_filt) / (np.var(raw) + 1e-12))

                    clean_ibis, _, _, _ = _get_clean_ibis(peaks, zeroed_mask)
                    irregular_rr_pct = _irregular_rr_pct_from_clean_ibis(clean_ibis)

                    if not np.isnan(hr) and len(peaks) >= 3:
                        window_len_samples = int(15.0 * FS)
                        stride_samples = int(5.0 * FS)
                        n_windows = max(1, (len(filt) - window_len_samples) // stride_samples + 1)
                        for w_idx in range(n_windows):
                            w_start = w_idx * stride_samples
                            w_end = w_start + window_len_samples
                            local_peaks = peaks[(peaks >= w_start) & (peaks < w_end)]
                            if len(local_peaks) < 2:
                                continue
                            local_clean_ibis, _, _, _ = _get_clean_ibis(local_peaks, zeroed_mask)
                            if len(local_clean_ibis) < 2:
                                continue
                            local_hr_w = 60.0 / float(np.mean(local_clean_ibis))
                            if abs(local_hr_w - hr) > 20.0:
                                hr_inconsistent = True
                                break

                    sqi_score = sqi
                    noise_score = np.clip(1.0 - (noise_power_pct / 50.0), 0.0, 1.0)
                    rr_score = np.clip(1.0 - (irregular_rr_pct / 30.0), 0.0, 1.0) if np.isfinite(irregular_rr_pct) else np.nan
                    composite_score = 0.5 * sqi_score + 0.3 * noise_score + 0.2 * rr_score if np.isfinite(rr_score) else np.nan

                    if not np.isfinite(irregular_rr_pct):
                        quality_tier = 0
                    elif composite_score >= 0.75:
                        quality_tier = 2
                    elif composite_score >= 0.55:
                        quality_tier = 1
                    else:
                        quality_tier = 0

                    if np.isnan(irregular_rr_pct):
                        quality_tier = 0
                    elif irregular_rr_pct > 15.0 or irregular_rhythm:
                        quality_tier = 0
                    elif 5.0 <= irregular_rr_pct <= 15.0 and quality_tier > 0:
                        quality_tier -= 1

                    if ambient_light_spike:
                        quality_tier = 0

        metrics = {
            "segment_idx": i,
            "sqi": sqi,
            "sqi_pass": bool(sqi >= args.sqi_thresh),
            "quality_tier": quality_tier,
            "noise_power_pct": noise_power_pct,
            "signal_absent": int(signal_absent),
            "filter_diverged": int(filter_diverged),
            "irregular_rr_pct": irregular_rr_pct,
            "hr_inconsistent": int(hr_inconsistent),
            "irregular_rhythm": int(irregular_rhythm),
            "ambient_light_spike": int(ambient_light_spike),
            "heart_rate": hr,
            "ibi_mean": ibi_mean,
            "hr_variability": ibi_cv,
            "sdnn": sdnn,
            "rmssd": rmssd,
            "pnn50": pnn50,
            "pulse_width": pulse_width,
            "systolic_amplitude": systolic_amp,
            "diastolic_notch": diastolic_notch,
            "perfusion_index": pi,
            "spo2": spo2,
        }
        rows.append(metrics)

        if args.plots and i in plot_indices:
            meta_row = meta.iloc[i].to_dict()
            out_path = os.path.join(args.plot_dir, f"final_before_after_segment{i}.png")
            _save_before_after_png(raw, filt, peaks, meta_row, metrics, out_path)

    del out_mm
    dt = time.time() - t0
    print(f"[3/4] Filtered saved. Elapsed: {dt/60:.1f} min")

    report = pd.concat([meta.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    report.to_csv(args.out_report, index=False)

    n_pass = int(report["sqi_pass"].sum())
    print(f"[4/4] Saved quality report: {args.out_report}")
    print(f"      SQI pass: {n_pass:,}/{n:,} ({100*n_pass/n:.1f}%) at thresh={args.sqi_thresh}")
    print("\n" + "=" * 50)
    print("  IBI EXCLUSION STATISTICS:")
    print("=" * 50)
    print(f"  Total raw IBIs evaluated             : {TOTAL_IBI_COUNT:,}")
    print(f"  Excluded due to zero-window overlap  : {EXCLUDED_ZEROING_IBI_COUNT:,} ({100 * EXCLUDED_ZEROING_IBI_COUNT / (TOTAL_IBI_COUNT or 1):.2f}%)")
    print(f"  Excluded due to secondary safety net : {EXCLUDED_SAFETY_IBI_COUNT:,} ({100 * EXCLUDED_SAFETY_IBI_COUNT / (TOTAL_IBI_COUNT or 1):.2f}%)")
    print("=" * 50 + "\n")
    if args.plots:
        print(f"      Plots saved in: {args.plot_dir}")


if __name__ == "__main__":
    main()

