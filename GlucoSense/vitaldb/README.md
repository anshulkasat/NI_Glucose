# GlucoSense Noise Filtering & Machine Learning Model Pipeline

This document provides a comprehensive overview of the **GlucoSense PPG Signal Processing & Machine Learning Pipeline** developed for non-invasive glucose estimation. It details the 8-stage streaming noise-filtering process, physiological feature extraction, dual-branch fusion neural network architecture, and diagnostic visualizations.

---

## 1. The 12-Step Noise Filtering & Signal Quality Pipeline

Located in the `vitaldb/` folder (`noise_filter_vitaldb_segments.py`), this pipeline processes 5-minute photoplethysmogram (PPG) segments (originally sampled at 500 Hz or downsampled to 100 Hz for filtering, and upsampled back to 500 Hz). The pipeline ensures that motion artifacts, baseline wander, and high-frequency noise are removed while preserving the underlying cardiac pulse morphology.

```mermaid
graph TD
    A[Raw PPG Segment] --> B[Step 1: Flatline/Dead Signal Rejection]
    B --> C[Step 2: Spike & Glitch Interpolation]
    C --> D[Step 3: Powerline Notch Filter 50 Hz]
    D --> E[Step 4: DC Offset & Mean Removal]
    E --> F[Step 5: Baseline Wander Removal 30s MA]
    F --> G[Step 6: Bandpass Filtering 0.5–8.0 Hz]
    G --> H[Step 7: Sub-Window Motion Artifact Zeroing]
    H --> I[Step 8: Z-Score Normalization]
    I --> J[Step 9: Resampling 100 Hz to 500 Hz]
    J --> K[Step 10: Peak & Rhythm Check]
    K --> L[Step 11: Feature & HRV Extraction]
    L --> M[Step 12: Composite Quality Score & Tiering]
```

### Detailed Pipeline Stages

1. **Flatline & Dead Signal Rejection (Step 1)**
   - Automatically detects inactive or absent signals.
   - If the variance $\sigma^2$ is less than $10^{-6}$ or values are non-finite, the segment is immediately rejected (flagged as `SIGNAL_ABSENT`).

2. **Spike & Glitch Removal (Step 2)**
   - Outliers are detected using **Median Absolute Deviation (MAD)**.
   - Any point exceeding $3.0 \times \text{MAD}$ from the median is flagged and replaced via linear interpolation using adjacent healthy samples.

3. **Powerline Mains Notch Filter (Step 3)**
   - An infinite impulse response (IIR) notch filter is designed at $50.0\text{ Hz}$ (Q-factor = 30.0) to suppress powerline electrical hum.

4. **DC Offset & Mean Removal (Step 4)**
   - Centers the PPG waveform at zero to remove sensor-specific baseline offsets.

5. **Baseline Wander Removal (Step 5)**
   - Employs a moving average (uniform filter) over a $30$-second window.
   - The moving average trend is subtracted from the signal to eliminate low-frequency respiratory and motion-induced baseline drift.

6. **Bandpass Filtering (Step 6)**
   - A 4th-order zero-phase Butterworth filter is applied with a passband of $[0.5, 8.0]\text{ Hz}$. This captures the fundamental heart rate frequencies and the dicrotic notch harmonics while discarding high-frequency noise.

7. **Sub-Window Motion Artifact Zeroing (Step 7)**
   - Segments are divided into 2-second sub-windows.
   - If the standard deviation of a sub-window exceeds $2.0$, the entire window is zeroed out to prevent transient motion artifacts from corrupting the neural network.

8. **Z-Score Normalization (Step 8)**
   - Normalizes the remaining non-zero samples of the waveform:
     $$x_{\text{normalized}} = \frac{x - \mu}{\sigma + 10^{-8}}$$

9. **Resampling (Step 9)**
   - Uses polyphase resampling to convert the clean signal from the $100\text{ Hz}$ hardware/processing frequency to the target $500\text{ Hz}$ resolution, ensuring compliance with clinical datasets (e.g., VitalDB).

10. **Peak Detection & Rhythm Check (Step 10)**
    - Identifies systolic peaks using a minimum distance threshold of $0.3\text{ seconds}$ and a peak prominence of $0.3$.
    - Computes the Coefficient of Variation (CV) of the Inter-Beat Intervals (IBIs). If CV exceeds $0.20$, the segment is flagged as `IRREGULAR_RHYTHM`.

11. **Feature & HRV Extraction (Step 11)**
    - Extracts 33 features including heart rate variability (HRV) metrics, perfusion index, and wave morphology characteristics (detailed in Section 2).

12. **Composite Quality Score & Tiering (Step 12)**
    - Computes an overall signal quality metric based on Skewness, Kurtosis, and IBI regularity.
    - Classifies waveforms into three tiers:
      - **Tier 2 (High Quality):** Score $\ge 0.75$. Safe for clinical inference.
      - **Tier 1 (Medium Quality):** Score $\in [0.55, 0.75)$. Use with caution.
      - **Tier 0 (Low Quality):** Score $< 0.55$ or overrides (e.g., flag conditions). Rejected.

---

## 2. Machine Learning Model Architecture

The GlucoSense Predictor utilizes a **Dual-Branch Fusion Neural Network** to combine raw high-resolution time-series waveforms with slow-moving tabular physiological data.

```
                  ┌──────────────────────┐
                  │ PPG Waveform (10k,1) │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │ 5x Conv1D + BatchNorm│
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │ GlobalAveragePooling │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │  Dense Branch (256)  │
                  └──────────┬───────────┘
                             │
                             ▼             ┌──────────────────────┐
                             │             │ Tabular Feats (33,)  │
                             │             └──────────┬───────────┘
                             │                        ▼
                             │             ┌──────────────────────┐
                             │             │  3x Dense + BatchNorm│
                             │             └──────────┬───────────┘
                             │                        ▼
                             │             ┌──────────────────────┐
                             │             │  Dense Branch (64)   │
                             │             └──────────┬───────────┘
                             ▼                        ▼
                  ┌──────────────────────────────────────────────┐
                  │              Concatenation Layer             │
                  └──────────────────────┬───────────────────────┘
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │            Fusion Dense Layers               │
                  └──────────────────────┬───────────────────────┘
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │        Linear Output (Glucose mg/dL)         │
                  └──────────────────────────────────────────────┘
```

### Network Branch Specification

- **PPG CNN Branch:**
  - Designed to extract shift-invariant features from the 20-second upsampled PPG window (shape: `(10000, 1)`).
  - Composed of 5 successive 1D Convolutional layers with kernel sizes scaling down from 15 to 3 (`64@15 -> 128@9 -> 256@7 -> 256@5 -> 128@3`).
  - Batch Normalization is applied after each layer.
  - Features are pooled via Global Average Pooling 1D and passed to a 256-unit Dense layer with a 30% dropout.

- **Tabular Dense Branch:**
  - Processes 33 demographic, quality, and HRV features.
  - Feeds into three dense layers (`256 -> 128 -> 64`) with Batch Normalization and 20% dropout.

- **Feature Fusion Network:**
  - Concatenates the 256-dimensional CNN feature vector and the 64-dimensional tabular feature vector.
  - Passes the combined 320-dimensional representation through deep fully-connected layers (`256 -> 128`) with Huber loss optimization and a final linear activation output for blood glucose prediction (mg/dL).

### Feature Input Table

| Category | Feature Name | Description |
|---|---|---|
| **Demographics** | `age`, `sex`, `height_cm`, `weight_kg`, `bmi` | Age, gender encoding, height, weight, and computed BMI |
| **Vital Stats** | `hr_mean`, `hr_std`, `hr_min`, `hr_max` | Heart rate statistics over the segment |
| **Vitals (Cont.)** | `spo2_mean`, `spo2_std`, `spo2_min`, `spo2_max` | SpO2 stats over the segment |
| **Vitals (Cont.)** | `temp_mean`, `temp_std`, `temp_min`, `temp_max` | Skin temperature stats |
| **Quality Metrics** | `noise_power_pct`, `signal_absent`, `filter_diverged` | Percentage noise power, dead signal, and gain explosion flags |
| **Rhythm & HRV**| `irregular_rr_pct`, `hr_inconsistent`, `heart_rate`, `ibi_mean` | Rhythm regularity percentage, consistency flags, and average IBI |
| **HRV Metrics** | `hr_variability`, `sdnn`, `rmssd`, `pnn50` | Standard metrics for autonomic nervous system activity |
| **Wave Morphology**| `pulse_width`, `systolic_amplitude`, `diastolic_notch` | FWHM of pulses, raw pulse height, and dicrotic notch depth proxy |
| **Estimated Vitals**| `perfusion_index`, `spo2` | Pulse strength (AC/DC) and oxygenation saturation proxies |

---

## 3. Before and After Noise Filtering Plots

A visual diagnostic directory (`plots_quality2/`) displays representative segments before and after filtering. These plots provide a visual explanation of baseline wander correction, high-frequency noise removal, powerline notch suppression, and morphological preservation.

### Segment Visualizations

Below are the key generated segments demonstrating various signal qualities:

#### Segment 0: Clean Baseline Recovery (Tier 2 - High Quality)
Shows perfect recovery of the PPG waveform from baseline drift. The cardiac rhythm, systolic peaks, and diastolic decays are clearly preserved, resulting in an excellent Signal Quality Index (SQI).
![Segment 0 Diagnostic Plot](plots_quality2/before_after_segment0.png)

#### Segment 50: Steady Pulse Reconstruction (Tier 2 - High Quality)
Demonstrates the bandpass filter and baseline-wander removal successfully eliminating slow breathing variations. The Power Spectral Density (PSD) comparison reveals the clean removal of out-of-band noise.
![Segment 50 Diagnostic Plot](plots_quality2/before_after_segment50.png)

#### Segment 500: Powerline Hum Suppression (Tier 1 - Medium Quality)
Illustrates the elimination of 50 Hz powerline hum. The PSD graph displays a sharp drop at 50 Hz due to the notch filter, restoring the clean morphology.
![Segment 500 Diagnostic Plot](plots_quality2/before_after_segment500.png)

#### Segment 1000: Motion Artifact Suppression (Tier 0 - Low Quality)
Exhibits standard motion artifact zeroing (zeroing out blocks where standard deviation exceeds 2.0). Since blocks are zeroed out, it is flagged with a lower quality score, shielding the model from training on corrupted segments.
![Segment 1000 Diagnostic Plot](plots_quality2/before_after_segment1000.png)

#### Segment 2000: Severe Baseline Wander Correction
A highly irregular baseline is flattened completely into a clean, normalized PPG signal.
![Segment 2000 Diagnostic Plot](plots_quality2/before_after_segment2000.png)

#### Segment 5000: Flatline/Dead Signal Flagging (Tier 0)
Shows a case where the signal is mostly absent or falls below the variance threshold, demonstrating the dead signal rejection logic.
![Segment 5000 Diagnostic Plot](plots_quality2/before_after_segment5000.png)

---

## How to Regenerate Plots
To regenerate these publication-ready diagnostic plots, run:
```bash
python vitaldb/noise_filter_vitaldb_segments.py --plots
```
The output plots will be saved in `vitaldb/plots_quality2/`.
