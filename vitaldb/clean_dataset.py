import os
import sys
import numpy as np
import pandas as pd

def main():
    # File Paths
    metadata_path = r"c:\Users\anshu\Downloads\EL_new\GlucoSense\vitaldb\metadata.csv"
    ppg_path = r"c:\Users\anshu\Downloads\EL_new\GlucoSense\vitaldb\ppg_segments.npy"
    cleaned_metadata_path = r"c:\Users\anshu\Downloads\EL_new\GlucoSense\vitaldb\cleaned_dataset.csv"
    cleaned_ppg_path = r"c:\Users\anshu\Downloads\EL_new\GlucoSense\vitaldb\cleaned_ppg_segments.npy"

    print("Step 1: Loading datasets...")
    if not os.path.exists(metadata_path):
        print(f"Error: {metadata_path} not found.")
        sys.exit(1)
    if not os.path.exists(ppg_path):
        print(f"Error: {ppg_path} not found.")
        sys.exit(1)

    df = pd.read_csv(metadata_path)
    
    # Using memory mapping to load large numpy array efficiently
    ppg = np.load(ppg_path, mmap_mode='r')

    print(f"Tabular dataset rows: {len(df)}")
    print(f"PPG segments rows: {ppg.shape[0]}")

    if len(df) != ppg.shape[0]:
        raise ValueError(f"Row count mismatch! metadata.csv has {len(df)} rows, but ppg_segments.npy has {ppg.shape[0]} rows.")

    print("\nStep 2: Evaluating Drop Criteria...")

    # --- DEFINE DROP CRITERIA ---
    # To append criteria later, simply define a new boolean series and add it to the list.
    
    # C1: Null Values
    c1_null = df.isnull().any(axis=1)
    
    # C2: Temperature Sensor Faults (outside [25, 38] degrees C)
    c2_temp = (
        (df["temp_mean"] < 25) | (df["temp_mean"] > 38) |
        (df["temp_min"] < 25) | (df["temp_min"] > 38)
    ).fillna(False) # fillna(False) because nulls are handled separately by C1
    
    # C3: Heart Rate Sensor Dropout
    c3_hr = ((df["hr_mean"] == 0) | (df["hr_min"] == 0)).fillna(False)
    
    # C4: SpO2 Sensor Artifact (spo2_mean < 60)
    c4_spo2 = (df["spo2_mean"] < 60).fillna(False)

    criteria = {
        "C1: Null Values": c1_null,
        "C2: Temp Sensor Faults": c2_temp,
        "C3: HR Sensor Dropout": c3_hr,
        "C4: SpO2 Sensor Artifact": c4_spo2,
    }

    # Combined drop-mask (Logical OR of C1 through C4)
    combined_drop_mask = pd.Series([False] * len(df))
    for name, mask in criteria.items():
        combined_drop_mask = combined_drop_mask | mask

    # Step 3: Print summary and overlaps table
    print("\n--- Flagged Rows Per Criterion ---")
    for name, mask in criteria.items():
        print(f"  {name:30}: {mask.sum()} rows flagged")
    
    print("\n--- Overlap Analysis ---")
    overlap_matrix = []
    keys = list(criteria.keys())
    for i in range(len(keys)):
        row = []
        for j in range(len(keys)):
            if i == j:
                row.append(criteria[keys[i]].sum())
            else:
                overlap = (criteria[keys[i]] & criteria[keys[j]]).sum()
                row.append(overlap)
        overlap_matrix.append(row)
        
    overlap_df = pd.DataFrame(overlap_matrix, index=keys, columns=keys)
    print(overlap_df.to_string())

    # Print Temperature Histogram breakdowns
    print("\n--- Temperature Histogram Binned Breakdowns ---")
    bins = [-np.inf, 10, 20, 30, 35, 36, 37, 38, 40, np.inf]
    labels = ["<10", "10-20", "20-30", "30-35", "35-36", "36-37", "37-38", "38-40", ">40"]
    for col in ["temp_mean", "temp_min"]:
        binned = pd.cut(df[col], bins=bins, labels=labels)
        print(f"\n{col} breakdown:")
        print(binned.value_counts(dropna=False).sort_index().to_string())


    # Step 4: Verify and print glucose extremes
    print("\nStep 4: Verifying Glucose Extremes (<40 mg/dL or >400 mg/dL)...")
    glucose_extremes = df[(df["glucose_mgdl"] < 40) | (df["glucose_mgdl"] > 400)]
    
    print(f"Found {len(glucose_extremes)} rows with extreme glucose values.")
    for idx, row in glucose_extremes.iterrows():
        caseid = int(row["caseid"])
        subjectid = int(row["subjectid"])
        glucose = row["glucose_mgdl"]
        
        triggered = []
        for name, mask in criteria.items():
            if mask.loc[idx]:
                triggered.append(name.split(":")[0])
        
        triggered_str = ", ".join(triggered) if triggered else "None (Kept)"
        print(f"  Row {idx:<5} | Case: {caseid:<5} | Subject: {subjectid:<5} | Glucose: {glucose:<6.1f} | Triggered: {triggered_str}")

    # Step 5 & 6: Apply the drop-mask to both datasets
    print("\nStep 5 & 6: Applying Drop Mask & Reindexing...")
    keep_mask = ~combined_drop_mask
    
    df_cleaned = df[keep_mask].copy()
    
    # Load raw PPG into memory for slicing and saving
    print("Loading PPG waveforms into memory for writing...")
    ppg_raw = np.load(ppg_path)
    ppg_cleaned = ppg_raw[keep_mask.values]

    # Reset pandas index
    df_cleaned.reset_index(drop=True, inplace=True)

    print(f"Cleaned Tabular shape: {df_cleaned.shape}")
    print(f"Cleaned PPG shape:     {ppg_cleaned.shape}")

    # Final assertion check
    if len(df_cleaned) != ppg_cleaned.shape[0]:
        raise ValueError(f"Row count mismatch after cleaning! df_cleaned: {len(df_cleaned)}, ppg_cleaned: {ppg_cleaned.shape[0]}")
    else:
        print("Assertion Passed: Cleaned tabular row count == Cleaned PPG row count.")

    # Step 7: Save output datasets
    print("\nStep 7: Saving Cleaned Datasets...")
    df_cleaned.to_csv(cleaned_metadata_path, index=False)
    np.save(cleaned_ppg_path, ppg_cleaned)
    print(f"Saved: {cleaned_metadata_path}")
    print(f"Saved: {cleaned_ppg_path}")

    # Step 8: Final Report
    original_count = len(df)
    total_dropped = combined_drop_mask.sum()
    final_count = len(df_cleaned)
    retention_pct = (final_count / original_count) * 100

    print("\n=== Final Data Cleaning Report ===")
    print(f"Original Row Count:                 {original_count}")
    for name, mask in criteria.items():
        print(f"  Dropped by {name:20}:      {mask.sum()}")
    print(f"Total Rows Dropped (Deduplicated):  {total_dropped}")
    print(f"Final Cleaned Row Count:            {final_count}")
    print(f"Final Retention Percentage:         {retention_pct:.2f}%")
    print("===================================\n")

if __name__ == "__main__":
    main()
