"""
Clean and Harmonize Crop Yield Data.
Addresses unit inconsistencies (coconuts), extreme yield outliers (data entry errors),
drops completely empty seasonal columns, and enforces zero sentinels or duplicate keys.
"""
import json
import pathlib
import sys
import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import YIELD_THRESHOLDS


def clean_file(file_path):
    print(f"Cleaning: {file_path.name}")
    df = pd.read_csv(file_path)

    crop_name = file_path.name.removeprefix("crop_").removesuffix("_season_year_wide_harmonized.csv")

    # Normalize any legacy -1.0 sentinels to NaN
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace(-1.0, np.nan)

    # 1. Address Coconut Unit Mismatch (Convert from single nuts to thousands of nuts, idempotently)
    if crop_name == "coconut":
        yield_cols = [c for c in df.columns if "Yield" in c]
        med_max = df[yield_cols].median().max() if yield_cols else 0.0
        if pd.notna(med_max) and med_max > 500.0:
            print("  -> Normalizing Coconut production and yield by /1000 (thousands of nuts)")
            for col in df.columns:
                if any(s in col for s in ["Production", "Yield"]) and pd.api.types.is_numeric_dtype(df[col]):
                    mask = df[col] > 0
                    df.loc[mask, col] = df.loc[mask, col] / 1000.0
        else:
            print("  -> Coconut already in thousands-of-nuts scale; skipping /1000 scaling")

    # 2. Address Extreme Yield Outliers using exact compound crop key from src/config.py
    outliers_clipped = {}
    if crop_name in YIELD_THRESHOLDS:
        thresh = YIELD_THRESHOLDS[crop_name]
        yield_cols = [c for c in df.columns if "Yield" in c]
        for y_col in yield_cols:
            mask = (df[y_col] > thresh) | (df[y_col] < 0)
            if mask.any():
                count = int(mask.sum())
                max_val = float(df.loc[mask, y_col].max())
                print(f"  -> Clipping {count} outliers in {y_col} (max: {max_val:.2f} > threshold: {thresh})")
                outliers_clipped[y_col] = {"count": count, "max_before": max_val, "threshold": thresh}

                # Invalidate outlier yield and production as NaN (no -1.0 sentinel)
                df.loc[mask, y_col] = np.nan
                p_col = y_col.replace("Yield", "Production")
                if p_col in df.columns:
                    df.loc[mask, p_col] = np.nan

    # 3. Identify and drop completely empty (all-NaN) seasonal columns
    id_cols = {"Crop_Name", "State", "District", "Year"}
    cols_to_drop = [col for col in df.columns if col not in id_cols and df[col].isna().all()]
    if cols_to_drop:
        print(f"  -> Dropping empty seasonal columns: {cols_to_drop}")
        df.drop(columns=cols_to_drop, inplace=True)

    # 4. Round numeric columns (excluding Year)
    float_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "Year"]
    df[float_cols] = df[float_cols].round(4)

    # 5. Integrity assertions
    num_check = df.select_dtypes(include=[np.number])
    neg1_count = int((num_check == -1.0).sum().sum())
    dup_count = int(df.duplicated(subset=["State", "District", "Year"]).sum())
    assert neg1_count == 0, f"-1.0 sentinel found in {file_path.name}"
    assert dup_count == 0, f"Duplicate rows found in {file_path.name}"

    yield_cols_after = [c for c in df.columns if "Yield" in c]
    max_yield_after = float(df[yield_cols_after].max().max()) if yield_cols_after and not df[yield_cols_after].dropna(how="all").empty else None
    min_yield_after = float(df[yield_cols_after].min().min()) if yield_cols_after and not df[yield_cols_after].dropna(how="all").empty else None
    if crop_name in YIELD_THRESHOLDS and max_yield_after is not None:
        assert max_yield_after <= YIELD_THRESHOLDS[crop_name], (
            f"Max yield {max_yield_after} exceeds threshold {YIELD_THRESHOLDS[crop_name]} in {file_path.name}"
        )
    if min_yield_after is not None:
        assert min_yield_after >= 0.0, f"Negative yield {min_yield_after} in {file_path.name}"

    df.to_csv(file_path, index=False)

    return crop_name, {
        "outliers_clipped": outliers_clipped,
        "dropped_empty_cols": cols_to_drop,
        "yield_threshold": YIELD_THRESHOLDS.get(crop_name),
        "max_yield_after_clean": max_yield_after,
        "min_yield_after_clean": min_yield_after,
        "sentinel_neg1_count": neg1_count,
        "duplicate_rows": dup_count,
        "final_rows": int(len(df)),
        "final_districts": int(df[["State", "District"]].drop_duplicates().shape[0]),
    }


def main():
    data_dir = REPO_ROOT / "data" / "processed"
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    audit_path = results_dir / "pipeline_audit.json"

    audit = {}
    if audit_path.exists():
        with open(audit_path, "r") as f:
            audit = json.load(f)

    crop_files = sorted(data_dir.glob("crop_*_season_year_wide_harmonized.csv"))
    print(f"Found {len(crop_files)} harmonized files to clean in {data_dir}")

    for f in crop_files:
        crop_name, stats = clean_file(f)
        if crop_name in audit:
            audit[crop_name].update(stats)
        else:
            audit[crop_name] = stats

    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=4)

    print(f"\nData cleaning and unit normalization complete! Audit saved to {audit_path}")


if __name__ == "__main__":
    main()
