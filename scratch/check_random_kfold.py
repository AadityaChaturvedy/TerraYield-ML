import json
import pathlib
import sys
import numpy as np
import pandas as pd
import catboost as cb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

sys.path.append(str(pathlib.Path(__file__).parent.parent.resolve()))

from src.config import PROJECT_ROOT, YIELD_THRESHOLDS
from src.data_loader import load_and_preprocess

np.random.seed(42)

TARGET_COL = "Kharif_Yield"


def main():
    df = load_and_preprocess(
        crop_profile_name="kharif_rice",
        include_district_feature=False,
        include_extended_months=False,
        include_soil_l1=False,
        include_interactions=False,
        include_yield_trend=False,
        include_lag3=False,
        include_phenology=False
    )

    df["Kharif_Precip_Total"] = df[["Precip_Jun", "Precip_Jul", "Precip_Aug", "Precip_Sep"]].sum(axis=1)
    df["Kharif_Temp_Mean"] = df[["Temp_Jun", "Temp_Jul", "Temp_Aug", "Temp_Sep"]].mean(axis=1)
    df["Kharif_Soil_Moist_L2"] = df[["Soil_Jun", "Soil_Jul", "Soil_Aug", "Soil_Sep"]].mean(axis=1)

    features = [
        "State", "Year", "Post2019",
        f"{TARGET_COL}_Lag1", f"{TARGET_COL}_Lag2",
        f"{TARGET_COL}_Spatial_Lag1",
        "Kharif_Area_Lag1", "Kharif_Production_Lag1",
        "Kharif_Precip_Total", "Kharif_Temp_Mean", "Kharif_Soil_Moist_L2"
    ]
    features = [f for f in features if f in df.columns]

    X = df[features]
    y = df[TARGET_COL]

    print("\nRunning standard Random 5-Fold Cross Validation...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    fold_results = []
    max_threshold = YIELD_THRESHOLDS.get("rice", 10.0)

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

        train_df = df.iloc[train_idx]
        state_99th = train_df.groupby("State", observed=True)[TARGET_COL].quantile(0.99)
        ceilings = X_train["State"].map(state_99th).astype(float).fillna(max_threshold)
        y_train = y_train.clip(upper=ceilings)

        model = cb.CatBoostRegressor(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            subsample=0.8,
            bootstrap_type='Bernoulli',
            random_seed=42,
            verbose=0,
            allow_writing_files=False
        )

        model.fit(X_train, y_train, cat_features=["State"], verbose=False)
        y_pred = model.predict(X_test)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        print(f"Fold {fold_idx} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | R^2: {r2:.4f}")
        fold_results.append({"fold": fold_idx, "r2": r2, "rmse": rmse, "mae": mae})

    r2s = [r["r2"] for r in fold_results]
    rmses = [r["rmse"] for r in fold_results]
    maes = [r["mae"] for r in fold_results]

    avg_r2, std_r2 = float(np.mean(r2s)), float(np.std(r2s, ddof=1))
    avg_rmse, std_rmse = float(np.mean(rmses)), float(np.std(rmses, ddof=1))
    avg_mae, std_mae = float(np.mean(maes)), float(np.std(maes, ddof=1))

    print(f"\nAverage RMSE: {avg_rmse:.4f} ± {std_rmse:.4f}")
    print(f"Average MAE:  {avg_mae:.4f} ± {std_mae:.4f}")
    print(f"Average R^2:  {avg_r2:.4f} ± {std_r2:.4f}")

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "random_kfold_leakage_benchmark.json"
    payload = {
        "crop_profile": "kharif_rice",
        "cv_scheme": "Random 5-Fold (KFold shuffle=True random_state=42)",
        "n_rows": int(len(df)),
        "n_features": int(len(features)),
        "sd_formula": "sample (ddof=1)",
        "per_fold": fold_results,
        "summary": {
            "avg_r2": avg_r2,
            "std_r2": std_r2,
            "avg_rmse": avg_rmse,
            "std_rmse": std_rmse,
            "avg_mae": avg_mae,
            "std_mae": std_mae,
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=4)
    print(f"Saved random KFold benchmark to {out_path}")


if __name__ == "__main__":
    main()
