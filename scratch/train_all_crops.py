"""
Batch Training and Evaluation Script for All Crops.
Loops through all 15 crops defined in src/config.py, executes out-of-time
chronological validation, and saves consistent per-model metrics to results/.
"""
import json
import pathlib
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from tabulate import tabulate

warnings.filterwarnings('ignore')

sys.path.append(str(pathlib.Path(__file__).parent.parent.resolve()))

from src.config import CROP_PROFILES, PROJECT_ROOT, YIELD_THRESHOLDS
from src.data_loader import load_and_preprocess
from src.features import build_feature_list
from src.models import get_cv_folds, clip_target_by_state, fit_models, summarize_cv_results

np.random.seed(42)


def train_and_evaluate_crop(crop_name):
    profile = CROP_PROFILES[crop_name]
    target_col = profile["target_col"]

    data_path = PROJECT_ROOT / "data" / "processed" / f"crop_{profile['crop_name']}_season_year_wide_harmonized.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = load_and_preprocess(
        crop_profile_name=crop_name,
        data_path=data_path,
        include_district_feature=True,
        include_extended_months=True,
        include_soil_l1=True,
        include_interactions=False,
        include_yield_trend=False,
        include_lag3=True,
        include_phenology=False
    )

    features = build_feature_list(
        df,
        crop_profile_name=crop_name,
        include_district_feature=True,
        include_extended_months=True,
        include_soil_l1=True,
        include_interactions=False,
        include_yield_trend=False,
        include_lag3=True,
        include_phenology=False,
        include_sensor_flag=False
    )

    X = df[features]
    y = df[target_col]

    unique_years = np.sort(df["Year"].unique())
    folds = get_cv_folds(df, unique_years)
    cat_features_list = ["State", "District_mapped"]
    max_threshold = YIELD_THRESHOLDS.get(profile["crop_name"], 15.0)

    cv_results = []
    for fold_idx, (actual_train_years, val_years, test_years) in enumerate(folds):
        train_mask = df["Year"].isin(actual_train_years)
        val_mask = df["Year"].isin(val_years)
        test_mask = df["Year"].isin(test_years)

        X_train, y_train = X[train_mask].copy(), y[train_mask].copy()
        X_val, y_val = X[val_mask].copy(), y[val_mask].copy()
        X_test, y_test = X[test_mask].copy(), y[test_mask].copy()

        y_train = clip_target_by_state(
            df[train_mask], X_train, y_train, target_col,
            profile["clipping_quantile"], max_yield_threshold=max_threshold
        )

        preds = fit_models(
            X_train, y_train, X_val, y_val, X_test, y_test,
            cat_features=cat_features_list,
            cb_params=profile["cb_params"],
            xgb_params=profile["xgb_params"],
            lgb_params=profile["lgb_params"]
        )

        p_xgb = preds['xgb']['test']
        p_lgb = preds['lgb']['test']
        p_cb = preds['cb']['test']
        p_ens = 0.10 * p_xgb + 0.10 * p_lgb + 0.80 * p_cb

        cv_results.append({
            'fold': fold_idx + 1,
            'test_years': [int(yv) for yv in test_years],
            'xgb_r2': float(r2_score(y_test, p_xgb)),
            'xgb_rmse': float(np.sqrt(mean_squared_error(y_test, p_xgb))),
            'xgb_mae': float(mean_absolute_error(y_test, p_xgb)),
            'lgb_r2': float(r2_score(y_test, p_lgb)),
            'lgb_rmse': float(np.sqrt(mean_squared_error(y_test, p_lgb))),
            'lgb_mae': float(mean_absolute_error(y_test, p_lgb)),
            'cb_r2': float(r2_score(y_test, p_cb)),
            'cb_rmse': float(np.sqrt(mean_squared_error(y_test, p_cb))),
            'cb_mae': float(mean_absolute_error(y_test, p_cb)),
            'ens_r2': float(r2_score(y_test, p_ens)),
            'ens_rmse': float(np.sqrt(mean_squared_error(y_test, p_ens))),
            'ens_mae': float(mean_absolute_error(y_test, p_ens)),
        })

    summary = summarize_cv_results(cv_results)

    return {
        "crop_profile": crop_name,
        "crop_name": profile["crop_name"],
        "season": profile["season_prefix"],
        "target_col": target_col,
        "n_rows": int(len(df)),
        "n_districts": int(df[["State", "District_mapped"]].drop_duplicates().shape[0]),
        "n_features": int(len(features)),
        "year_min": int(unique_years.min()),
        "year_max": int(unique_years.max()),
        "fold_test_years": [r["test_years"] for r in cv_results],
        "sd_formula": "sample (ddof=1)",
        "ensemble_weights": {"xgb": 0.10, "lgb": 0.10, "cb": 0.80},
        "per_fold": cv_results,
        "summary": summary,
    }


def main():
    print("Starting batch evaluation for all 15 crops...")
    results = {}
    csv_rows = []
    table_data = []

    for crop_name in CROP_PROFILES.keys():
        print(f"\nEvaluating: {crop_name.upper()}...")
        res = train_and_evaluate_crop(crop_name)
        results[crop_name] = res
        ens = res["summary"]["ens"]
        cb_s = res["summary"]["cb"]
        xgb_s = res["summary"]["xgb"]
        lgb_s = res["summary"]["lgb"]

        print(
            f"  Ensemble R²: {ens['avg_r2']:.4f} ± {ens['std_r2']:.4f} | RMSE: {ens['avg_rmse']:.4f} | "
            f"CatBoost R²: {cb_s['avg_r2']:.4f} ± {cb_s['std_r2']:.4f}"
        )

        table_data.append([
            res["crop_profile"],
            res["season"],
            f"{ens['avg_r2']:.4f} ± {ens['std_r2']:.4f}",
            f"{ens['avg_rmse']:.4f}",
            f"{ens['avg_mae']:.4f}",
            f"{cb_s['avg_r2']:.4f} ± {cb_s['std_r2']:.4f}",
            f"{ens['fold_r2s'][0]:.4f}",
            f"{ens['fold_r2s'][1]:.4f}",
            f"{ens['fold_r2s'][2]:.4f}",
        ])

        csv_rows.append({
            "crop_profile": res["crop_profile"],
            "crop_name": res["crop_name"],
            "season": res["season"],
            "n_rows": res["n_rows"],
            "n_districts": res["n_districts"],
            "n_features": res["n_features"],
            "ens_avg_r2": round(ens["avg_r2"], 4),
            "ens_std_r2": round(ens["std_r2"], 4),
            "ens_avg_rmse": round(ens["avg_rmse"], 4),
            "ens_avg_mae": round(ens["avg_mae"], 4),
            "cb_avg_r2": round(cb_s["avg_r2"], 4),
            "cb_std_r2": round(cb_s["std_r2"], 4),
            "cb_avg_rmse": round(cb_s["avg_rmse"], 4),
            "cb_avg_mae": round(cb_s["avg_mae"], 4),
            "lgb_avg_r2": round(lgb_s["avg_r2"], 4),
            "lgb_std_r2": round(lgb_s["std_r2"], 4),
            "lgb_avg_rmse": round(lgb_s["avg_rmse"], 4),
            "lgb_avg_mae": round(lgb_s["avg_mae"], 4),
            "xgb_avg_r2": round(xgb_s["avg_r2"], 4),
            "xgb_std_r2": round(xgb_s["std_r2"], 4),
            "xgb_avg_rmse": round(xgb_s["avg_rmse"], 4),
            "xgb_avg_mae": round(xgb_s["avg_mae"], 4),
            "ens_fold1_r2": round(ens["fold_r2s"][0], 4),
            "ens_fold2_r2": round(ens["fold_r2s"][1], 4),
            "ens_fold3_r2": round(ens["fold_r2s"][2], 4),
            "cb_fold1_r2": round(cb_s["fold_r2s"][0], 4),
            "cb_fold2_r2": round(cb_s["fold_r2s"][1], 4),
            "cb_fold3_r2": round(cb_s["fold_r2s"][2], 4),
        })

    headers = ["Crop Profile", "Season", "Ens R² (±SD)", "Ens RMSE", "Ens MAE", "CB R² (±SD)", "F1 R²", "F2 R²", "F3 R²"]
    print("\n" + "=" * 105)
    print("ALL CROPS CHRONOLOGICAL VALIDATION METRICS")
    print("=" * 105)
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    print("=" * 105)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "all_crops_cv_results.json"
    csv_path = results_dir / "all_crops_cv_summary.csv"

    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    print(f"\nSaved structured JSON to {json_path}")
    print(f"Saved summary CSV to {csv_path}")


if __name__ == "__main__":
    main()
