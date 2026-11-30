"""
Modular Feature Ablation Study Runner.
Runs the out-of-time chronological cross-validation for each feature stage
on Kharif Rice (including Canonical Production and No-Yield-Lag ablations)
and saves consistent, programmatically computed deltas to results/.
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


def run_ablation_stage(crop_name, profile, stage_opts):
    target_col = profile["target_col"]
    include_yield_lags = stage_opts.get("include_yield_lags", True)

    df = load_and_preprocess(
        crop_profile_name=crop_name,
        include_district_feature=stage_opts["include_district_feature"],
        include_extended_months=stage_opts["include_extended_months"],
        include_soil_l1=stage_opts["include_soil_l1"],
        include_interactions=stage_opts["include_interactions"],
        include_yield_trend=stage_opts["include_yield_trend"],
        include_lag3=stage_opts["include_lag3"]
    )

    features = build_feature_list(
        df,
        crop_profile_name=crop_name,
        include_district_feature=stage_opts["include_district_feature"],
        include_extended_months=stage_opts["include_extended_months"],
        include_soil_l1=stage_opts["include_soil_l1"],
        include_interactions=stage_opts["include_interactions"],
        include_yield_trend=stage_opts["include_yield_trend"],
        include_lag3=stage_opts["include_lag3"],
        include_yield_lags=include_yield_lags
    )

    X = df[features]
    y = df[target_col]

    unique_years = np.sort(df["Year"].unique())
    folds = get_cv_folds(df, unique_years)

    cat_features_list = ["State"]
    if stage_opts["include_district_feature"]:
        cat_features_list.append("District_mapped")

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
        "n_rows": int(len(df)),
        "n_districts": int(df[["State", "District_mapped"]].drop_duplicates().shape[0]),
        "n_features": int(len(features)),
        "per_fold": cv_results,
        "summary": summary,
    }


def main():
    crop_name = "kharif_rice"
    profile = CROP_PROFILES[crop_name]

    stages = [
        {
            "id": "stage_0_baseline",
            "name": "Stage 0: Baseline (Jun-Sep Climate)",
            "opts": {
                "include_district_feature": False,
                "include_extended_months": False,
                "include_soil_l1": False,
                "include_interactions": False,
                "include_yield_trend": False,
                "include_lag3": False,
                "include_yield_lags": True,
            }
        },
        {
            "id": "stage_1_district",
            "name": "Stage 1: + District Mapping",
            "opts": {
                "include_district_feature": True,
                "include_extended_months": False,
                "include_soil_l1": False,
                "include_interactions": False,
                "include_yield_trend": False,
                "include_lag3": False,
                "include_yield_lags": True,
            }
        },
        {
            "id": "stage_2_ext_months",
            "name": "Stage 2: + Extended Months (May/Oct)",
            "opts": {
                "include_district_feature": True,
                "include_extended_months": True,
                "include_soil_l1": False,
                "include_interactions": False,
                "include_yield_trend": False,
                "include_lag3": False,
                "include_yield_lags": True,
            }
        },
        {
            "id": "stage_3_soil_l1",
            "name": "Stage 3: + Soil Moisture L1",
            "opts": {
                "include_district_feature": True,
                "include_extended_months": True,
                "include_soil_l1": True,
                "include_interactions": False,
                "include_yield_trend": False,
                "include_lag3": False,
                "include_yield_lags": True,
            }
        },
        {
            "id": "stage_4_interactions",
            "name": "Stage 4: + Interaction Features",
            "opts": {
                "include_district_feature": True,
                "include_extended_months": True,
                "include_soil_l1": True,
                "include_interactions": True,
                "include_yield_trend": False,
                "include_lag3": False,
                "include_yield_lags": True,
            }
        },
        {
            "id": "stage_5_yield_trend",
            "name": "Stage 5: + Yield Trend Slope",
            "opts": {
                "include_district_feature": True,
                "include_extended_months": True,
                "include_soil_l1": True,
                "include_interactions": True,
                "include_yield_trend": True,
                "include_lag3": False,
                "include_yield_lags": True,
            }
        },
        {
            "id": "stage_6_canonical",
            "name": "Stage 6: Canonical Production (+District, +ExtMonths, +SoilL1, +Lag3)",
            "opts": {
                "include_district_feature": True,
                "include_extended_months": True,
                "include_soil_l1": True,
                "include_interactions": False,
                "include_yield_trend": False,
                "include_lag3": True,
                "include_yield_lags": True,
            }
        },
        {
            "id": "stage_7_no_yield_lag_stage0",
            "name": "Stage 7: No-Yield-Lag (Stage 0 Climate-Only)",
            "opts": {
                "include_district_feature": False,
                "include_extended_months": False,
                "include_soil_l1": False,
                "include_interactions": False,
                "include_yield_trend": False,
                "include_lag3": False,
                "include_yield_lags": False,
            }
        },
        {
            "id": "stage_8_no_yield_lag_canonical",
            "name": "Stage 8: No-Yield-Lag (Canonical Climate-Only)",
            "opts": {
                "include_district_feature": True,
                "include_extended_months": True,
                "include_soil_l1": True,
                "include_interactions": False,
                "include_yield_trend": False,
                "include_lag3": True,
                "include_yield_lags": False,
            }
        },
    ]

    print(f"\n=======================================================")
    print(f" RUNNING INCREMENTAL ABLATION STUDY FOR: {crop_name.upper()} ")
    print(f"=======================================================\n")

    stage_outputs = []
    stage0_ens_r2 = None
    stage0_ens_rmse = None
    stage0_cb_r2 = None
    stage0_cb_rmse = None

    results_table = []
    csv_rows = []

    for stage in stages:
        name = stage["name"]
        print(f"Running {name}...")
        out = run_ablation_stage(crop_name, profile, stage["opts"])
        ens = out["summary"]["ens"]
        cb_s = out["summary"]["cb"]

        if stage["id"] == "stage_0_baseline":
            stage0_ens_r2 = ens["avg_r2"]
            stage0_ens_rmse = ens["avg_rmse"]
            stage0_cb_r2 = cb_s["avg_r2"]
            stage0_cb_rmse = cb_s["avg_rmse"]

        delta_ens_r2 = ens["avg_r2"] - stage0_ens_r2
        delta_ens_rmse = ens["avg_rmse"] - stage0_ens_rmse
        delta_cb_r2 = cb_s["avg_r2"] - stage0_cb_r2
        delta_cb_rmse = cb_s["avg_rmse"] - stage0_cb_rmse

        stage_record = {
            "id": stage["id"],
            "name": name,
            "opts": stage["opts"],
            **out,
            "delta_ens_r2_vs_stage0": float(delta_ens_r2),
            "delta_ens_rmse_vs_stage0": float(delta_ens_rmse),
            "delta_cb_r2_vs_stage0": float(delta_cb_r2),
            "delta_cb_rmse_vs_stage0": float(delta_cb_rmse),
        }
        stage_outputs.append(stage_record)

        results_table.append([
            name,
            out["n_features"],
            f"{ens['avg_r2']:.4f}",
            f"{delta_ens_r2:+.4f}",
            f"{ens['avg_rmse']:.4f}",
            f"{delta_ens_rmse:+.4f}",
            f"{cb_s['avg_r2']:.4f}",
            f"{ens['fold_r2s'][0]:.4f}",
            f"{ens['fold_r2s'][1]:.4f}",
            f"{ens['fold_r2s'][2]:.4f}",
        ])

        csv_rows.append({
            "id": stage["id"],
            "name": name,
            "n_rows": out["n_rows"],
            "n_districts": out["n_districts"],
            "n_features": out["n_features"],
            "ens_avg_r2": ens["avg_r2"],
            "ens_std_r2": ens["std_r2"],
            "ens_avg_rmse": ens["avg_rmse"],
            "ens_avg_mae": ens["avg_mae"],
            "delta_ens_r2_vs_stage0": delta_ens_r2,
            "delta_ens_rmse_vs_stage0": delta_ens_rmse,
            "cb_avg_r2": cb_s["avg_r2"],
            "cb_std_r2": cb_s["std_r2"],
            "cb_avg_rmse": cb_s["avg_rmse"],
            "delta_cb_r2_vs_stage0": delta_cb_r2,
            "delta_cb_rmse_vs_stage0": delta_cb_rmse,
            "ens_fold1_r2": ens["fold_r2s"][0],
            "ens_fold2_r2": ens["fold_r2s"][1],
            "ens_fold3_r2": ens["fold_r2s"][2],
        })
        print(f"  Result -> Ens R²: {ens['avg_r2']:.4f} ({delta_ens_r2:+.4f}) | Ens RMSE: {ens['avg_rmse']:.4f} ({delta_ens_rmse:+.4f})\n")

    headers = ["Ablation Stage", "Feats", "Ens R²", "ΔR² vs S0", "Ens RMSE", "ΔRMSE vs S0", "CB R²", "F1 R²", "F2 R²", "F3 R²"]
    print("\n" + "=" * 110)
    print("ABLATION STUDY BENCHMARK SUMMARY")
    print("=" * 110)
    print(tabulate(results_table, headers=headers, tablefmt="grid"))
    print("=" * 110)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "ablation_waterfall_kharif_rice.json"
    csv_path = results_dir / "ablation_waterfall_kharif_rice.csv"
    with open(json_path, "w") as f:
        json.dump({"crop_profile": crop_name, "sd_formula": "sample (ddof=1)", "stages": stage_outputs}, f, indent=4)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"\nSaved ablation waterfall to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
