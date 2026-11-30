"""
Generic Crop Yield Prediction Pipeline and Portability Engine.
Loads a crop config profile, processes features, runs out-of-time CV,
and fits/saves the final models.
"""
import argparse
import json
import os
import pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')

# ML architectures
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# Core modules
from src.config import CROP_PROFILES, PROJECT_ROOT, YIELD_THRESHOLDS
from src.data_loader import load_and_preprocess
from src.features import build_feature_list
from src.models import get_cv_folds, clip_target_by_state, fit_models, summarize_cv_results

np.random.seed(42)

def main():
    parser = argparse.ArgumentParser(description="Train regional crop yield hindcasting models.")
    parser.add_argument(
        "crop_profile",
        choices=list(CROP_PROFILES.keys()),
        help="Crop profile name defined in src/config.py (e.g., kharif_rice)"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Optional path to custom crop yield CSV file."
    )
    parser.add_argument(
        "--climate_path",
        type=str,
        default=None,
        help="Optional path to custom GEE climate CSV file."
    )
    parser.add_argument(
        "--neighbors_path",
        type=str,
        default=None,
        help="Optional path to custom district neighbors JSON file."
    )
    parser.add_argument(
        "--include_district",
        action="store_true",
        default=False,
        help="Include District_mapped categorical feature."
    )
    parser.add_argument(
        "--include_ext_months",
        action="store_true",
        default=False,
        help="Include May and October extended months climate data."
    )
    parser.add_argument(
        "--include_soil_l1",
        action="store_true",
        default=False,
        help="Include Soil Moisture L1 feature."
    )
    parser.add_argument(
        "--include_interactions",
        action="store_true",
        default=False,
        help="Include climate interaction features."
    )
    parser.add_argument(
        "--include_yield_trend",
        action="store_true",
        default=False,
        help="Include yield trend feature."
    )
    parser.add_argument(
        "--include_lag3",
        action="store_true",
        default=False,
        help="Include 3-year temporal lag feature."
    )
    parser.add_argument(
        "--include_phenology",
        action="store_true",
        default=False,
        help="Include dynamic phenological alignment features."
    )
    parser.add_argument(
        "--include_sensor_flag",
        action="store_true",
        default=False,
        help="Include Post2000 sensor harmonization flag."
    )
    parser.add_argument(
        "--no_yield_lags",
        action="store_true",
        default=False,
        help="Disable all yield lag features for ablation experiment."
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to save structured evaluation JSON results."
    )

    args = parser.parse_args()

    crop_name = args.crop_profile
    profile = CROP_PROFILES[crop_name]
    target_col = profile["target_col"]

    print(f"\n=======================================================")
    print(f" TRAINING PIPELINE FOR CROP PROFILE: {crop_name.upper()} ")
    print(f"=======================================================\n")

    print("Step 1: Loading and preprocessing data...")
    df = load_and_preprocess(
        crop_profile_name=crop_name,
        data_path=args.data_path,
        climate_path=args.climate_path,
        neighbors_path=args.neighbors_path,
        include_district_feature=args.include_district,
        include_extended_months=args.include_ext_months,
        include_soil_l1=args.include_soil_l1,
        include_interactions=args.include_interactions,
        include_yield_trend=args.include_yield_trend,
        include_lag3=args.include_lag3,
        include_phenology=args.include_phenology
    )

    features = build_feature_list(
        df,
        crop_profile_name=crop_name,
        include_district_feature=args.include_district,
        include_extended_months=args.include_ext_months,
        include_soil_l1=args.include_soil_l1,
        include_interactions=args.include_interactions,
        include_yield_trend=args.include_yield_trend,
        include_lag3=args.include_lag3,
        include_phenology=args.include_phenology,
        include_sensor_flag=args.include_sensor_flag,
        include_yield_lags=not args.no_yield_lags
    )
    
    print(f"Features engineered: {len(features)}")
    
    X = df[features]
    y = df[target_col]
    
    unique_years = np.sort(df["Year"].unique())
    print(f"Data period: {unique_years.min()} to {unique_years.max()} ({len(unique_years)} years)")

    # Out-of-time chronological CV
    print("\nStep 2: Performing Out-of-Time Chronological Cross-Validation...")
    folds = get_cv_folds(df, unique_years)
    cat_features_list = ["State"]
    if args.include_district:
        cat_features_list.append("District_mapped")

    cv_results = []
    cv_best_iters = {'xgb': [], 'lgb': [], 'cb': []}

    for fold_idx, (actual_train_years, val_years, test_years) in enumerate(folds):
        train_mask = df["Year"].isin(actual_train_years)
        val_mask = df["Year"].isin(val_years)
        test_mask = df["Year"].isin(test_years)

        X_train, y_train = X[train_mask].copy(), y[train_mask].copy()
        X_val, y_val = X[val_mask].copy(), y[val_mask].copy()
        X_test, y_test = X[test_mask].copy(), y[test_mask].copy()

        # Clip target
        max_threshold = YIELD_THRESHOLDS.get(profile["crop_name"], 15.0)
        y_train = clip_target_by_state(df[train_mask], X_train, y_train, target_col, profile["clipping_quantile"], max_yield_threshold=max_threshold)

        # Train models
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

        # Collect best iterations
        cv_best_iters['xgb'].append(preds['xgb']['best_iter'])
        cv_best_iters['lgb'].append(preds['lgb']['best_iter'])
        cv_best_iters['cb'].append(preds['cb']['best_iter'])

        # Robust Blend Stacking
        p_ensemble = 0.10 * p_xgb + 0.10 * p_lgb + 0.80 * p_cb

        r2_xgb = r2_score(y_test, p_xgb)
        r2_lgb = r2_score(y_test, p_lgb)
        r2_cb = r2_score(y_test, p_cb)
        r2_ens = r2_score(y_test, p_ensemble)

        rmse_xgb = np.sqrt(mean_squared_error(y_test, p_xgb))
        mae_xgb = mean_absolute_error(y_test, p_xgb)
        rmse_lgb = np.sqrt(mean_squared_error(y_test, p_lgb))
        mae_lgb = mean_absolute_error(y_test, p_lgb)
        rmse_cb = np.sqrt(mean_squared_error(y_test, p_cb))
        mae_cb = mean_absolute_error(y_test, p_cb)
        rmse_ens = np.sqrt(mean_squared_error(y_test, p_ensemble))
        mae_ens = mean_absolute_error(y_test, p_ensemble)

        print(f"  Fold {fold_idx+1} | Test Period: {test_years.min()}-{test_years.max()} | CatBoost R²: {r2_cb:.4f} | CatBoost RMSE: {rmse_cb:.4f}")
        print(f"  Fold {fold_idx+1} | Test Period: {test_years.min()}-{test_years.max()} | Ensemble R²: {r2_ens:.4f} | Ensemble RMSE: {rmse_ens:.4f}")

        # ponytail: collect all model performance metrics to calculate averages in summary
        cv_results.append({
            'fold': fold_idx+1,
            'test_years': [int(y_val) for y_val in test_years],
            'n_train': int(train_mask.sum()),
            'n_val': int(val_mask.sum()),
            'n_test': int(test_mask.sum()),
            'xgb_r2': float(r2_xgb),
            'xgb_rmse': float(rmse_xgb),
            'xgb_mae': float(mae_xgb),
            'lgb_r2': float(r2_lgb),
            'lgb_rmse': float(rmse_lgb),
            'lgb_mae': float(mae_lgb),
            'cb_r2': float(r2_cb),
            'cb_rmse': float(rmse_cb),
            'cb_mae': float(mae_cb),
            'ens_r2': float(r2_ens),
            'ens_rmse': float(rmse_ens),
            'ens_mae': float(mae_ens),
        })

    summary = summarize_cv_results(cv_results)
    avg_xgb_r2, std_xgb_r2, avg_xgb_rmse, avg_xgb_mae = (
        summary['xgb']['avg_r2'], summary['xgb']['std_r2'], summary['xgb']['avg_rmse'], summary['xgb']['avg_mae']
    )
    avg_lgb_r2, std_lgb_r2, avg_lgb_rmse, avg_lgb_mae = (
        summary['lgb']['avg_r2'], summary['lgb']['std_r2'], summary['lgb']['avg_rmse'], summary['lgb']['avg_mae']
    )
    avg_cb_r2, std_cb_r2, avg_cb_rmse, avg_cb_mae = (
        summary['cb']['avg_r2'], summary['cb']['std_r2'], summary['cb']['avg_rmse'], summary['cb']['avg_mae']
    )
    avg_ens_r2, std_ens_r2, avg_rmse, avg_mae = (
        summary['ens']['avg_r2'], summary['ens']['std_r2'], summary['ens']['avg_rmse'], summary['ens']['avg_mae']
    )

    print("\n" + "="*80)
    print(f"CROSS-VALIDATION PERFORMANCE SUMMARY")
    print("="*80)
    for fold in cv_results:
        print(f"Fold {fold['fold']} | XGB R²: {fold['xgb_r2']:.4f} | LGB R²: {fold['lgb_r2']:.4f} | CB R²: {fold['cb_r2']:.4f} | Ens R²: {fold['ens_r2']:.4f}")
    print("-"*80)
    print(f"Average XGBoost   R²: {avg_xgb_r2:.4f} ± {std_xgb_r2:.4f} | RMSE = {avg_xgb_rmse:.4f} | MAE = {avg_xgb_mae:.4f}")
    print(f"Average LightGBM  R²: {avg_lgb_r2:.4f} ± {std_lgb_r2:.4f} | RMSE = {avg_lgb_rmse:.4f} | MAE = {avg_lgb_mae:.4f}")
    print(f"Average CatBoost  R²: {avg_cb_r2:.4f} ± {std_cb_r2:.4f} | RMSE = {avg_cb_rmse:.4f} | MAE = {avg_cb_mae:.4f}")
    print(f"Average Ensemble  R²: {avg_ens_r2:.4f} ± {std_ens_r2:.4f} | RMSE = {avg_rmse:.4f} | MAE = {avg_mae:.4f}")

    # Step 3: Train final models on full dataset for inference
    avg_cb_iters = int(np.round(np.mean(cv_best_iters['cb'])))
    avg_xgb_iters = int(np.round(np.mean(cv_best_iters['xgb'])))
    avg_lgb_iters = int(np.round(np.mean(cv_best_iters['lgb'])))
    
    print("\nStep 3: Training final ensemble models on the full dataset...")
    print(f"Optimal iterations found via CV (average): CatBoost={avg_cb_iters}, XGBoost={avg_xgb_iters}, LightGBM={avg_lgb_iters}")
    
    full_state_99th = df.groupby("State", observed=True)[target_col].quantile(profile["clipping_quantile"])
    max_threshold = YIELD_THRESHOLDS.get(profile["crop_name"], 15.0)
    ceilings = df["State"].map(full_state_99th).astype(float).fillna(max_threshold)
    y_final = y.clip(upper=ceilings)

    # CatBoost final model
    cb_final = cb.CatBoostRegressor(
        iterations=avg_cb_iters,
        learning_rate=profile["cb_params"]["learning_rate"],
        depth=profile["cb_params"]["depth"],
        l2_leaf_reg=profile["cb_params"]["l2_leaf_reg"],
        subsample=profile["cb_params"]["subsample"],
        random_strength=profile["cb_params"].get("random_strength", 1.0),
        bootstrap_type='Bernoulli',
        random_seed=42,
        verbose=0,
        allow_writing_files=False,
    )
    cb_final.fit(X, y_final, cat_features=cat_features_list, verbose=False)

    # XGBoost final model
    xgb_final = xgb.XGBRegressor(
        n_estimators=avg_xgb_iters,
        learning_rate=profile["xgb_params"]["learning_rate"],
        max_depth=profile["xgb_params"]["max_depth"],
        subsample=profile["xgb_params"]["subsample"],
        colsample_bytree=profile["xgb_params"]["colsample_bytree"],
        reg_lambda=profile["xgb_params"]["reg_lambda"],
        reg_alpha=profile["xgb_params"]["reg_alpha"],
        enable_categorical=True,
        random_state=42
    )
    xgb_final.fit(X, y_final, verbose=False)

    # LightGBM final model
    lgb_final = lgb.LGBMRegressor(
        n_estimators=avg_lgb_iters,
        learning_rate=profile["lgb_params"]["learning_rate"],
        max_depth=profile["lgb_params"]["max_depth"],
        num_leaves=profile["lgb_params"]["num_leaves"],
        subsample=profile["lgb_params"]["subsample"],
        subsample_freq=1,
        colsample_bytree=profile["lgb_params"]["colsample_bytree"],
        reg_lambda=profile["lgb_params"]["reg_lambda"],
        reg_alpha=profile["lgb_params"]["reg_alpha"],
        random_state=42,
        verbose=-1
    )
    lgb_final.fit(X, y_final)


    # Step 4: Serialize models
    output_dir = PROJECT_ROOT / "models"
    os.makedirs(output_dir, exist_ok=True)
    
    cb_path = output_dir / f"{crop_name}_cb_model.cbm"
    xgb_path = output_dir / f"{crop_name}_xgb_model.json"
    lgb_path = output_dir / f"{crop_name}_lgb_model.txt"
    meta_path = output_dir / f"{crop_name}_ensemble_weights.json"

    cb_final.save_model(str(cb_path))
    xgb_final.save_model(str(xgb_path))
    lgb_final.booster_.save_model(str(lgb_path))

    ensemble_weights = {
        "xgb": 0.10,
        "lgb": 0.10,
        "cb": 0.80,
        "features": list(features),
        "target_col": target_col
    }
    with open(meta_path, 'w') as f:
        json.dump(ensemble_weights, f, indent=4)

    # Step 5: Save structured CV & training metrics to results/
    results_json_path = pathlib.Path(args.output_json) if args.output_json else (PROJECT_ROOT / "results" / f"train_crop_{crop_name}.json")
    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    result_payload = {
        "crop_profile": crop_name,
        "crop_name": profile["crop_name"],
        "season": profile["season_prefix"],
        "target_col": target_col,
        "feature_flags": {
            "include_district": bool(args.include_district),
            "include_ext_months": bool(args.include_ext_months),
            "include_soil_l1": bool(args.include_soil_l1),
            "include_interactions": bool(args.include_interactions),
            "include_yield_trend": bool(args.include_yield_trend),
            "include_lag3": bool(args.include_lag3),
            "include_phenology": bool(args.include_phenology),
            "include_sensor_flag": bool(args.include_sensor_flag),
            "include_yield_lags": bool(not args.no_yield_lags),
        },
        "n_rows": int(len(df)),
        "n_districts": int(df[["State", "District_mapped"]].drop_duplicates().shape[0]),
        "n_features": int(len(features)),
        "features": list(features),
        "year_min": int(unique_years.min()),
        "year_max": int(unique_years.max()),
        "fold_test_years": [r["test_years"] for r in cv_results],
        "ensemble_weights": {"xgb": 0.10, "lgb": 0.10, "cb": 0.80},
        "sd_formula": "sample (ddof=1)",
        "optimal_cv_iterations": {
            "cb": avg_cb_iters,
            "xgb": avg_xgb_iters,
            "lgb": avg_lgb_iters,
        },
        "per_fold": cv_results,
        "summary": summary,
    }
    with open(results_json_path, 'w') as f:
        json.dump(result_payload, f, indent=4)

    print(f"\nFinal models successfully trained and serialized to: {output_dir}/")
    print(f"Structured evaluation metrics saved to: {results_json_path}")
    print(f"Done!\n")

if __name__ == "__main__":
    main()
