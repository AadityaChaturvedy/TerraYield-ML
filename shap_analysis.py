"""
Model Interpretability and Feature Attribution via TreeSHAP.
Trains the primary XGBoost model on the selected crop (default: kharif_rice),
computes exact TreeSHAP values, saves global interpretability plots, and writes
ranked mean |SHAP| importances to results/.
"""
import argparse
import json
import os
import pathlib
import sys
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings('ignore')

sys.path.append(str(pathlib.Path(__file__).parent.resolve()))

from src.config import CROP_PROFILES, PROJECT_ROOT, YIELD_THRESHOLDS
from src.data_loader import load_and_preprocess
from src.features import build_feature_list
from src.models import clip_target_by_state

np.random.seed(42)


def run_shap_analysis(crop_name, output_dir):
    profile = CROP_PROFILES[crop_name]
    target_col = profile["target_col"]
    max_threshold = YIELD_THRESHOLDS.get(profile["crop_name"], 15.0)

    data_path = PROJECT_ROOT / "data" / "processed" / f"crop_{profile['crop_name']}_season_year_wide_harmonized.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    print(f"Loading and preprocessing data for {crop_name}...")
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

    X = df[features].copy()
    y = df[target_col].copy()

    for col in ["State", "District_mapped"]:
        if col in X.columns:
            X[col] = X[col].astype('category')

    y_clipped = clip_target_by_state(
        df, X, y, target_col,
        profile["clipping_quantile"], max_yield_threshold=max_threshold
    )

    print("Training primary XGBoost model on full dataset...")
    xgb_params = profile["xgb_params"].copy()
    xgb_params.pop("enable_categorical", None)

    model = xgb.XGBRegressor(
        n_estimators=xgb_params.get("n_estimators", 500),
        learning_rate=xgb_params.get("learning_rate", 0.05),
        max_depth=xgb_params.get("max_depth", 6),
        subsample=xgb_params.get("subsample", 0.8),
        colsample_bytree=xgb_params.get("colsample_bytree", 0.8),
        reg_lambda=xgb_params.get("reg_lambda", 5.0),
        reg_alpha=xgb_params.get("reg_alpha", 1.0),
        enable_categorical=True,
        random_state=42
    )
    model.fit(X, y_clipped, verbose=False)

    print("Calculating exact TreeSHAP values via XGBoost native pred_contribs...")
    dmat = xgb.DMatrix(X, enable_categorical=True)
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    shap_matrix = contribs[:, :-1]

    mean_abs_shap = np.abs(shap_matrix).mean(axis=0)
    sorted_indices = np.argsort(mean_abs_shap)[::-1]
    top_indices = sorted_indices[:15]

    print("\nTop 15 features by mean absolute SHAP value:")
    for idx in top_indices:
        print(f"  - {X.columns[idx]}: {mean_abs_shap[idx]:.4f}")

    os.makedirs(output_dir, exist_ok=True)

    # Render plots via shap if importable, else clean native matplotlib equivalents
    used_shap_pkg = False
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X)
        plt.figure(figsize=(12, 8))
        shap.plots.beeswarm(shap_values, max_display=15, show=False)
        plt.title(f"SHAP Feature Attribution: {crop_name.upper()} Yield Model", fontsize=14, fontweight='bold', pad=15)
        plt.tight_layout()
        plt.savefig(output_dir / "shap_beeswarm.png", dpi=300, bbox_inches='tight')
        plt.close()

        plt.figure(figsize=(12, 8))
        shap.plots.bar(shap_values, max_display=15, show=False)
        plt.title(f"Mean Absolute SHAP Feature Importance: {crop_name.upper()} Yield Model", fontsize=14, fontweight='bold', pad=15)
        plt.tight_layout()
        plt.savefig(output_dir / "shap_importance.png", dpi=300, bbox_inches='tight')
        plt.close()
        used_shap_pkg = True
    except Exception as exc:
        print(f"Note: shap plotting skipped ({exc}); generating matplotlib TreeSHAP plots directly.")

        # 1. Horizontal bar plot for Top 15 mean |SHAP|
        top_names = [X.columns[i] for i in top_indices][::-1]
        top_vals = [float(mean_abs_shap[i]) for i in top_indices][::-1]
        plt.figure(figsize=(11, 7))
        plt.barh(top_names, top_vals, color="#1f77b4", edgecolor="none")
        plt.xlabel("Mean |SHAP value| (t/ha)", fontsize=11)
        plt.title(f"Mean Absolute TreeSHAP Feature Importance: {crop_name.upper()}", fontsize=13, fontweight="bold")
        plt.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(output_dir / "shap_importance.png", dpi=300, bbox_inches="tight")
        plt.close()

        # 2. Beeswarm-style scatter plot for Top 15 features
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors

        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(X), size=min(1500, len(X)), replace=False)
        norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
        cmap = plt.get_cmap("coolwarm")

        fig, ax = plt.subplots(figsize=(11, 8))
        for y_pos, feat_idx in enumerate(top_indices[::-1]):
            col_name = X.columns[feat_idx]
            sv = shap_matrix[sample_idx, feat_idx]
            jitter = rng.uniform(-0.25, 0.25, size=len(sample_idx))
            if pd.api.types.is_numeric_dtype(X[col_name]):
                fv = X[col_name].iloc[sample_idx].to_numpy(dtype=float)
                p02, p98 = np.nanpercentile(fv, [2, 98])
                cvals = np.clip((fv - p02) / (p98 - p02 + 1e-9), 0.0, 1.0)
                ax.scatter(
                    sv, np.full_like(sv, y_pos) + jitter,
                    c=cvals, cmap=cmap, norm=norm, s=9, alpha=0.70, edgecolors="none"
                )
            else:
                ax.scatter(
                    sv, np.full_like(sv, y_pos) + jitter,
                    color="#7f8c8d", s=9, alpha=0.55, edgecolors="none",
                    label="Categorical feature" if y_pos == 0 else None
                )
        ax.axvline(0.0, color="#444444", linewidth=0.9, linestyle="--")
        ax.set_yticks(range(len(top_indices)))
        ax.set_yticklabels([X.columns[i] for i in top_indices[::-1]])
        ax.set_xlabel("SHAP value (impact on yield prediction, t/ha)", fontsize=11)
        ax.set_title(f"TreeSHAP Feature Attribution: {crop_name.upper()} (grey = categorical)", fontsize=13, fontweight="bold")
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label("Normalized Numeric Feature Value (2nd–98th pct)")
        fig.tight_layout()
        plt.savefig(output_dir / "shap_beeswarm.png", dpi=300, bbox_inches="tight")
        plt.close()

    ranked_all = [
        {
            "rank": rank + 1,
            "feature": str(X.columns[idx]),
            "mean_abs_shap": float(mean_abs_shap[idx]),
        }
        for rank, idx in enumerate(sorted_indices)
    ]

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / f"shap_feature_importance_{crop_name}.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "crop_profile": crop_name,
                "n_rows": int(len(X)),
                "n_features": int(len(features)),
                "method": "xgboost_pred_contribs_exact_treeshap",
                "shap_pkg_used": used_shap_pkg,
                "top_30_features": ranked_all[:30],
                "all_features_ranked": ranked_all,
            },
            f,
            indent=4,
        )

    print(f"\nSHAP analysis complete! Saved plots to {output_dir}/ and importances to {out_json}")


def main():
    parser = argparse.ArgumentParser(description="Generate SHAP interpretability plots for crop yield models.")
    parser.add_argument(
        "--crop",
        type=str,
        default="kharif_rice",
        choices=list(CROP_PROFILES.keys()),
        help="Crop profile name (default: kharif_rice)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="plots",
        help="Directory to save output plots (default: plots)"
    )
    args = parser.parse_args()
    output_path = pathlib.Path(args.output_dir)
    run_shap_analysis(args.crop, output_path)


if __name__ == "__main__":
    main()
