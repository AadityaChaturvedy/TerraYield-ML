"""
Reproducible Plot Generator for TerraYield-ML.
Reads verified JSON metrics from results/ and canonical datasets from data/processed/
to generate all 18 data-driven figures (19 files) in plots/.
"""
import json
import pathlib
import sys
import warnings

import catboost as cb
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import PathPatch, Polygon
from scipy.stats import gaussian_kde
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import CROP_PROFILES, PROJECT_ROOT, YIELD_THRESHOLDS
from src.data_loader import load_and_preprocess
from src.features import build_feature_list
from src.models import clip_target_by_state, fit_models, get_cv_folds

warnings.filterwarnings("ignore")

PLOTS_DIR = PROJECT_ROOT / "plots"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.9,
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

CROP_DISPLAY = {
    "kharif_rice": "Rice",
    "rabi_wheat": "Wheat",
    "kharif_maize": "Maize",
    "kharif_groundnut": "Groundnut",
    "kharif_soyabean": "Soybean",
    "kharif_cotton": "Cotton",
    "kharif_arhar": "Arhar",
    "rabi_potato": "Potato",
    "rabi_onion": "Onion",
    "rabi_tobacco": "Tobacco",
    "year_sugarcane": "Sugarcane",
    "year_banana": "Banana",
    "year_ginger": "Ginger",
    "year_turmeric": "Turmeric",
    "year_coconut": "Coconut",
}

STATE_CODES = {
    "Andhra Pradesh": "AP",
    "Arunachal Pradesh": "AR",
    "Assam": "AS",
    "Bihar": "BR",
    "Chhattisgarh": "CG",
    "Goa": "GA",
    "Gujarat": "GJ",
    "Haryana": "HR",
    "Himachal Pradesh": "HP",
    "Jammu and Kashmir": "JK",
    "Jharkhand": "JH",
    "Karnataka": "KA",
    "Kerala": "KL",
    "Madhya Pradesh": "MP",
    "Maharashtra": "MH",
    "Manipur": "MN",
    "Meghalaya": "ML",
    "Mizoram": "MZ",
    "Nagaland": "NL",
    "Odisha": "OD",
    "Puducherry": "PY",
    "Punjab": "PB",
    "Rajasthan": "RJ",
    "Sikkim": "SK",
    "Tamil Nadu": "TN",
    "Telangana": "TG",
    "Tripura": "TR",
    "Uttar Pradesh": "UP",
    "Uttarakhand": "UK",
    "West Bengal": "WB",
}


def load_json(filename):
    with open(RESULTS_DIR / filename, "r") as f:
        return json.load(f)


def save_json(filename, payload):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / filename, "w") as f:
        json.dump(payload, f, indent=4)


def load_climate_geometries():
    """Parse district Polygon/MultiPolygon rings and centroids from .geo column."""
    df_geo = pd.read_csv(
        DATA_DIR / "processed" / "district_climate_data_1997_2022.csv",
        usecols=["NAME_1", "NAME_2", ".geo"],
    )
    records = []
    for _, row in df_geo.iterrows():
        geom = json.loads(row[".geo"])
        gtype = geom["type"]
        coords = geom["coordinates"]
        rings = []
        if gtype == "Polygon":
            rings = [np.asarray(coords[0], dtype=float)]
        elif gtype == "MultiPolygon":
            rings = [np.asarray(poly[0], dtype=float) for poly in coords if poly]
        if not rings:
            continue
        # Area-weighted outer ring centroid for clean label/hexbin placement
        best_ring = max(rings, key=len)
        cx = float(np.mean(best_ring[:, 0]))
        cy = float(np.mean(best_ring[:, 1]))
        records.append({
            "state": str(row["NAME_1"]).strip(),
            "district": str(row["NAME_2"]).strip(),
            "rings": rings,
            "cx": cx,
            "cy": cy,
        })
    return records


def _ring_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def load_soi_state_geometries():
    """Load Survey of India 36-state/UT geometries sorted by descending area."""
    gj_path = DATA_DIR / "processed" / "india_states_soi.geojson"
    fc = json.loads(gj_path.read_text())
    states = []
    for feat in fc["features"]:
        props = feat["properties"]
        geom = feat["geometry"]
        gtype = geom["type"]
        coords = geom["coordinates"]
        raw_rings = []
        if gtype == "Polygon":
            raw_rings = [coords[0]]
        elif gtype == "MultiPolygon":
            raw_rings = [poly[0] for poly in coords if poly]
        rings = []
        for ring in raw_rings:
            arr = np.asarray(ring, dtype=float)
            if len(arr) < 3:
                continue
            rings.append((arr, _ring_area(arr)))
        if not rings:
            continue
        states.append({
            "state": str(props["state"]).strip(),
            "area": float(props["area"]),
            "label_x": float(props["label_x"]),
            "label_y": float(props["label_y"]),
            "rings": rings,
        })
    states.sort(key=lambda s: -s["area"])
    return states


def _build_clip_path(soi_states):
    """Build a compound Matplotlib Path from all Survey of India exterior rings."""
    verts, codes = [], []
    for st in soi_states:
        for arr, _ in st["rings"]:
            pts = arr if np.allclose(arr[0], arr[-1]) else np.vstack([arr, arr[0]])
            if len(pts) < 4:
                continue
            verts.append(pts)
            codes.extend([mpath.Path.MOVETO] + [mpath.Path.LINETO] * (len(pts) - 2) + [mpath.Path.CLOSEPOLY])
    return mpath.Path(np.vstack(verts), np.asarray(codes, dtype=np.uint8))


def collect_kharif_rice_cv():
    """Run canonical 3-fold Kharif Rice CV once to harvest val & test predictions."""
    crop_name = "kharif_rice"
    profile = CROP_PROFILES[crop_name]
    target_col = profile["target_col"]
    max_thresh = YIELD_THRESHOLDS[profile["crop_name"]]

    df = load_and_preprocess(
        crop_profile_name=crop_name,
        include_district_feature=True,
        include_extended_months=True,
        include_soil_l1=True,
        include_lag3=True,
    )
    features = build_feature_list(
        df,
        crop_profile_name=crop_name,
        include_district_feature=True,
        include_extended_months=True,
        include_soil_l1=True,
        include_lag3=True,
    )
    X = df[features]
    y = df[target_col]
    unique_years = np.sort(df["Year"].unique())
    folds = get_cv_folds(df, unique_years)
    cat_features = ["State", "District_mapped"]

    val_y, val_xgb, val_lgb, val_cb = [], [], [], []
    test_frames = []

    for fold_idx, (tr_y, va_y, te_y) in enumerate(folds):
        tr_m = df["Year"].isin(tr_y)
        va_m = df["Year"].isin(va_y)
        te_m = df["Year"].isin(te_y)

        X_tr = X[tr_m].copy()
        y_tr = clip_target_by_state(
            df[tr_m], X_tr, y[tr_m].copy(), target_col,
            profile["clipping_quantile"], max_yield_threshold=max_thresh,
        )
        preds = fit_models(
            X_tr, y_tr,
            X[va_m].copy(), y[va_m].copy(),
            X[te_m].copy(), y[te_m].copy(),
            cat_features=cat_features,
            cb_params=profile["cb_params"],
            xgb_params=profile["xgb_params"],
            lgb_params=profile["lgb_params"],
        )
        val_y.append(y[va_m].to_numpy(dtype=float))
        val_xgb.append(preds["xgb"]["val"])
        val_lgb.append(preds["lgb"]["val"])
        val_cb.append(preds["cb"]["val"])

        fdf = df[te_m][["State", "District_mapped", "Year", target_col]].copy()
        fdf["Fold"] = fold_idx + 1
        fdf["p_xgb"] = preds["xgb"]["test"]
        fdf["p_lgb"] = preds["lgb"]["test"]
        fdf["p_cb"] = preds["cb"]["test"]
        fdf["p_ens"] = 0.10 * fdf["p_xgb"] + 0.10 * fdf["p_lgb"] + 0.80 * fdf["p_cb"]
        test_frames.append(fdf)

    return {
        "df": df,
        "target_col": target_col,
        "val_y": np.concatenate(val_y),
        "val_xgb": np.concatenate(val_xgb),
        "val_lgb": np.concatenate(val_lgb),
        "val_cb": np.concatenate(val_cb),
        "test_df": pd.concat(test_frames, axis=0).reset_index(drop=True),
    }


def plot_1_ablation_waterfall():
    data = load_json("ablation_waterfall_kharif_rice.json")
    stages = {s["id"]: s for s in data["stages"]}
    ordered_ids = [
        "stage_0_baseline",
        "stage_1_district",
        "stage_2_ext_months",
        "stage_3_soil_l1",
        "stage_4_interactions",
        "stage_5_yield_trend",
        "stage_6_canonical",
    ]
    labels = [
        "Baseline\n(Jun–Sep)",
        "+ District\nMapping",
        "+ Extended\nMonths",
        "+ Soil L1\n(0–7 cm)",
        "+ Interaction\nFeatures",
        "+ Yield\nTrend",
        "Canonical\n(+Lag3)",
    ]
    r2_vals = [stages[sid]["summary"]["ens"]["avg_r2"] for sid in ordered_ids]

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    bottoms = [0.0]
    heights = [r2_vals[0]]
    colors = ["#2b3d4f"]
    for i in range(1, 6):
        delta = r2_vals[i] - r2_vals[i - 1]
        bottoms.append(min(r2_vals[i - 1], r2_vals[i]))
        heights.append(abs(delta))
        colors.append("#27ae60" if delta >= 0 else "#c0392b")
    # Stage 6 canonical shown as final cumulative bar
    bottoms.append(0.0)
    heights.append(r2_vals[6])
    colors.append("#1f4e78")

    xs = np.arange(len(labels))
    ax.bar(xs, heights, bottom=bottoms, width=0.58, color=colors, edgecolor="#222222", linewidth=0.8, zorder=3)

    # Dashed step connectors across incremental stages 0 -> 5
    for i in range(5):
        ax.plot([xs[i] + 0.29, xs[i + 1] - 0.29], [r2_vals[i], r2_vals[i]], linestyle="--", color="#777777", linewidth=0.9, zorder=2)
    ax.axvline(5.5, color="#888888", linestyle=":", linewidth=1.2, zorder=2)

    ax.text(xs[0], r2_vals[0] + 0.0007, f"{r2_vals[0]:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=10, color="#2b3d4f")
    for i in range(1, 6):
        delta = r2_vals[i] - r2_vals[i - 1]
        if delta >= 0:
            ax.text(xs[i], r2_vals[i] + 0.0006, f"{delta:+.4f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color="#1e8449")
        else:
            ax.text(xs[i], r2_vals[i] - 0.0007, f"{delta:+.4f}", ha="center", va="top", fontweight="bold", fontsize=9.5, color="#c0392b")
    ax.text(xs[6], r2_vals[6] + 0.0007, f"{r2_vals[6]:.4f}\n(+0.0135 vs S0)", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color="#1f4e78")

    ax.set_ylim(0.722, 0.752)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Chronological CV Ensemble R² Score")
    ax.set_title("TerraYield-ML Feature Ablation Waterfall (Kharif Rice)", pad=14)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.axhspan(r2_vals[0], r2_vals[6], color="#eafaf1", alpha=0.35, zorder=1)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ablation_waterfall.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _draw_bezier_ribbon(ax, x0, y0_bot, y0_top, x1, y1_bot, y1_top, color, alpha=0.45):
    Path = mpath.Path
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_bot),
        (xm, y0_bot), (xm, y1_bot), (x1, y1_bot),
        (x1, y1_top),
        (xm, y1_top), (xm, y0_top), (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    patch = mpatches.PathPatch(Path(verts, codes), facecolor=color, edgecolor=color, linewidth=0.6, alpha=alpha)
    ax.add_patch(patch)


def plot_2_boundary_harmonization_sankey():
    df_w = pd.read_csv(DATA_DIR / "processed" / "clean_india_district_conversion_weights.csv")
    khammam = df_w[(df_w["state_name"] == "Telangana") & (df_w["old_district"] == "Khammam")].sort_values("weight_old_to_new", ascending=False)
    adilabad = df_w[(df_w["state_name"] == "Telangana") & (df_w["old_district"] == "Adilabad")].sort_values("weight_old_to_new", ascending=False)

    fig, ax = plt.subplots(figsize=(12.5, 8.2))
    x0, x1, bw = 0.08, 0.92, 0.035
    gap = 0.045

    def render_block(rows_df, parent_label, y_top_limit, block_height, parent_color, child_colors):
        # Left parent rectangle
        y_bot_p = y_top_limit - block_height
        ax.add_patch(mpatches.Rectangle((x0 - bw, y_bot_p), bw, block_height, facecolor=parent_color, edgecolor="#222222", linewidth=0.9))
        ax.text(x0 - bw - 0.025, 0.5 * (y_bot_p + y_top_limit), parent_label, ha="right", va="center", fontsize=11, fontweight="bold", color="#222222")

        n_c = len(rows_df)
        total_child_span = block_height
        usable_span = total_child_span - gap * (n_c - 1)
        cur_p_top = y_top_limit
        cur_c_top = y_top_limit

        for idx, (_, r) in enumerate(rows_df.iterrows()):
            w = float(r["weight_old_to_new"])
            p_h = block_height * w
            c_h = usable_span * w
            p_bot = cur_p_top - p_h
            c_bot = cur_c_top - c_h
            col = child_colors[idx % len(child_colors)]

            ax.add_patch(mpatches.Rectangle((x1, c_bot), bw, c_h, facecolor=col, edgecolor="#222222", linewidth=0.9))
            _draw_bezier_ribbon(ax, x0, p_bot, cur_p_top, x1, c_bot, cur_c_top, col, alpha=0.45)

            ymid_flow = 0.5 * (0.5 * (p_bot + cur_p_top) + 0.5 * (c_bot + cur_c_top))
            ax.text(0.5, ymid_flow, f"{w * 100:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1b2631")

            cname = str(r["new_district"])
            label_str = f"{cname} (Modern)" if cname == str(r["old_district"]) else cname
            ax.text(x1 + bw + 0.025, 0.5 * (c_bot + cur_c_top), label_str, ha="left", va="center", fontsize=10.5, fontweight="bold", color="#222222")

            cur_p_top = p_bot
            cur_c_top = c_bot - gap

    render_block(
        khammam, "Khammam\n(Historical Parent)", 0.94, 0.34,
        "#27ae60", ["#2c3e50", "#5d6d7e", "#85929e"],
    )
    render_block(
        adilabad, "Adilabad\n(Historical Parent)", 0.46, 0.40,
        "#2471a3", ["#1f618d", "#2e86c1", "#5499c7", "#7fb3d5"],
    )

    ax.set_xlim(-0.32, 1.42)
    ax.set_ylim(0.0, 1.02)
    ax.axis("off")
    fig.suptitle(
        "Area-Weighted District Boundary Harmonization (Telangana Case Study)\n"
        "Reallocating post-2016 split districts back to canonical historical parent units",
        fontsize=13, fontweight="bold", y=0.97,
    )
    fig.savefig(PLOTS_DIR / "boundary_harmonization_sankey.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_3_cwsi_3d_surface(df_rice):
    sub = df_rice[df_rice["State"].isin(["Jharkhand", "Chhattisgarh", "Odisha", "Bihar"])].copy()
    sub["Yield_Anom"] = sub["Kharif_Yield"] - sub["Kharif_Yield_Hist_Mean"]
    sub["Moist_Z"] = sub["Precip_Aug_Z"] + sub["Soil_Aug_Z"]
    sub = sub.dropna(subset=["Temp_Aug_Z", "Moist_Z", "CWSI_Aug", "Yield_Anom"])

    t_grid = np.linspace(-4.0, 4.0, 30)
    m_grid = np.linspace(-6.0, 6.0, 30)
    T, M = np.meshgrid(t_grid, m_grid)
    Z = T - M

    fig = plt.figure(figsize=(11.5, 8.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(T, M, Z, cmap="coolwarm", alpha=0.28, vmin=-10, vmax=10, edgecolor="none")
    ax.plot_wireframe(T, M, Z, rstride=5, cstride=5, color="#888888", linewidth=0.4, alpha=0.35)

    pts = sub[
        sub["Temp_Aug_Z"].between(-4.5, 4.5)
        & sub["Moist_Z"].between(-6.5, 6.5)
    ]
    sc = ax.scatter(
        pts["Temp_Aug_Z"], pts["Moist_Z"], pts["CWSI_Aug"],
        c=pts["Yield_Anom"], cmap="RdYlGn", vmin=-0.8, vmax=0.8,
        s=32, edgecolor="#222222", linewidth=0.45, alpha=0.9, depthshade=False,
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.58, pad=0.14)
    cbar.set_label("Yield Anomaly (Yield − Hist. Mean, t/ha)")

    ax.text(2.8, -4.5, 9.5, "Hot & Dry\nDrought Stress", fontsize=9.5, fontweight="bold", color="#922b21",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#922b21", alpha=0.85))
    ax.text(-3.2, 4.5, -8.5, "Cool & Wet\nFavorable Moisture", fontsize=9.5, fontweight="bold", color="#1b4f72",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#1b4f72", alpha=0.85))

    ax.set_xlabel("August Temperature Z-Score", labelpad=10)
    ax.set_ylabel("August Moisture Z (Precip_Z + Soil_Z)", labelpad=10)
    ax.set_zlabel("August CWSI = Temp_Z − (Precip_Z + Soil_Z)", labelpad=8)
    ax.view_init(elev=22, azim=-48)
    fig.suptitle(
        "Crop Water Stress Index (CWSI) Response Surface\n"
        f"Eastern Rainfed Rice Belt (JH, CG, OD, BR; n = {len(pts)} district-years)",
        fontsize=13, fontweight="bold", y=0.96,
    )
    fig.savefig(PLOTS_DIR / "cwsi_3d_response_surface.png", dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_4_cwsi_time_series(df_rice):
    sub = df_rice[(df_rice["State"] == "Karnataka") & (df_rice["District_mapped"] == "Dharwad")].sort_values("Year").copy()
    sub["Yield_Anom"] = sub["Kharif_Yield"] - sub["Kharif_Yield_Hist_Mean"]
    r_val = float(sub["Yield_Anom"].corr(sub["CWSI_Aug"]))

    fig, ax1 = plt.subplots(figsize=(11.5, 6.0))
    ax2 = ax1.twinx()

    l1 = ax1.plot(sub["Year"], sub["Yield_Anom"], "-o", color="#1b4f72", linewidth=2.2, markersize=6, label="Rice Yield Anomaly (t/ha)")
    l2 = ax2.plot(sub["Year"], sub["CWSI_Aug"], "--s", color="#d35400", linewidth=2.0, markersize=5.5, label="August CWSI (Inverted Axis)")

    ax1.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0)
    drought_yrs = sub[sub["CWSI_Aug"] > 2.0]["Year"].tolist()
    for yr in drought_yrs:
        ax1.axvspan(yr - 0.4, yr + 0.4, color="#f5b7b1", alpha=0.35, zorder=0)

    ax1.set_xlabel("Year")
    ax1.set_ylabel("Rice Yield Anomaly (Yield − Hist. Mean, t/ha)", color="#1b4f72")
    ax2.set_ylabel("August Crop Water Stress Index (CWSI, Inverted)", color="#d35400")
    ax1.tick_params(axis="y", labelcolor="#1b4f72")
    ax2.tick_params(axis="y", labelcolor="#d35400")
    ax2.invert_yaxis()
    ax1.set_xticks(range(2000, 2023, 2))
    ax1.grid(True, linestyle="--", alpha=0.4)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    drought_patch = mpatches.Patch(color="#f5b7b1", alpha=0.5, label="Severe Stress (CWSI_Aug > 2.0)")
    ax1.legend(lines + [drought_patch], labels + [drought_patch.get_label()], loc="upper left", frameon=True, framealpha=0.92)

    ax1.text(
        0.98, 0.06, f"Pearson r = {r_val:.3f}\n(2000–2022, n = {len(sub)} yrs)",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef9e7", edgecolor="#b7950b"),
    )
    ax1.set_title("Physical Agronomic Validation: Dharwad, Karnataka (2000–2022)\nRice Yield Anomaly vs. August Crop Water Stress Index (CWSI)", pad=12)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "cwsi_vs_yield_time_series.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_5_ensemble_vs_single(cv_bundle):
    opt_data = load_json("ensemble_weight_optimization.json")
    tc_rice = load_json("train_crop_kharif_rice.json")

    w_opt = opt_data["optimal_weights"]
    wx, wl, wc = w_opt["xgb"], w_opt["lgb"], w_opt["cb"]
    val_opt_r2 = float(w_opt["r2"])
    val_ens_r2 = float(opt_data["default_weights"]["r2"])
    val_cb_r2 = float(opt_data["individual_validation_performance"]["cb"]["r2"])

    tdf = cv_bundle["test_df"]
    y_col = cv_bundle["target_col"]
    p_opt_folds = []
    for _, grp in tdf.groupby("Fold"):
        p_opt = wx * grp["p_xgb"] + wl * grp["p_lgb"] + wc * grp["p_cb"]
        p_opt_folds.append(float(r2_score(grp[y_col], p_opt)))

    test_opt_r2 = float(np.mean(p_opt_folds))
    test_ens_r2 = float(tc_rice["summary"]["ens"]["avg_r2"])
    test_cb_r2 = float(tc_rice["summary"]["cb"]["avg_r2"])

    save_json("ensemble_generalization_check.json", {
        "val_optimal_weights": {"xgb": wx, "lgb": wl, "cb": wc},
        "val_optimal_val_r2": val_opt_r2,
        "val_optimal_test_avg_r2": test_opt_r2,
        "val_optimal_test_fold_r2s": p_opt_folds,
        "robust_ensemble_val_r2": val_ens_r2,
        "robust_ensemble_test_avg_r2": test_ens_r2,
        "catboost_val_r2": val_cb_r2,
        "catboost_test_avg_r2": test_cb_r2,
    })

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    groups = ["Chronological Validation\n(Pooled Folds 2015–2020)", "Out-of-Time Unseen Test\n(3-Fold Mean, 2017–2022)"]
    xs = np.arange(len(groups))
    w = 0.24

    v_opt = [val_opt_r2, test_opt_r2]
    v_ens = [val_ens_r2, test_ens_r2]
    v_cb = [val_cb_r2, test_cb_r2]

    b1 = ax.bar(xs - w, v_opt, width=w, label=f"Val-Optimal Blend ({int(round(wx*100))}/{int(round(wl*100))}/{int(round(wc*100))})", color="#34495e", edgecolor="#222222")
    b2 = ax.bar(xs, v_ens, width=w, label="Robust Ensemble (10/10/80)", color="#1f618d", edgecolor="#222222")
    b3 = ax.bar(xs + w, v_cb, width=w, label="CatBoost Alone (100% CB)", color="#e67e22", edgecolor="#222222")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.0012, f"{h:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_ylim(0.720, 0.765)
    ax.set_xticks(xs)
    ax.set_xticklabels(groups, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("R² Score")
    ax.set_title("Validation vs. Out-of-Time Test Generalization (Kharif Rice)", pad=30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=3, frameon=True, framealpha=0.95, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ensemble_vs_single_generalization.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_6_harmonization_vs_raw():
    tc_rice = load_json("train_crop_kharif_rice.json")
    harm_f = tc_rice["summary"]["ens"]["fold_r2s"]
    harm_avg = tc_rice["summary"]["ens"]["avg_r2"]
    harm_std = tc_rice["summary"]["ens"]["std_r2"]

    profile = CROP_PROFILES["kharif_rice"]
    target_col = profile["target_col"]
    df = pd.read_csv(DATA_DIR / "raw" / "crop_rice_season_year_wide.csv")
    df.replace(-1.0, np.nan, inplace=True)
    df[target_col] = df[target_col].clip(upper=YIELD_THRESHOLDS["rice"])
    df["District_mapped"] = df["District"]
    df = df.sort_values(["State", "District_mapped", "Year"]).reset_index(drop=True)
    df[f"{target_col}_Lag1"] = df.groupby(["State", "District_mapped"])[target_col].shift(1)
    df[f"{target_col}_Lag2"] = df.groupby(["State", "District_mapped"])[target_col].shift(2)
    df[f"{target_col}_Lag3"] = df.groupby(["State", "District_mapped"])[target_col].shift(3)
    df[f"{target_col}_Hist_Mean"] = df.groupby(["State", "District_mapped"])[target_col].transform(lambda s: s.shift(1).expanding().mean())
    df[f"{target_col}_Lag1_Anomaly"] = df[f"{target_col}_Lag1"] - df[f"{target_col}_Hist_Mean"]
    df["Kharif_Area_Lag1"] = df.groupby(["State", "District_mapped"])["Kharif_Area"].shift(1)
    df["Kharif_Production_Lag1"] = df.groupby(["State", "District_mapped"])["Kharif_Production"].shift(1)

    with open(DATA_DIR / "processed" / "district_neighbors.json") as f:
        nbrs = json.load(f)
    df["State_clean"] = df["State"].astype(str).str.lower().str.strip()
    df["District_clean"] = df["District_mapped"].astype(str).str.lower().str.strip()
    state_avg = df.groupby(["State_clean", "Year"])[target_col].mean().to_dict()
    y_dict = df.set_index(["State_clean", "District_clean", "Year"])[target_col].to_dict()
    slags = []
    for _, r in df.iterrows():
        sc, dc, py = r["State_clean"], r["District_clean"], r["Year"] - 1
        ny = [y_dict.get((ns.split("|")[0], ns.split("|")[1], py)) for ns in nbrs.get(f"{sc}|{dc}", []) if "|" in ns]
        ny = [v for v in ny if v is not None and not pd.isna(v)]
        slags.append(np.mean(ny) if ny else state_avg.get((sc, py), r[f"{target_col}_Lag1"]))
    df[f"{target_col}_Spatial_Lag1"] = slags
    df.dropna(subset=[target_col, f"{target_col}_Lag1", f"{target_col}_Lag2", f"{target_col}_Lag3", f"{target_col}_Spatial_Lag1", "Kharif_Area_Lag1", "Kharif_Production_Lag1"], inplace=True)
    df["Post2019"] = (df["Year"] >= 2019).astype(int)
    df["Post2000"] = (df["Year"] >= 2000).astype(int)

    df_clim = pd.read_csv(DATA_DIR / "processed" / "district_climate_data_1997_2022.csv")
    recs = []
    moffs, mlabels = profile["month_offsets"], profile["month_labels"]
    for _, row in df_clim.iterrows():
        for yr in range(1997, 2023):
            off = (yr - 1997) * 12
            rec = {"State": row["NAME_1"], "District_mapped": row["NAME_2"], "Year": yr}
            for m_off, nm in zip(moffs, mlabels):
                m = off + m_off
                rec[f"Precip_{nm}"] = row[f"{m}_Precip_Sum"]
                rec[f"Temp_{nm}"] = row[f"{m}_Temp_Mean"]
                rec[f"Soil_{nm}"] = row[f"{m}_Soil_L2"]
                rec[f"SoilL1_{nm}"] = row[f"{m}_Soil_L1"]
                if m_off in [5, 6, 7, 8]:
                    rec[f"NDVI_{nm}"] = row[f"{m}_NDVI"]
                    rec[f"EVI_{nm}"] = row[f"{m}_EVI"]
            recs.append(rec)
    dfc = pd.DataFrame(recs).sort_values(["State", "District_mapped", "Year"]).reset_index(drop=True)
    mcols = [c for c in dfc.columns if c not in ("State", "District_mapped", "Year")]
    grp = dfc.groupby(["State", "District_mapped"])
    new_c = {}
    for c in mcols:
        hm = grp[c].transform(lambda s: s.shift(1).expanding().mean())
        hs = grp[c].transform(lambda s: s.shift(1).expanding().std()).fillna(1.0).replace(0.0, 1.0)
        anom = dfc[c] - hm
        new_c[f"{c}_Anomaly"] = anom
        new_c[f"{c}_Z"] = anom / (hs + 1e-5)
    for nm in mlabels:
        new_c[f"CWSI_{nm}"] = new_c[f"Temp_{nm}_Z"] - (new_c[f"Precip_{nm}_Z"] + new_c[f"Soil_{nm}_Z"])
    dfc = pd.concat([dfc, pd.DataFrame(new_c)], axis=1)
    df = df.merge(dfc, on=["State", "District_mapped", "Year"], how="left").dropna(subset=mcols + list(new_c.keys()))
    df["State"] = df["State"].astype("category")
    df["District_mapped"] = df["District_mapped"].astype("category")

    feats = build_feature_list(df, "kharif_rice", include_district_feature=True, include_extended_months=True, include_soil_l1=True, include_lag3=True)
    folds = get_cv_folds(df, np.sort(df["Year"].unique()))

    raw_f, raw_rmse = [], []
    for tr_y, va_y, te_y in folds:
        tr, va, te = df["Year"].isin(tr_y), df["Year"].isin(va_y), df["Year"].isin(te_y)
        y_tr = clip_target_by_state(df[tr], df.loc[tr, feats], df.loc[tr, target_col], target_col, 0.99, YIELD_THRESHOLDS["rice"])
        p = fit_models(
            df.loc[tr, feats], y_tr,
            df.loc[va, feats], df.loc[va, target_col],
            df.loc[te, feats], df.loc[te, target_col],
            ["State", "District_mapped"], profile["cb_params"], profile["xgb_params"], profile["lgb_params"],
        )
        pe = 0.10 * p["xgb"]["test"] + 0.10 * p["lgb"]["test"] + 0.80 * p["cb"]["test"]
        raw_f.append(float(r2_score(df.loc[te, target_col], pe)))
        raw_rmse.append(float(np.sqrt(mean_squared_error(df.loc[te, target_col], pe))))

    raw_avg = float(np.mean(raw_f))
    raw_std = float(np.std(raw_f, ddof=1))

    save_json("harmonization_ablation_kharif_rice.json", {
        "harmonized": {
            "n_rows": tc_rice["n_rows"],
            "n_districts": tc_rice["n_districts"],
            "fold_r2s": harm_f,
            "avg_r2": harm_avg,
            "std_r2": harm_std,
            "avg_rmse": tc_rice["summary"]["ens"]["avg_rmse"],
        },
        "raw_unharmonized": {
            "n_rows": int(len(df)),
            "n_districts": int(df["District_mapped"].nunique()),
            "fold_r2s": raw_f,
            "avg_r2": raw_avg,
            "std_r2": raw_std,
            "avg_rmse": float(np.mean(raw_rmse)),
        },
        "delta_avg_r2": float(harm_avg - raw_avg),
    })

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    xs = np.array([1, 2, 3])
    ax.plot(xs, harm_f, "-o", color="#27ae60", linewidth=2.6, markersize=9, label=f"Harmonized Boundaries (n={tc_rice['n_rows']}, Avg R²={harm_avg:.3f} ± {harm_std:.3f})")
    ax.plot(xs, raw_f, "--s", color="#c0392b", linewidth=2.4, markersize=8.5, label=f"Raw Unharmonized Boundaries (n={len(df)}, Avg R²={raw_avg:.3f} ± {raw_std:.3f})")

    for i, x in enumerate(xs):
        h_above = harm_f[i] >= raw_f[i]
        ax.text(x, harm_f[i] + (0.012 if h_above else -0.015), f"{harm_f[i]:.3f}",
                ha="center", va="bottom" if h_above else "top", fontweight="bold", fontsize=10, color="#1e8449")
        r_above = raw_f[i] > harm_f[i]
        ax.text(x, raw_f[i] + (0.012 if r_above else -0.018), f"{raw_f[i]:.3f}",
                ha="center", va="bottom" if r_above else "top", fontweight="bold", fontsize=10, color="#922b21")

    gap_2 = harm_f[1] - raw_f[1]
    ax.annotate("", xy=(2.05, harm_f[1]), xytext=(2.05, raw_f[1]), arrowprops=dict(arrowstyle="<->", color="#7b241c", lw=1.8))
    ax.text(2.10, 0.5 * (harm_f[1] + raw_f[1]), f"Reorganization Shock Gap\nΔR² = {gap_2:+.3f}", fontsize=9.5, fontweight="bold", color="#7b241c", va="center")

    ax.axvspan(1.85, 3.15, color="#fdedec", alpha=0.45, zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Fold 1\n(2017–2018)", "Fold 2\n(2019–2020)", "Fold 3\n(2021–2022)"], fontweight="bold")
    ax.set_ylim(0.54, 0.84)
    ax.set_xlim(0.75, 3.25)
    ax.set_ylabel("Chronological Out-of-Time R² Score")
    ax.set_title("Impact of Administrative Boundary Harmonization\nOut-of-Time CV Trajectory Under District Reorganizations (Kharif Rice)", pad=12)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)
    ax.grid(True, linestyle="--", alpha=0.45)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "harmonization_vs_raw_trajectory.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_7_collinearity_network(df_rice):
    cols = [
        "Kharif_Yield_Lag1", "Kharif_Yield_Lag2", "Kharif_Yield_Lag3",
        "Kharif_Yield_Hist_Mean", "Kharif_Yield_Spatial_Lag1",
        "Temp_Aug_Z", "Precip_Aug_Z", "Soil_Aug_Z", "SoilL1_Aug_Z",
        "CWSI_Aug", "NDVI_Aug", "Year", "Post2019", "Post2000",
    ]
    short = {
        "Kharif_Yield_Lag1": "Yield_Lag1",
        "Kharif_Yield_Lag2": "Yield_Lag2",
        "Kharif_Yield_Lag3": "Yield_Lag3",
        "Kharif_Yield_Hist_Mean": "Yield_Hist_Mean",
        "Kharif_Yield_Spatial_Lag1": "Spatial_Lag1",
        "SoilL1_Aug_Z": "SoilL1_Aug_Z",
    }
    corr = df_rice[cols].corr()
    G = nx.Graph()
    for c in cols:
        G.add_node(short.get(c, c))
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = float(corr.iloc[i, j])
            if abs(r) > 0.65:
                G.add_edge(short.get(cols[i], cols[i]), short.get(cols[j], cols[j]), weight=r)

    pos = nx.circular_layout(G)
    fig, ax = plt.subplots(figsize=(10.5, 9.2))
    edges = list(G.edges(data=True))
    for u, v, d in edges:
        r = d["weight"]
        col = "#c0392b" if r >= 0 else "#2471a3"
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=col, linewidth=1.5 + 3.5 * abs(r), alpha=0.72, zorder=1)

    nx.draw_networkx_nodes(G, pos, node_size=260, node_color="#2c3e50", edgecolors="white", linewidths=1.5, ax=ax)
    for node, (x, y) in pos.items():
        ang = np.arctan2(y, x)
        lx, ly = 1.16 * np.cos(ang), 1.16 * np.sin(ang)
        ha = "left" if np.cos(ang) > 0.15 else ("right" if np.cos(ang) < -0.15 else "center")
        ax.text(lx, ly, node, fontsize=10, fontweight="bold", ha=ha, va="center", color="#1b2631")

    pos_line = plt.Line2D([0], [0], color="#c0392b", lw=3, label="Positive Correlation (r > +0.65)")
    neg_line = plt.Line2D([0], [0], color="#2471a3", lw=3, label="Negative Correlation (r < −0.65)")
    ax.legend(handles=[pos_line, neg_line], loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=True)
    ax.set_xlim(-1.48, 1.48)
    ax.set_ylim(-1.35, 1.35)
    ax.axis("off")
    ax.set_title("Feature Collinearity Network Graph (Kharif Rice, |r| > 0.65)", pad=14)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_collinearity_network.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _feature_group(col_name, target_col, season_prefix):
    if col_name in (f"{target_col}_Lag1", f"{target_col}_Lag2", f"{target_col}_Lag3", f"{target_col}_Lag1_Anomaly"):
        return "Yield Lags"
    if col_name == f"{target_col}_Hist_Mean":
        return "Hist. Mean"
    if col_name == f"{target_col}_Spatial_Lag1":
        return "Spatial Lag"
    if col_name in (f"{season_prefix}_Area_Lag1", f"{season_prefix}_Production_Lag1"):
        return "Area/Prod Lag"
    if col_name in ("State", "District_mapped"):
        return "Location"
    if col_name in ("Year", "Post2019", "Post2000"):
        return "Year / Regime"
    if col_name.startswith("Precip_"):
        return "Precipitation"
    if col_name.startswith("Temp_"):
        return "Temperature"
    if col_name.startswith(("Soil_", "SoilL1_")):
        return "Soil Moisture"
    if col_name.startswith("CWSI_"):
        return "CWSI"
    if col_name.startswith(("NDVI_", "EVI_")):
        return "NDVI / EVI"
    return "Other"


def plot_8_feature_importance_heatmap():
    groups = ["Yield Lags", "Hist. Mean", "Spatial Lag", "Area/Prod Lag", "Location", "Year / Regime", "Precipitation", "Temperature", "Soil Moisture", "CWSI", "NDVI / EVI"]
    ordered_crops = [
        "rabi_wheat", "rabi_onion", "rabi_potato", "rabi_tobacco",
        "kharif_maize", "kharif_rice", "kharif_groundnut", "kharif_soyabean", "kharif_arhar", "kharif_cotton",
        "year_banana", "year_sugarcane", "year_ginger", "year_coconut", "year_turmeric",
    ]
    matrix = np.zeros((len(ordered_crops), len(groups)), dtype=float)
    row_labels = []
    json_out = {}

    for r_idx, cname in enumerate(ordered_crops):
        profile = CROP_PROFILES[cname]
        tcol = profile["target_col"]
        spref = profile["season_prefix"]
        df = load_and_preprocess(cname, include_district_feature=True, include_extended_months=True, include_soil_l1=True, include_lag3=True)
        feats = build_feature_list(df, cname, include_district_feature=True, include_extended_months=True, include_soil_l1=True, include_lag3=True)
        X, y = df[feats], df[tcol]
        y_clip = clip_target_by_state(df, X, y, tcol, profile["clipping_quantile"], max_yield_threshold=YIELD_THRESHOLDS[profile["crop_name"]])
        cbp = {k: v for k, v in profile["cb_params"].items()}
        cbp.update({"bootstrap_type": "Bernoulli", "random_seed": 42, "verbose": 0, "allow_writing_files": False})
        model = cb.CatBoostRegressor(**cbp)
        model.fit(X, y_clip, cat_features=["State", "District_mapped"], verbose=False)
        imps = model.get_feature_importance()
        tot = float(np.sum(imps)) or 1.0
        gdict = {g: 0.0 for g in groups}
        for feat, val in zip(feats, imps):
            g = _feature_group(feat, tcol, spref)
            if g in gdict:
                gdict[g] += 100.0 * float(val) / tot
        for c_idx, g in enumerate(groups):
            matrix[r_idx, c_idx] = gdict[g]
        lbl = f"{CROP_DISPLAY[cname]} ({spref})"
        row_labels.append(lbl)
        json_out[cname] = gdict

    save_json("feature_importance_matrix_15crops.json", json_out)

    fig, ax = plt.subplots(figsize=(13.5, 9.0))
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0, vmax=max(40.0, float(np.max(matrix))))
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups, rotation=32, ha="right", fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontweight="bold")

    for i in range(len(row_labels)):
        for j in range(len(groups)):
            val = matrix[i, j]
            if groups[j] == "NDVI / EVI" and not ordered_crops[i].startswith("kharif_"):
                txt = "—"
                tcol_txt = "#777777"
            else:
                txt = f"{val:.1f}%"
                tcol_txt = "white" if val > 22.0 else "#111111"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tcol_txt)

    ax.axhline(3.5, color="white", linewidth=2.0)
    ax.axhline(9.5, color="white", linewidth=2.0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("Grouped CatBoost Feature Importance Share (%)")
    ax.set_title("Multi-Crop Feature Importance Matrix (CatBoost, Normalized Share Across All 15 Crops)", pad=14)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_importance_heatmap_matrix.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_9_taylor_diagram(cv_bundle):
    tdf = cv_bundle["test_df"]
    obs = tdf[cv_bundle["target_col"]].to_numpy(dtype=float)
    std_obs = float(np.std(obs, ddof=1))

    models = [
        ("CatBoost", tdf["p_cb"].to_numpy(dtype=float), "#e67e22", "o", 10),
        ("LightGBM", tdf["p_lgb"].to_numpy(dtype=float), "#2471a3", "s", 9),
        ("XGBoost", tdf["p_xgb"].to_numpy(dtype=float), "#27ae60", "^", 10),
        ("Robust Ensemble", tdf["p_ens"].to_numpy(dtype=float), "#8e44ad", "D", 9.5),
    ]

    fig = plt.figure(figsize=(8.8, 8.2))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    ax.set_rlim(0, 1.35)

    r_ticks = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    ax.set_yticks(r_ticks)
    ax.set_yticklabels([f"{x:.1f}" for x in r_ticks], fontsize=9)
    ax.set_rlabel_position(135)

    corrs = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
    ax.set_thetagrids([np.degrees(np.arccos(c)) for c in corrs], [f"{c}" for c in corrs], fontsize=9.5, fontweight="bold")

    # Centered RMSD arcs around reference (r=1.0, theta=0)
    rs, ts = np.meshgrid(np.linspace(0.01, 1.35, 220), np.linspace(0, np.pi / 2, 220))
    rmsd = np.sqrt(np.maximum(0.0, 1.0 + rs**2 - 2.0 * rs * np.cos(ts)))
    cs = ax.contour(ts, rs, rmsd, levels=[0.2, 0.4, 0.6, 0.8], colors="#777777", linestyles="--", linewidths=0.9)
    ax.clabel(cs, inline=True, fmt="%.1f", fontsize=8.5)

    # Reference point
    ax.plot(0.0, 1.0, "*", color="#c0392b", markersize=15, zorder=5, label="Observations (Ref: r=1.00, σ=1.00)")

    for name, pred, col, marker, msize in models:
        r_corr = float(np.corrcoef(obs, pred)[0, 1])
        std_norm = float(np.std(pred, ddof=1) / std_obs)
        theta = float(np.arccos(np.clip(r_corr, -1.0, 1.0)))
        ax.plot(theta, std_norm, marker=marker, color=col, markersize=msize, markeredgecolor="white", markeredgewidth=0.8, zorder=6,
                label=f"{name} (r={r_corr:.3f}, σ_norm={std_norm:.3f})")

    ax.text(np.radians(48), 1.50, "Correlation Coefficient", rotation=-42, ha="center", va="center", fontweight="bold", fontsize=11)
    ax.text(0.5, -0.09, "Standard Deviation (Normalized)", transform=ax.transAxes, ha="center", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(0.90, 0.98), frameon=True, framealpha=0.95, fontsize=9)
    ax.set_title("Taylor Diagram for Kharif Rice Model Benchmarking\nPooled Out-of-Time Test Predictions (n = 2,521)", pad=22)
    fig.savefig(PLOTS_DIR / "model_taylor_diagram.png", dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_10_and_11_multi_crop():
    all_crops = load_json("all_crops_cv_results.json")
    season_order = ["Kharif", "Rabi", "Year"]
    season_colors = {"Kharif": "#27ae60", "Rabi": "#d35400", "Year": "#2471a3"}
    season_labels = {"Kharif": "Kharif (Monsoon)", "Rabi": "Rabi (Winter)", "Year": "Whole-Year / Perennial"}

    # 10. Forest plot
    rows = []
    for s in season_order:
        grp = [
            (k, CROP_DISPLAY[k], v["summary"]["ens"]["avg_r2"], v["summary"]["ens"]["std_r2"], s)
            for k, v in all_crops.items() if v["season"] == s
        ]
        grp.sort(key=lambda x: x[2])
        rows.extend(grp)

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    ys = np.arange(len(rows))
    for i, (_, name, r2, sd, s) in enumerate(rows):
        col = season_colors[s]
        ax.errorbar(r2, i, xerr=sd, fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.5, markersize=8, zorder=4)
        ax.text(min(r2 + sd + 0.015, 0.99), i, f"{r2:.3f}", va="center", ha="left", fontweight="bold", fontsize=9.5, color="#1b2631")

    ax.axhline(5.5, color="#dddddd", linestyle="-", linewidth=1.0)
    ax.axhline(9.5, color="#dddddd", linestyle="-", linewidth=1.0)
    ax.axvline(0.50, color="#aaaaaa", linestyle="--", linewidth=0.9)
    ax.axvline(0.75, color="#aaaaaa", linestyle="--", linewidth=0.9)

    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in rows], fontweight="bold", fontsize=10.5)
    ax.set_xlim(-0.08, 1.07)
    ax.set_xlabel("Chronological Out-of-Time Ensemble R² (± Sample SD)")
    ax.set_title("TerraYield-ML Generalization Across 15 Crop Profiles\nGrouped by Cropping Season (Out-of-Time 3-Fold Mean ± SD)", pad=28)

    handles = [mpatches.Patch(color=season_colors[s], label=season_labels[s]) for s in season_order]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.055), ncol=3, frameon=True, fontsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "multi_crop_performance_forest.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    # 11. Polar radial predictability chart
    radar_rows = []
    for s in season_order:
        grp = [
            (CROP_DISPLAY[k], max(0.0, v["summary"]["ens"]["avg_r2"]), s)
            for k, v in all_crops.items() if v["season"] == s
        ]
        grp.sort(key=lambda x: -x[1])
        radar_rows.extend(grp)

    n = len(radar_rows)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    width = 2 * np.pi / n * 0.78

    fig = plt.figure(figsize=(9.5, 9.2))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=9, fontweight="bold", color="#333333")
    ax.set_rlabel_position(132)

    for ang, (name, val, s) in zip(angles, radar_rows):
        ax.bar(ang, val, width=width, color=season_colors[s], edgecolor="#222222", linewidth=0.9, alpha=0.88)
        ax.text(ang, 1.09, f"{name}\n({val:.2f})", ha="center", va="center", fontsize=9, fontweight="bold", color="#1b2631")

    ax.set_xticks(angles)
    ax.set_xticklabels([])
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.22, 1.05), frameon=True, fontsize=9.5)
    fig.suptitle("Agricultural Predictability Footprint (15 Crops)\nChronological Out-of-Time Ensemble R²", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(PLOTS_DIR / "multi_crop_radial_predictability.png", dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_12_phenological_ridgeline():
    df_clim = pd.read_csv(DATA_DIR / "processed" / "district_climate_data_1997_2022.csv")
    jh = df_clim[df_clim["NAME_1"] == "Jharkhand"].copy()

    months = [(4, "May", "May: Fallow / Land Prep", "#f5b041"),
              (5, "June", "June: Sowing / Nursery", "#eb984e"),
              (6, "July", "July: Early Vegetative", "#48c9b0"),
              (7, "August", "August: Vegetative Peak", "#2e86c1"),
              (8, "September", "September: Grain-Filling", "#27ae60"),
              (9, "October", "October: Pre-Harvest", "#a04000")]

    recs = []
    for _, row in jh.iterrows():
        for yr in range(1997, 2023):
            off = (yr - 1997) * 12
            rec = {"District": row["NAME_2"], "Year": yr}
            for m_off, m_name, _, _ in months:
                m = off + m_off
                rec[f"Precip_{m_name}"] = row[f"{m}_Precip_Sum"]
                rec[f"Temp_{m_name}"] = row[f"{m}_Temp_Mean"]
                rec[f"Soil_{m_name}"] = row[f"{m}_Soil_L2"]
            recs.append(rec)
    dfj = pd.DataFrame(recs).sort_values(["District", "Year"]).reset_index(drop=True)
    grp = dfj.groupby("District")

    cwsi_by_month = {}
    for _, m_name, _, _ in months:
        z_map = {}
        for var in ("Precip", "Temp", "Soil"):
            col = f"{var}_{m_name}"
            hm = grp[col].transform(lambda s: s.shift(1).expanding().mean())
            hs = grp[col].transform(lambda s: s.shift(1).expanding().std()).fillna(1.0).replace(0.0, 1.0)
            z_map[var] = (dfj[col] - hm) / (hs + 1e-5)
        cwsi = (z_map["Temp"] - (z_map["Precip"] + z_map["Soil"])).dropna()
        cwsi = cwsi[cwsi.between(-6.0, 6.0)].to_numpy(dtype=float)
        cwsi_by_month[m_name] = cwsi

    fig, ax = plt.subplots(figsize=(10.5, 7.6))
    x_grid = np.linspace(-6.0, 6.0, 400)
    y_ticks = []
    y_labels = []

    for idx, (_, m_name, stage_lbl, col) in enumerate(months):
        baseline = (len(months) - 1 - idx) * 1.1
        vals = cwsi_by_month[m_name]
        kde = gaussian_kde(vals)
        dens = kde(x_grid)
        dens_scaled = dens / np.max(dens) * 0.90
        ax.fill_between(x_grid, baseline, baseline + dens_scaled, color=col, alpha=0.68, zorder=idx + 1)
        ax.plot(x_grid, baseline + dens_scaled, color=col, linewidth=1.6, zorder=idx + 1)
        ax.axhline(baseline, color="#cccccc", linewidth=0.7, zorder=0)
        ax.text(-5.8, baseline + 0.08, stage_lbl, fontsize=9.5, fontweight="bold", color="#1b2631", zorder=10)
        y_ticks.append(baseline)
        y_labels.append(m_name)

    ax.axvline(0.0, color="#555555", linestyle=":", linewidth=0.9, zorder=0)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontweight="bold")
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-0.15, (len(months) - 1) * 1.1 + 1.15)
    ax.set_xlabel("Crop Water Stress Index (CWSI)")
    ax.set_title(
        "Ridgeline Plot of Monthly CWSI Progression (Jharkhand, 1998–2022)\n"
        "Causal Z-score anomalies across 24 districts aligned with Kharif rice phenology",
        pad=14,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phenological_stress_ridgeline.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_13_predicted_vs_actual(cv_bundle):
    tdf = cv_bundle["test_df"]
    tc_rice = load_json("train_crop_kharif_rice.json")
    y_true = tdf[cv_bundle["target_col"]].to_numpy(dtype=float)
    y_pred = tdf["p_ens"].to_numpy(dtype=float)

    pooled_r2 = float(r2_score(y_true, y_pred))
    pooled_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    pooled_mae = float(mean_absolute_error(y_true, y_pred))
    cv_r2 = float(tc_rice["summary"]["ens"]["avg_r2"])
    cv_sd = float(tc_rice["summary"]["ens"]["std_r2"])

    fig, ax = plt.subplots(figsize=(8.2, 8.0))
    ax.scatter(y_true, y_pred, s=26, color="#3b6e91", alpha=0.62, edgecolor="white", linewidth=0.4, label=f"Out-of-Time Test Points (n = {len(y_true)})")
    lim = float(max(y_true.max(), y_pred.max()) * 1.05)
    ax.plot([0, lim], [0, lim], "--", color="#e74c3c", linewidth=2.0, label="1:1 Reference Line")

    stats_txt = (
        f"CV Avg R² = {cv_r2:.3f} ± {cv_sd:.3f}\n"
        f"Pooled R² = {pooled_r2:.3f}\n"
        f"RMSE = {pooled_rmse:.3f} t/ha\n"
        f"MAE  = {pooled_mae:.3f} t/ha"
    )
    ax.text(
        0.04, 0.96, stats_txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=10.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fdedec", edgecolor="#444444"),
    )
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Actual Kharif Rice Yield (t/ha)")
    ax.set_ylabel("Predicted Kharif Rice Yield (t/ha)")
    ax.set_title("Predicted vs. Actual Kharif Rice Yield\n(Canonical Robust Ensemble, Out-of-Time CV 2017–2022)", pad=12)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "predicted_vs_actual_scatter.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_14_residuals_over_time(cv_bundle):
    tdf = cv_bundle["test_df"].copy()
    tdf["Residual"] = tdf[cv_bundle["target_col"]] - tdf["p_ens"]
    years = sorted(tdf["Year"].unique())
    box_data = [tdf[tdf["Year"] == yr]["Residual"].to_numpy(dtype=float) for yr in years]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    bp = ax.boxplot(box_data, labels=[str(int(y)) for y in years], patch_artist=True, widths=0.52,
                    medianprops=dict(color="#111111", linewidth=2.0),
                    flierprops=dict(marker="o", markersize=4, markerfacecolor="none", markeredgecolor="#666666", alpha=0.6))
    for i, patch in enumerate(bp["boxes"]):
        if years[i] == 2022:
            patch.set_facecolor("#f5b7b1")
            patch.set_edgecolor("#922b21")
        else:
            patch.set_facecolor("#aed6f1")
            patch.set_edgecolor("#1b4f72")
        patch.set_linewidth(1.2)

    ax.axhline(0.0, color="#c0392b", linestyle="--", linewidth=1.3, label="Zero-Error Baseline")
    rmse_2022 = float(np.sqrt(np.mean(box_data[-1] ** 2)))
    ax.text(len(years), float(np.percentile(box_data[-1], 95)) + 0.35, f"2022 Drought\nRMSE = {rmse_2022:.3f}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#922b21",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fdedec", edgecolor="#922b21"))

    ax.set_xlabel("Out-of-Time Test Year")
    ax.set_ylabel("Yield Residual (Actual − Predicted, t/ha)")
    ax.set_title("Temporal Distribution of Kharif Rice Prediction Residuals (2017–2022)\nCanonical Robust Ensemble Across Chronological Test Folds", pad=12)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "residuals_distribution_over_time.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _add_soi_borders(ax, soi_states, edgecolors="#1a1a1a", lw_major=1.15, lw_island=0.6, alpha=1.0, zorder=3):
    major_patches, island_patches = [], []
    for st in soi_states:
        for arr, area in st["rings"]:
            poly = Polygon(arr, closed=True)
            if area >= 0.03:
                major_patches.append(poly)
            else:
                island_patches.append(poly)
    if island_patches:
        ax.add_collection(PatchCollection(
            island_patches, facecolors="none", edgecolors=edgecolors,
            linewidths=lw_island, joinstyle="round", alpha=alpha, zorder=zorder,
        ))
    if major_patches:
        ax.add_collection(PatchCollection(
            major_patches, facecolors="none", edgecolors=edgecolors,
            linewidths=lw_major, joinstyle="round", alpha=alpha, zorder=zorder,
        ))


def plot_15_small_multiples_spatial_residuals(cv_bundle, geoms, soi_states):
    tdf = cv_bundle["test_df"].copy()
    tdf["Residual"] = tdf[cv_bundle["target_col"]] - tdf["p_ens"]
    err_json = load_json("error_analysis_kharif_rice.json")
    yr_rmse = {int(r["Year"]): float(r["RMSE"]) for r in err_json["by_year"]}

    panels = [(2018, "2018 (Favorable Monsoon)"), (2020, "2020 (Pandemic / Mixed)"), (2022, "2022 (Eastern Drought / Heat)")]
    norm = mcolors.Normalize(vmin=-1.5, vmax=1.5)
    cmap = plt.get_cmap("RdBu_r")
    clip_path = _build_clip_path(soi_states)
    bg_patches = [Polygon(arr, closed=True) for st in soi_states for arr, _ in st["rings"]]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2))
    for ax, (yr, subtitle) in zip(axes, panels):
        yr_map = {
            (str(r["State"]).strip(), str(r["District_mapped"]).strip()): float(r["Residual"])
            for _, r in tdf[tdf["Year"] == yr].iterrows()
        }
        ax.add_collection(PatchCollection(
            bg_patches, facecolors="#eeeeee", edgecolors="none", zorder=1,
        ))

        patches, facecolors = [], []
        for g in geoms:
            val = yr_map.get((g["state"], g["district"]))
            if val is None:
                continue
            fc = cmap(norm(val))
            for ring in g["rings"]:
                patches.append(Polygon(ring, closed=True))
                facecolors.append(fc)
        if patches:
            pc = PatchCollection(patches, facecolors=facecolors, edgecolors="#cccccc", linewidths=0.15, zorder=2)
            ax.add_collection(pc)
            pc.set_clip_path(PathPatch(clip_path, transform=ax.transData))

        _add_soi_borders(ax, soi_states, edgecolors="#222222", lw_major=0.55, lw_island=0.3, zorder=3)
        ax.set_xlim(67.2, 98.5)
        ax.set_ylim(6.2, 37.8)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{subtitle}\nRMSE = {yr_rmse[yr]:.3f} t/ha", fontsize=11, fontweight="bold")

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.05, pad=0.04, aspect=45)
    cbar.set_label("Yield Prediction Residual (Actual − Predicted, t/ha)")
    fig.suptitle("Spatio-Temporal Error Distribution Maps (Canonical Kharif Rice Robust Ensemble)", fontsize=14, fontweight="bold", y=0.98)
    fig.savefig(PLOTS_DIR / "small_multiples_spatial_residuals.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_16_spatial_hexbin(cv_bundle, geoms, soi_states):
    tdf = cv_bundle["test_df"].copy()
    y_col = cv_bundle["target_col"]
    var_y = float(np.var(tdf[y_col]))
    tdf["Skill"] = np.clip(1.0 - ((tdf[y_col] - tdf["p_ens"]) ** 2) / var_y, 0.0, 1.0)

    coord_lookup = {(g["state"], g["district"]): (g["cx"], g["cy"]) for g in geoms}
    xs, ys, cs = [], [], []
    for _, r in tdf.iterrows():
        xy = coord_lookup.get((str(r["State"]).strip(), str(r["District_mapped"]).strip()))
        if xy:
            xs.append(xy[0])
            ys.append(xy[1])
            cs.append(float(r["Skill"]))

    fig, ax = plt.subplots(figsize=(9.5, 9.2))
    bg_patches = [Polygon(arr, closed=True) for st in soi_states for arr, _ in st["rings"]]
    ax.add_collection(PatchCollection(bg_patches, facecolors="#f2f3f4", edgecolors="none", zorder=1))
    _add_soi_borders(ax, soi_states, edgecolors="#444444", lw_major=0.7, lw_island=0.35, zorder=1.5)

    hb = ax.hexbin(xs, ys, C=cs, reduce_C_function=np.mean, gridsize=18, cmap="viridis", vmin=0.35, vmax=0.95, mincnt=1, edgecolors="#222222", linewidths=0.3, zorder=2)
    _add_soi_borders(ax, soi_states, edgecolors="#222222", lw_major=0.55, lw_island=0.3, alpha=0.55, zorder=3)
    cbar = fig.colorbar(hb, ax=ax, shrink=0.65, pad=0.03)
    cbar.set_label("Local Out-of-Time Skill  1 − (y − ŷ)² / Var(y)")

    ax.annotate("Indo-Gangetic & NW Irrigated Belt\n(Haryana R² = 0.74, Uttarakhand R² = 0.88)", xy=(77.2, 29.8), xytext=(81.2, 34.0),
                fontsize=8.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#666666", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#222222"), zorder=5)
    ax.annotate("Central / Western Belt\n(Maharashtra R² = 0.63, Gujarat R² = 0.69)", xy=(75.8, 20.0), xytext=(67.3, 14.5),
                fontsize=8.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#666666", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#222222"), zorder=5)
    ax.annotate("Eastern Monsoon Belt\n(Jharkhand 2022 drought shock)", xy=(85.5, 23.5), xytext=(86.2, 18.2),
                fontsize=8.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#666666", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#222222"), zorder=5)

    ax.set_xlim(67.2, 98.5)
    ax.set_ylim(6.2, 37.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Spatial Distribution of Out-of-Time Kharif Rice Predictive Skill\nHexagonal Aggregation Across Test Observations (2017–2022)", pad=12)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "spatial_accuracy_hexbin.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_17_state_choropleth(soi_states):
    err_json = load_json("error_analysis_kharif_rice.json")
    state_r2 = {r["State"].upper(): float(r["R2"]) for r in err_json["by_state"]}
    state_orig = {r["State"].upper(): r["State"] for r in err_json["by_state"]}
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    cmap = plt.get_cmap("RdYlGn")

    fig, ax = plt.subplots(figsize=(10.2, 11.2))
    patches, facecolors = [], []
    label_anchors = {}
    for st in soi_states:
        st_upper = st["state"].upper()
        r2 = state_r2.get(st_upper)
        fc = cmap(norm(np.clip(r2, 0.0, 1.0))) if r2 is not None else "#dcdcdc"
        for arr, _ in st["rings"]:
            patches.append(Polygon(arr, closed=True))
            facecolors.append(fc)
        label_anchors[st_upper] = (st["label_x"], st["label_y"])

    ax.add_collection(PatchCollection(patches, facecolors=facecolors, edgecolors="none", zorder=2))
    _add_soi_borders(ax, soi_states, edgecolors="#1a1a1a", lw_major=1.15, lw_island=0.6, zorder=3)

    direct_nudges = {
        "PUNJAB": (-0.4, 0.0),
        "HARYANA": (-0.3, -0.2),
    }
    callout_positions = {
        "UTTARAKHAND": (80.8, 30.8),
        "GOA": (71.9, 15.2),
        "PUDUCHERRY": (82.1, 11.4),
        "SIKKIM": (87.0, 29.0),
        "NAGALAND": (96.8, 26.2),
        "MANIPUR": (96.5, 24.4),
        "MIZORAM": (93.5, 21.4),
        "TRIPURA": (90.1, 22.1),
    }

    for st_upper, r2 in state_r2.items():
        anchor = label_anchors.get(st_upper)
        if not anchor:
            continue
        ax_x, ax_y = anchor
        orig_name = state_orig[st_upper]
        code = STATE_CODES.get(orig_name, orig_name[:2].upper())
        r2_str = f"{r2:.2f}" if r2 > -10 else f"{r2:.0f}"
        label_txt = f"{code}\n{r2_str}"
        bbox_kw = dict(boxstyle="round,pad=0.2", fc="white", ec="#555555", alpha=0.90)

        if st_upper in callout_positions:
            tx, ty = callout_positions[st_upper]
            ax.annotate(
                label_txt,
                xy=(ax_x, ax_y),
                xytext=(tx, ty),
                ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111",
                bbox=bbox_kw,
                arrowprops=dict(arrowstyle="-", color="#333333", lw=0.8),
                zorder=5,
            )
        else:
            dx, dy = direct_nudges.get(st_upper, (0.0, 0.0))
            ax.text(
                ax_x + dx, ax_y + dy, label_txt,
                ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111",
                bbox=bbox_kw,
                zorder=5,
            )

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, shrink=0.72)
    cbar.set_label("State-Level Out-of-Time Ensemble R² (grey = not evaluated / n < 10)")

    ax.set_xlim(67.2, 98.8)
    ax.set_ylim(6.2, 37.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("State-Level Kharif Rice Out-of-Time Prediction Accuracy\n(Canonical Robust Ensemble, 2017–2022 Test Folds)", pad=12)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "state_level_choropleth.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    fig.savefig(PLOTS_DIR / "state_level_choropleth.pdf", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_18_variance_partitioning_donut():
    ablation = load_json("ablation_waterfall_kharif_rice.json")
    stages = {s["id"]: s for s in ablation["stages"]}
    r2_clim = float(stages["stage_8_no_yield_lag_canonical"]["summary"]["ens"]["avg_r2"])
    r2_full = float(stages["stage_6_canonical"]["summary"]["ens"]["avg_r2"])

    clim_pct = r2_clim * 100.0
    lag_pct = (r2_full - r2_clim) * 100.0
    unexp_pct = (1.0 - r2_full) * 100.0

    fig, ax = plt.subplots(figsize=(8.6, 8.2))
    sizes = [clim_pct, lag_pct, unexp_pct]
    colors = ["#2980b9", "#e67e22", "#bdc3c7"]
    labels = [
        f"Climate & Earth Observation\n(No-Lag Canonical: {clim_pct:.1f}%)",
        f"Historical Yield Memory\n(Autoregressive Lags: {lag_pct:.1f}%)",
        f"Unexplained Variance\n({unexp_pct:.1f}%)",
    ]

    wedges, _, autotexts = ax.pie(
        sizes,
        colors=colors,
        explode=(0.03, 0.03, 0.03),
        autopct="%1.1f%%",
        pctdistance=0.77,
        startangle=145,
        wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2),
        textprops=dict(fontsize=11.5, fontweight="bold", color="#111111"),
    )
    ax.legend(wedges, labels, loc="center", frameon=False, fontsize=9.5, title="Variance Partitioning", title_fontsize=10.5)
    fig.suptitle(
        "Variance Partitioning: Climate/EO Signal vs. Yield Memory\n"
        f"(Canonical Kharif Rice Model: Full R² = {r2_full:.4f}, Climate-Only R² = {r2_clim:.4f})",
        fontsize=12.5, fontweight="bold", y=0.96,
    )
    fig.savefig(PLOTS_DIR / "variance_partitioning_donut.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def main():
    spatial_only = "--spatial-only" in sys.argv[1:]
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Survey of India 36-state/UT GeoJSON geometries...")
    soi_states = load_soi_state_geometries()
    print("Loading climate GeoJSON geometries...")
    geoms = load_climate_geometries()
    print("Collecting canonical Kharif Rice 3-fold CV predictions...")
    cv_bundle = collect_kharif_rice_cv()

    if spatial_only:
        steps = [
            ("15. small_multiples_spatial_residuals.png", lambda: plot_15_small_multiples_spatial_residuals(cv_bundle, geoms, soi_states)),
            ("16. spatial_accuracy_hexbin.png", lambda: plot_16_spatial_hexbin(cv_bundle, geoms, soi_states)),
            ("17. state_level_choropleth.png/.pdf", lambda: plot_17_state_choropleth(soi_states)),
        ]
    else:
        steps = [
            ("1. ablation_waterfall.png", lambda: plot_1_ablation_waterfall()),
            ("2. boundary_harmonization_sankey.png", lambda: plot_2_boundary_harmonization_sankey()),
            ("3. cwsi_3d_response_surface.png", lambda: plot_3_cwsi_3d_surface(cv_bundle["df"])),
            ("4. cwsi_vs_yield_time_series.png", lambda: plot_4_cwsi_time_series(cv_bundle["df"])),
            ("5. ensemble_vs_single_generalization.png", lambda: plot_5_ensemble_vs_single(cv_bundle)),
            ("6. harmonization_vs_raw_trajectory.png", lambda: plot_6_harmonization_vs_raw()),
            ("7. feature_collinearity_network.png", lambda: plot_7_collinearity_network(cv_bundle["df"])),
            ("8. feature_importance_heatmap_matrix.png", lambda: plot_8_feature_importance_heatmap()),
            ("9. model_taylor_diagram.png", lambda: plot_9_taylor_diagram(cv_bundle)),
            ("10-11. multi_crop_performance_forest & radial", lambda: plot_10_and_11_multi_crop()),
            ("12. phenological_stress_ridgeline.png", lambda: plot_12_phenological_ridgeline()),
            ("13. predicted_vs_actual_scatter.png", lambda: plot_13_predicted_vs_actual(cv_bundle)),
            ("14. residuals_distribution_over_time.png", lambda: plot_14_residuals_over_time(cv_bundle)),
            ("15. small_multiples_spatial_residuals.png", lambda: plot_15_small_multiples_spatial_residuals(cv_bundle, geoms, soi_states)),
            ("16. spatial_accuracy_hexbin.png", lambda: plot_16_spatial_hexbin(cv_bundle, geoms, soi_states)),
            ("17. state_level_choropleth.png/.pdf", lambda: plot_17_state_choropleth(soi_states)),
            ("18. variance_partitioning_donut.png", lambda: plot_18_variance_partitioning_donut()),
        ]
    for label, fn in steps:
        print(f"Generating {label}...")
        fn()
    print(f"\nRegenerated {len(steps)} {'spatial' if spatial_only else 'all'} plot step(s) cleanly!")


if __name__ == "__main__":
    main()
