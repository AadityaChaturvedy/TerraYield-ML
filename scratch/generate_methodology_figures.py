"""
Generate publication-quality Methodology figures for TerraYield (Section 3):
  - Fig. 2: Anti-Leakage Out-of-Time Chronological CV vs. Conventional Random 5-Fold CV
  - Fig. 3: New-to-Old Area-Weighted Boundary Harmonization & Adjacency Graph (Tirupati, AP)

Outputs 300-DPI PNG and vector PDF files into TerraYield-ML/plots/.
"""
import json
import os
import pathlib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GEO_OLD = pathlib.Path(os.environ.get("TERRA_OLD_GEOJSON", REPO_ROOT / "data" / "raw" / "india_district_administered.geojson"))
GEO_NEW = pathlib.Path(os.environ.get("TERRA_NEW_GEOJSON", REPO_ROOT / "data" / "raw" / "INDIA_DISTRICTS_datta07.geojson"))
NEIGHBORS_JSON = REPO_ROOT / "data" / "processed" / "district_neighbors.json"
WEIGHTS_CSV = REPO_ROOT / "data" / "processed" / "clean_india_district_conversion_weights.csv"
PLOTS_DIR = REPO_ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Consistent Elsevier / COMPAG publication typography
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe muted academic palette
C_BURNIN = "#D8DEE6"
C_BURNIN_EDGE = "#9AA5B4"
C_TRAIN = "#2B5C8F"
C_VAL = "#E69F00"
C_TEST = "#1B8A6B"
C_RAND_TEST = "#D55E00"
C_RAND_TRAIN = "#5B84B1"
C_LEAK = "#B81D24"
C_TEXT = "#1F2933"
C_MUTED = "#52606D"


def make_cv_figure():
    fig = plt.figure(figsize=(11.8, 6.4), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.25], hspace=0.46)

    years = np.arange(1997, 2023)  # 26 years
    x_min, x_max = 1996.45, 2022.55

    # =========================================================================
    # PANEL (a): Conventional Random 5-Fold CV (showing dual leakage)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0])
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(-0.65, 4.45)

    districts = ["District $d_4$", "District $d_3$", "District $d_2$", "District $d_1$"]
    rng = np.random.default_rng(7)
    # Construct deterministic illustrative random-split mask (~20% test) with explicit leakage examples
    is_test = rng.random((4, len(years))) < 0.22
    # Clear burn-in columns (1997-1999)
    is_test[:, :3] = False
    # Pin clean illustrative leakage cells:
    # 1) Same district d1 (row 3): 2020 = Test, 2022 = Train (backward temporal leakage)
    is_test[3, 2020 - 1997] = True
    is_test[3, 2022 - 1997] = False
    # 2) Adjacent districts d2 (row 2) & d3 (row 1) in 2012: d2=Test, d3=Train (same-year neighbor leakage)
    is_test[2, 2012 - 1997] = True
    is_test[1, 2012 - 1997] = False

    cell_h = 0.66
    cell_w = 0.82
    for r in range(4):
        for c, yr in enumerate(years):
            if yr < 2000:
                fc, ec, alpha = C_BURNIN, C_BURNIN_EDGE, 0.85
            elif is_test[r, c]:
                fc, ec, alpha = C_RAND_TEST, "#8F3D00", 0.92
            else:
                fc, ec, alpha = C_RAND_TRAIN, "#385A7C", 0.85
            rect = FancyBboxPatch(
                (yr - cell_w / 2, r - cell_h / 2),
                cell_w, cell_h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc, edgecolor=ec, linewidth=0.7, alpha=alpha, zorder=2
            )
            ax1.add_patch(rect)

    # Vertical dashed divider between burn-in (1997-1999) and modeled era (2000-2022)
    ax1.axvline(1999.5, color="#6B7280", linestyle="--", linewidth=1.0, zorder=3)

    # Leakage Arrow 1: Backward Temporal Leakage (d1: 2022 Train -> 2020 Test)
    arr_temp = FancyArrowPatch(
        (2022.0, 3 + cell_h / 2 + 0.04),
        (2020.0, 3 + cell_h / 2 + 0.04),
        connectionstyle="arc3,rad=0.45",
        arrowstyle="-|>", mutation_scale=12,
        color=C_LEAK, linewidth=1.7, zorder=6
    )
    ax1.add_patch(arr_temp)
    ax1.text(
        2019.55, 3.94,
        "Temporal leakage (future 2022 train $\\rightarrow$ past 2020 test)",
        color=C_LEAK, fontsize=8.3, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF5F5", edgecolor=C_LEAK, linewidth=0.85),
        zorder=7
    )

    # Leakage Arrow 2: Contemporaneous Spatial-Lag Leakage (2012: d3 Train -> d2 Test)
    arr_spat = FancyArrowPatch(
        (2012.0, 1 + cell_h / 2 - 0.02),
        (2012.0, 2 - cell_h / 2 + 0.02),
        arrowstyle="-|>", mutation_scale=11,
        color="#111827", linewidth=1.6, zorder=6
    )
    ax1.add_patch(arr_spat)
    # Highlight the two adjacent 2012 cells with thick outline
    for rr in (1, 2):
        hi = FancyBboxPatch(
            (2012 - cell_w / 2, rr - cell_h / 2), cell_w, cell_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="none", edgecolor="#111827", linewidth=1.6, zorder=5
        )
        ax1.add_patch(hi)
    ax1.annotate(
        "Same-year spatial leakage\n(contiguous neighbors in opposing splits)",
        xy=(2011.52, 1.5), xytext=(2005.6, 3.94),
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#111827",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#B45309", linewidth=0.85),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=12, color="#B45309", lw=1.35, connectionstyle="arc3,rad=0.14"),
        zorder=7
    )

    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_yticklabels(districts, color=C_TEXT)
    ax1.set_xticks(years)
    show_yrs = {1997, 1999, 2000, 2002, 2004, 2006, 2008, 2010, 2012, 2014, 2016, 2018, 2020, 2022}
    ax1.set_xticklabels([str(y) if y in show_yrs else "" for y in years], color=C_MUTED)
    ax1.tick_params(axis="x", length=3, color="#CBD2D9")
    ax1.tick_params(axis="y", length=0)
    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax1.spines[spine].set_color("#CBD2D9")
    ax1.set_title(
        "(a) Conventional Random 5-Fold Cross-Validation — Interleaved Splits Permit Temporal & Spatial Leakage",
        loc="left", pad=10, fontsize=10.4, color=C_TEXT
    )

    # Compact legend inside/above Panel (a) right
    p_rand_tr = mpatches.Patch(facecolor=C_RAND_TRAIN, edgecolor="#385A7C", label="Random Train (80%)")
    p_rand_te = mpatches.Patch(facecolor=C_RAND_TEST, edgecolor="#8F3D00", label="Random Test (20%)")
    ax1.legend(
        handles=[p_rand_tr, p_rand_te],
        loc="lower left", bbox_to_anchor=(0.005, -0.27),
        ncol=2, frameon=False, handlelength=1.4, columnspacing=1.2
    )

    # =========================================================================
    # PANEL (b): TerraYield Out-of-Time Chronological CV (3 Folds)
    # =========================================================================
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(x_min, x_max)
    ax2.set_ylim(-0.75, 3.25)

    folds_spec = [
        ("Fold 3\n(2021–22)", 2000, 2018, 2019, 2020, 2021, 2022),
        ("Fold 2\n(2019–20)", 2000, 2016, 2017, 2018, 2019, 2020),
        ("Fold 1\n(2017–18)", 2000, 2014, 2015, 2016, 2017, 2018),
    ]

    bar_h = 0.58
    for row_idx, (label, tr0, tr1, va0, va1, te0, te1) in enumerate(folds_spec):
        # Burn-in (1997-1999)
        ax2.add_patch(FancyBboxPatch(
            (1996.55, row_idx - bar_h / 2), 2.9, bar_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=C_BURNIN, edgecolor=C_BURNIN_EDGE, linewidth=0.9, zorder=2
        ))
        ax2.text(1998.0, row_idx, "Burn-in\n97–99", ha="center", va="center",
                 fontsize=7.3, color="#475569", fontweight="bold", zorder=4)

        # Train block
        tr_w = (tr1 - tr0) + 0.9
        ax2.add_patch(FancyBboxPatch(
            (tr0 - 0.45, row_idx - bar_h / 2), tr_w, bar_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=C_TRAIN, edgecolor="#1A3B5D", linewidth=0.9, zorder=2
        ))
        ax2.text(
            (tr0 + tr1) / 2, row_idx,
            f"Train ({tr0}–{tr1})  •  Train-only 99th-pct clipping",
            ha="center", va="center", fontsize=8.3, color="white", fontweight="bold", zorder=4
        )

        # Val block
        va_w = (va1 - va0) + 0.9
        ax2.add_patch(FancyBboxPatch(
            (va0 - 0.45, row_idx - bar_h / 2), va_w, bar_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=C_VAL, edgecolor="#A67200", linewidth=0.9, zorder=2
        ))
        ax2.text(
            (va0 + va1) / 2, row_idx,
            f"Val\n{str(va0)[2:]}–{str(va1)[2:]}",
            ha="center", va="center", fontsize=7.6, color="#1F2933", fontweight="bold", zorder=4
        )

        # Test block
        te_w = (te1 - te0) + 0.9
        ax2.add_patch(FancyBboxPatch(
            (te0 - 0.45, row_idx - bar_h / 2), te_w, bar_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=C_TEST, edgecolor="#0F5A45", linewidth=0.9, zorder=2
        ))
        ax2.text(
            (te0 + te1) / 2, row_idx,
            f"Test\n{str(te0)[2:]}–{str(te1)[2:]}",
            ha="center", va="center", fontsize=7.6, color="white", fontweight="bold", zorder=4
        )

        # Unused future years (for Fold 1 and Fold 2) shown lightly hatched
        if te1 < 2022:
            un_w = (2022 - (te1 + 1)) + 0.9
            ax2.add_patch(FancyBboxPatch(
                (te1 + 0.55, row_idx - bar_h / 2), un_w, bar_h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8,
                linestyle="--", hatch="///", zorder=2
            ))
            ax2.text(
                (te1 + 1 + 2022) / 2, row_idx,
                "Excluded\n(future)", ha="center", va="center",
                fontsize=7.3, color="#94A3B8", style="italic", zorder=4
            )

    ax2.axvline(1999.5, color="#6B7280", linestyle="--", linewidth=1.0, zorder=3)

    # Top causal flow arrow over Panel (b)
    ax2.annotate(
        "", xy=(2022.45, 2.68), xytext=(1996.55, 2.68),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=13, color="#334155", lw=1.35)
    )
    ax2.text(
        2009.5, 2.94,
        "Strict forward-only temporal ordering  |  Causal Lag1–3, expanding baselines & SpatialLag (y − 1)  |  Untouched held-out test folds",
        ha="center", va="center", fontsize=8.3, color="#334155", fontweight="bold"
    )

    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels([f[0] for f in folds_spec], color=C_TEXT, fontweight="bold")
    ax2.set_xticks(years)
    ax2.set_xticklabels([str(y) for y in years], rotation=45, ha="right", color=C_TEXT)
    ax2.set_xlabel("Crop Year (1997–1999 Burn-in; 2000–2022 Modeled Panel, T = 23)", labelpad=6, fontweight="bold", color=C_TEXT)
    ax2.tick_params(axis="y", length=0)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax2.spines[spine].set_color("#CBD2D9")
    ax2.set_title(
        "(b) TerraYield Out-of-Time Chronological CV (K = 3 Expanding Folds) — Zero Temporal or Spatial-Lag Leakage",
        loc="left", pad=10, fontsize=10.4, color=C_TEXT
    )

    # Unified legend for Panel (b)
    handles_b = [
        mpatches.Patch(facecolor=C_BURNIN, edgecolor=C_BURNIN_EDGE, label="Burn-in (1997–1999, lag & anomaly init)"),
        mpatches.Patch(facecolor=C_TRAIN, edgecolor="#1A3B5D", label="Training (state 99th-pct clipped)"),
        mpatches.Patch(facecolor=C_VAL, edgecolor="#A67200", label="Validation (early stopping & Optuna)"),
        mpatches.Patch(facecolor=C_TEST, edgecolor="#0F5A45", label="Held-out Test (unclipped)"),
    ]
    ax2.legend(
        handles=handles_b,
        loc="upper center", bbox_to_anchor=(0.5, -0.32),
        ncol=4, frameon=False, handlelength=1.4, columnspacing=1.1, fontsize=8.4
    )

    fig.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.17)
    for ext in ("png", "pdf"):
        out = PLOTS_DIR / f"methodology_cv_protocol.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print(f"Saved {out}")
    plt.close(fig)


def make_boundary_harmonization_figure():
    g_old = gpd.read_file(GEO_OLD)
    g_new = gpd.read_file(GEO_NEW)
    w = pd.read_csv(WEIGHTS_CSV)
    with open(NEIGHBORS_JSON) as f:
        nb = json.load(f)

    # Ensure matching CRS (EPSG:4326)
    if g_old.crs != g_new.crs:
        g_new = g_new.to_crs(g_old.crs)

    # Extract Southern Andhra Pradesh context (modern 2022 districts)
    ap_new = g_new[g_new["state"].str.upper() == "ANDHRA PRADESH"].copy()
    south_ap_new_names = [
        "CHITTOOR", "TIRUPATI", "SRI POTTI SRIRAMULU NELLORE",
        "ANNAMAYYA", "YSR KADAPA", "PRAKASAM", "ANANTHAPURAMU", "SRI SATHYA SAI"
    ]
    ap_new_sub = ap_new[ap_new["district"].str.upper().isin(south_ap_new_names)].copy()
    tirupati_gdf = ap_new[ap_new["district"].str.upper() == "TIRUPATI"].copy()

    # Extract GADM parent districts (Chittoor, Nellore) + surrounding neighbors
    ap_old = g_old[g_old["NAME_1"] == "Andhra Pradesh"].copy()
    chittoor_old = ap_old[ap_old["NAME_2"] == "Chittoor"].copy()
    nellore_old = ap_old[ap_old["NAME_2"] == "Nellore"].copy()

    # Real geometric intersection polygons
    inter_chittoor = gpd.overlay(tirupati_gdf, chittoor_old, how="intersection")
    inter_nellore = gpd.overlay(tirupati_gdf, nellore_old, how="intersection")

    # Verified weights from CSV
    w_tir = w[(w["state_name"] == "Andhra Pradesh") & (w["new_district"] == "Tirupati")]
    w_ch = float(w_tir.loc[w_tir["old_district"] == "Chittoor", "weight_new_to_old"].iloc[0])
    a_ch = float(w_tir.loc[w_tir["old_district"] == "Chittoor", "intersection_area_sqkm"].iloc[0])
    w_ne = float(w_tir.loc[w_tir["old_district"] == "Nellore", "weight_new_to_old"].iloc[0])
    a_ne = float(w_tir.loc[w_tir["old_district"] == "Nellore", "intersection_area_sqkm"].iloc[0])

    # Collect all GADM neighbors of Chittoor & Nellore from district_neighbors.json
    nb_keys = set(nb.get("andhra pradesh|chittoor", [])) | set(nb.get("andhra pradesh|nellore", []))
    nb_keys |= {"andhra pradesh|chittoor", "andhra pradesh|nellore"}
    g_old["_key"] = g_old["NAME_1"].str.lower().str.strip() + "|" + g_old["NAME_2"].str.lower().str.strip()
    nb_gdf = g_old[g_old["_key"].isin(nb_keys)].copy()

    # Unified spatial bounds for Panels (a) and (c) (and tighter zoom for Panel (b))
    c_bounds = nb_gdf.total_bounds  # minx, miny, maxx, maxy
    pad_x, pad_y = 0.25, 0.22
    xlim_ac = (c_bounds[0] - pad_x, c_bounds[2] + pad_x)
    ylim_ac = (c_bounds[1] - pad_y, c_bounds[3] + pad_y)

    # Zoom bounds for Panel (b) around Tirupati + Chittoor + Nellore
    parent_pair = pd.concat([chittoor_old, nellore_old], ignore_index=True)
    b_bounds = parent_pair.total_bounds
    xlim_b = (b_bounds[0] - 0.18, b_bounds[2] + 0.18)
    ylim_b = (b_bounds[1] - 0.38, b_bounds[3] + 0.22)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.1), facecolor="white")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.12, wspace=0.14)

    # -------------------------------------------------------------------------
    # PANEL (a): Post-2022 Modern DESAgri Boundaries (Southern AP)
    # -------------------------------------------------------------------------
    ax = axes[0]
    # Background context: surrounding GADM districts faintly
    nb_gdf.plot(ax=ax, facecolor="#F3F4F6", edgecolor="#D1D5DB", linewidth=0.6, zorder=1)
    ap_new_sub.plot(ax=ax, facecolor="#E5ECF4", edgecolor="#52606D", linewidth=0.9, zorder=2)
    tirupati_gdf.plot(ax=ax, facecolor="#E07A5F", edgecolor="#8C2D19", linewidth=1.8, zorder=3)

    # Crisp district labels in Panel (a)
    label_offsets_a = {
        "TIRUPATI": (-0.06, -0.02, "Tirupati\n(New, 2022)", "white", True),
        "CHITTOOR": (-0.03, 0.04, "Chittoor\n(split)", "#1F2933", False),
        "SRI POTTI SRIRAMULU NELLORE": (0.02, 0.06, "SPSR\nNellore", "#1F2933", False),
        "ANNAMAYYA": (-0.02, 0.04, "Annamayya\n(New)", "#334155", False),
        "YSR KADAPA": (0.0, 0.0, "YSR\nKadapa", "#334155", False),
        "PRAKASAM": (0.0, -0.04, "Prakasam", "#475569", False),
    }
    for _, row in ap_new_sub.iterrows():
        dname = row["district"].upper()
        if dname in label_offsets_a:
            dx, dy, txt, col, bold = label_offsets_a[dname]
            pt = row.geometry.representative_point()
            if xlim_ac[0] < pt.x < xlim_ac[1] and ylim_ac[0] < pt.y < ylim_ac[1]:
                ax.text(
                    pt.x + dx, pt.y + dy, txt,
                    ha="center", va="center",
                    fontsize=7.6 if bold else 7.2,
                    fontweight="bold" if bold else "normal",
                    color=col,
                    bbox=None if bold else dict(boxstyle="round,pad=0.10", facecolor="#E5ECF4", edgecolor="none", alpha=0.72),
                    zorder=5
                )

    ax.set_xlim(xlim_ac)
    ax.set_ylim(ylim_ac)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.9)
    ax.set_title("(a) Post-Split Reported Units (2022)\nNo Pre-2022 Historical Yield Series", pad=8, color=C_TEXT)
    ax.text(
        0.5, -0.055, "Example: Andhra Pradesh reorganized 13 → 26 districts",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.0, color=C_MUTED, style="italic"
    )

    # -------------------------------------------------------------------------
    # PANEL (b): Geometric Polygon Intersection & Area Weights (w_new->old)
    # -------------------------------------------------------------------------
    ax = axes[1]
    # Plot stable GADM parent outlines
    chittoor_old.plot(ax=ax, facecolor="#EBF2FA", edgecolor="#1E3A5F", linewidth=1.3, linestyle="--", zorder=1)
    nellore_old.plot(ax=ax, facecolor="#E6F5F0", edgecolor="#0F5A45", linewidth=1.3, linestyle="--", zorder=1)

    # Plot actual geometric intersections of Tirupati with Chittoor and Nellore
    inter_chittoor.plot(ax=ax, facecolor="#2B5C8F", edgecolor="#102A43", linewidth=1.2, alpha=0.88, zorder=3)
    inter_nellore.plot(ax=ax, facecolor="#1B8A6B", edgecolor="#0B3D2E", linewidth=1.2, alpha=0.88, zorder=3)
    # Outer boundary of Tirupati in bold coral
    tirupati_gdf.boundary.plot(ax=ax, edgecolor="#D9480F", linewidth=2.2, zorder=4)

    # Parent polygon labels in un-overlapped regions
    ax.text(78.64, 13.48, "GADM Parent:\nChittoor", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#1E3A5F",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#EBF2FA", edgecolor="none", alpha=0.85), zorder=5)
    ax.text(79.62, 14.70, "GADM Parent:\nNellore", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#0F5A45",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#E6F5F0", edgecolor="none", alpha=0.85), zorder=5)

    # Callout boxes pointing to exact intersection centroids (placed in clean open white space)
    pt_ch = inter_chittoor.geometry.union_all().representative_point()
    pt_ne = inter_nellore.geometry.union_all().representative_point()

    ax.annotate(
        f"Tirupati ∩ Chittoor\n{a_ch:,.0f} km² → w = {w_ch:.3f} ({w_ch*100:.1f}%)",
        xy=(pt_ch.x, pt_ch.y), xytext=(79.18, 12.66),
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#102A43",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#2B5C8F", linewidth=1.25),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=12, color="#102A43", lw=1.35, connectionstyle="arc3,rad=-0.12"),
        zorder=7
    )
    ax.annotate(
        f"Tirupati ∩ Nellore\n{a_ne:,.0f} km² → w = {w_ne:.3f} ({w_ne*100:.1f}%)",
        xy=(pt_ne.x, pt_ne.y), xytext=(78.90, 14.30),
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0B3D2E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#1B8A6B", linewidth=1.25),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=12, color="#0B3D2E", lw=1.35, connectionstyle="arc3,rad=0.18"),
        zorder=7
    )

    ax.set_xlim(xlim_b)
    ax.set_ylim(ylim_b)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.9)
    ax.set_title("(b) New-to-Old Area Weights ($w_{\\mathrm{new}\\rightarrow\\mathrm{old}}$)\nNormalized Polygon Intersection Ratios", pad=8, color=C_TEXT)
    ax.text(
        0.5, -0.055,
        "$\\mathrm{Area}_{\\mathrm{old}} = \\sum w\\,\\mathrm{Area}_{\\mathrm{new}},\\;\\; \\mathrm{Prod}_{\\mathrm{old}} = \\sum w\\,\\mathrm{Prod}_{\\mathrm{new}},\\;\\; \\mathrm{Yield} = \\mathrm{Prod}/\\mathrm{Valid\\ Area}$",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.8, color=C_TEXT
    )

    # -------------------------------------------------------------------------
    # PANEL (c): Stabilized GADM Parent Polygons + Contiguity Graph (SpatialLag)
    # -------------------------------------------------------------------------
    ax = axes[2]
    nb_gdf.plot(ax=ax, facecolor="#F1F5F9", edgecolor="#64748B", linewidth=0.85, zorder=1)
    chittoor_old.plot(ax=ax, facecolor="#B9D3EE", edgecolor="#1E3A5F", linewidth=1.6, zorder=2)
    nellore_old.plot(ax=ax, facecolor="#B2DFD3", edgecolor="#0F5A45", linewidth=1.6, zorder=2)

    # Compute representative points for all nodes in nb_gdf
    centroids = {}
    for _, row in nb_gdf.iterrows():
        pt = row.geometry.representative_point()
        centroids[row["_key"]] = (pt.x, pt.y)

    # Draw real adjacency edges from Chittoor & Nellore
    for focus_key, edge_col in [
        ("andhra pradesh|chittoor", "#1E3A5F"),
        ("andhra pradesh|nellore", "#0F5A45"),
    ]:
        x0, y0 = centroids[focus_key]
        for nbr in nb.get(focus_key, []):
            if nbr in centroids:
                x1, y1 = centroids[nbr]
                ax.plot([x0, x1], [y0, y1], color=edge_col, linewidth=1.25, alpha=0.72, zorder=4)

    # Plot nodes
    for key, (cx, cy) in centroids.items():
        is_focus = key in ("andhra pradesh|chittoor", "andhra pradesh|nellore")
        ax.scatter(
            cx, cy,
            s=52 if is_focus else 22,
            color="#D9480F" if is_focus else "#334155",
            edgecolors="white", linewidths=0.9, zorder=6
        )

    # Label key parent nodes cleanly
    label_c = {
        "andhra pradesh|chittoor": ("Chittoor", 0.0, -0.22, True),
        "andhra pradesh|nellore": ("Nellore", 0.14, 0.16, True),
        "andhra pradesh|y.s.r.": ("Y.S.R.", 0.0, 0.15, False),
        "andhra pradesh|prakasam": ("Prakasam", 0.05, 0.14, False),
        "andhra pradesh|anantapur": ("Anantapur", -0.05, 0.16, False),
        "tamil nadu|vellore": ("Vellore", 0.05, -0.17, False),
        "tamil nadu|thiruvallur": ("Thiruvallur", 0.16, -0.15, False),
        "karnataka|kolar": ("Kolar", -0.18, -0.14, False),
    }
    for k, (txt, dx, dy, bold) in label_c.items():
        if k in centroids:
            cx, cy = centroids[k]
            ax.text(
                cx + dx, cy + dy, txt,
                ha="center", va="center",
                fontsize=8.1 if bold else 7.1,
                fontweight="bold" if bold else "normal",
                color="#0F172A" if bold else "#334155",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
                zorder=7
            )

    ax.set_xlim(xlim_ac)
    ax.set_ylim(ylim_ac)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.9)
    ax.set_title("(c) Harmonized GADM Panel & Contiguity Graph\n666 Stable Districts for Causal $\\mathrm{SpatialLag}(y-1)$", pad=8, color=C_TEXT)
    ax.text(
        0.5, -0.055, "100% area & production conservation (rel. err < 10⁻⁶)",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.0, color=C_MUTED, style="italic"
    )

    # Inter-panel flow arrows in figure coordinates
    for x_start, x_end in [(0.318, 0.348), (0.652, 0.682)]:
        fig.add_artist(FancyArrowPatch(
            (x_start, 0.50), (x_end, 0.50),
            transform=fig.transFigure,
            arrowstyle="-|>", mutation_scale=16,
            color="#334155", linewidth=2.0, zorder=10
        ))

    for ext in ("png", "pdf"):
        out = PLOTS_DIR / f"methodology_boundary_harmonization.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    make_cv_figure()
    make_boundary_harmonization_figure()
