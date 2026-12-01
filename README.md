# TerraYield-ML: Regional Crop Yield Hindcasting Engine

[![DOI](https://zenodo.org/badge/doi/10.5281/zenodo.21126177.svg)](https://doi.org/10.5281/zenodo.21126177) **(DOI: [10.5281/zenodo.21126177](https://doi.org/10.5281/zenodo.21126177))**

TerraYield-ML is a production-grade, highly reproducible machine learning framework designed for district-level crop yield hindcasting and in-season nowcasting across India. By integrating multi-source climatology (ERA5-Land temperature, CHIRPS precipitation, and volumetric soil moisture) with satellite remote sensing indices (MODIS NDVI/EVI) and historical crop statistics, the framework delivers operational-grade yield estimations.

---

## Key Features & Highlights

1. **Anti-Leakage Validation Scheme**: Traditional random k-fold cross-validation leaks information from future years and adjacent regions. TerraYield-ML uses a strict **Out-of-Time Chronological Cross-Validation** to simulate actual blind nowcasting scenarios.
2. **Comprehensive Crop Portability**: Native config-driven support for **15 crop profiles** spanning Kharif (monsoon), Rabi (winter), and Whole-Year cropping seasons.
3. **Advanced Climatological Feature Engineering**:
   - **Climatological Anomalies (Z-scores)**: Rolling district-level expanding mean and standard deviation for weather/satellite data to capture localized drought, heatwaves, or surplus moisture.
   - **Crop Water Stress Index (CWSI) Proxy**: Integrates Temp, Precip, and Layer 2 (7–28 cm) Soil moisture anomalies per month: $`\text{CWSI}_m = \text{Temp}_m^Z - (\text{Precip}_m^Z + \text{Soil\_L2}_m^Z)`$.
   - **Optional Ablation Flags**: Supports optional dynamic phenological alignment (`--include_phenology`) and a pre/post-2000 sensor flag (`--include_sensor_flag`); both are disabled in the canonical 114-feature run (requiring `Lag3` drops 1997–1999 burn-in rows prior to model fitting).
   - **Spatial Adjacency Lag**: Incorporates prior-year (`y - 1`) yield signals from neighboring districts using the 666-district GADM contiguity graph (`district_neighbors.json`).
4. **Candidate GBDT & Fixed Blend Architecture**: Evaluates **CatBoost**, **XGBoost**, and **LightGBM** with train-only state-level target clipping (99th percentile), selecting **CatBoost** (single model or fixed 80/10/10 CatBoost-anchored blend) after showing that validation-tuned blending weights overfit narrow two-year windows.

---

## Validation Strategy & Data Leakage Prevention

### The Spatial-Temporal Data Leakage Problem
Traditional crop yield models utilize standard random k-fold cross-validation. This methodology introduces severe data leakage:
1. **Temporal Leakage**: Standard random splits allow future data points (e.g., year 2022) to be in the training set while predicting past years (e.g., 2020), which leaks long-term technology, climate, and economic trends backward in time.
2. **Spatial Leakage**: Standard random splits place a target district in the test set while placing its immediate neighbors in the training set for the same year. When spatial lag features (e.g., neighbor yields) are used, this results in direct target leakage.

> [!IMPORTANT]
> **TERRA Validation Strategy**: To reflect operational reality—where we must predict future crop yields using only historical observations—TERRA mandates **Out-of-Time Chronological Validation**. 
> * Folds are split sequentially in time.
> * Operational models are trained on data up to year $Y_{n-4}$, validated on $[Y_{n-3}, Y_{n-2}]$, and tested on out-of-time chronological folds $[Y_{n-1}, Y_n]$.
> * Random 5-Fold CV is used *only* as a comparison benchmark to measure leakage inflation.

### Standard Random 5-Fold CV vs. Out-of-Time CV
When evaluated under standard random 5-fold cross-validation (`scratch/check_random_kfold.py`), the CatBoost baseline yields **R² = 0.826 ± 0.016** (RMSE = 0.425 t/ha). Under strict chronological out-of-time CV on the canonical Kharif Rice panel (`n = 9,030`), the Weighted Ensemble achieves **R² = 0.745 ± 0.044** (RMSE = 0.463 t/ha). That **~0.081 R² inflation** measures the extent of spatial-temporal leakage under random splitting.

### Spatio-Temporal Error & Harmonization Visuals

We analyze spatial-temporal error propagation using out-of-time test folds:

![Spatio-Temporal Error Distribution Maps](plots/small_multiples_spatial_residuals.png)
*Figure 1: Spatio-temporal error maps comparing prediction residuals across stable years (2018, 2020) and the severe 2022 drought year.*

Boundary harmonization prevents spatial error leakage due to changing district boundaries:

![Harmonization vs Raw Trajectory](plots/harmonization_vs_raw_trajectory.png)
*Figure 2: Performance trajectory showing the R² generalization gap between harmonized boundary maps and raw boundary models.*

Fixed blending weights generalize better than validation-tuned weights across chronological folds:

![Ensemble Overfitting vs Single Learner Generalization](plots/ensemble_vs_single_generalization.png)
*Figure 3: Overfitting trajectory comparing a multi-model validation-optimal blend vs. a single robust learner (CatBoost) on the unseen test set.*

---

## Advanced Feature Engineering & Pipeline

### A. Preprocessing & Normalization
* **Historical Boundary Mapping**: Standardized district names across historical boundaries (1997–2022) to prevent spatial mismatch due to district reorganizations, using the mapped district dictionary.
* **Target Yield Outlier Clipping**: Clipped extreme values at the state-specific 99th percentile to prevent administrative reporting errors from skewing tree splits.
* **Expanding Climatology & Z-Scores**: For every climate and remote sensing feature, computed district-specific expanding means and standard deviations using only historical data prior to the target year. Derived Z-score anomalies as:

  ```math
  Z_{d, y, m} = \frac{x_{d, y, m} - \mu_{d, \lt y, m}}{\sigma_{d, \lt y, m} + \epsilon}
  ```

  where *d* is the district, *y* is the year, and *m* is the month.

![Sankey Diagram of Boundary Harmonization](plots/boundary_harmonization_sankey.png)
*Figure 4: New-to-old geometric area-weighted flow reallocating post-split districts back onto stable historical GADM parent boundaries.*

### B. Core Features
1. **Crop Water Stress Index (CWSI) Proxy**: Combines thermal stress (high temperature) and water deficit (low precipitation and soil moisture):

   ```math
   \text{CWSI}_{m} = \text{Temp}_{m}^{Z} - \left(\text{Precip}_{m}^{Z} + \text{Soil\_L2}_{m}^{Z}\right)
   ```

   | 3D Response Surface for CWSI | CWSI vs Yield Time Series |
   | :---: | :---: |
   | ![3D Response Surface for CWSI](plots/cwsi_3d_response_surface.png) | ![CWSI vs Yield](plots/cwsi_vs_yield_time_series.png) |
   | *Figure 5: Response surface across eastern rainfed Kharif rice districts.* | *Figure 6: Inverted August CWSI vs actual rice yield anomaly in Dharwad, Karnataka (2000–2022, r = −0.672).* |

2. **Pre-2000 MODIS Burn-In & Optional Sensor Flag**: Because MODIS MOD13A1 begins in February 2000, 1997–1999 NDVI/EVI values are climatologically backfilled from the 2000–2022 MODIS record (`impute_modis_ndvi.py`) purely as a burn-in window to initialize lags and expanding baselines. Requiring `Lag3` removes all 1997–1999 rows before model fitting (modeled years: 2000–2022); an optional `Post2000` flag (`--include_sensor_flag`) is provided for no-lag experiments.
3. **Optional Dynamic Phenological Alignment (`--include_phenology`)**: Maps climate variables relative to the peak vegetative month (maximum NDVI) per district-year:
   * *t* = 0: Peak month (`Peak`)
   * *t* = −1, −2: Pre-peak sowing/emergence months (`Peak_Minus1`, `Peak_Minus2`)
   * *t* = +1: Post-peak reproductive month (`Peak_Plus1`)

```mermaid
flowchart TD
    A["Raw Tabular Yield Data"] --> B["District Boundary Mappings"]
    C["ERA5, CHIRPS & MODIS Climate Rasters"] --> D["Spatial-Temporal Aggregations"]
    B --> E["Spatial & Temporal Lags"]
    D --> F["Expanding Z-Scores & CWSI"]
    E & F --> G["Ensemble Regressor: CatBoost + XGBoost + LightGBM"]
    G -->|"Out-of-Time Chronological Validation"| H["Yield Hindcast Outputs"]
```

---

## Model Tuning & Hyperparameter Profiles

Hyperparameter profiles for `kharif_rice` (defined in `src/config.py`) were selected using **Optuna** over chronological validation folds on the 114-feature Kharif Rice dataset:

* **CatBoost Regressor**:
  ```python
  {
      'iterations': 860,
      'learning_rate': 0.05257,
      'depth': 8,
      'l2_leaf_reg': 25.7135,
      'subsample': 0.8936,
      'random_strength': 0.5321,
      'bootstrap_type': 'Bernoulli',
      'random_seed': 42
  }
  ```
* **XGBoost Regressor**:
  ```python
  {
      'n_estimators': 417,
      'learning_rate': 0.03628,
      'max_depth': 6,
      'subsample': 0.9165,
      'colsample_bytree': 0.5441,
      'reg_lambda': 1.7180,
      'reg_alpha': 3.3798,
      'enable_categorical': True,
      'random_state': 42
  }
  ```
* **LightGBM Regressor**:
  ```python
  {
      'n_estimators': 701,
      'learning_rate': 0.01311,
      'max_depth': 7,
      'num_leaves': 46,
      'subsample': 0.7511,
      'subsample_freq': 1,
      'colsample_bytree': 0.7315,
      'reg_lambda': 19.9502,
      'reg_alpha': 0.00266,
      'random_state': 42
  }
  ```

* **Stacking Ensemble**:
  A weighted blend of predictions: **80% CatBoost + 10% XGBoost + 10% LightGBM**.

---

## Experimental Benchmarks & Results

*(All standard deviations below are sample standard deviations across the 3 chronological test folds, `ddof=1`; exact unrounded figures are stored in `results/master_results_index.json`.)*

### A. Kharif Rice Chronological Performance (Canonical 114-Feature Panel, n = 9,030)

| Model | Fold 1 R² (2017–18) | Fold 2 R² (2019–20) | Fold 3 R² (2021–22) | **Average R² (± SD)** | **Average RMSE** | **Average MAE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Temporal Fusion Transformer (TFT)** | 0.743 | 0.787 | 0.641 | **0.724 ± 0.075** | **0.480** | **0.346** |
| **XGBoost** (Tuned) | 0.766 | 0.752 | 0.680 | **0.733 ± 0.046** | **0.474** | **0.342** |
| **LightGBM** (Tuned) | 0.770 | 0.751 | 0.700 | **0.740 ± 0.036** | **0.468** | **0.337** |
| **CatBoost** (Tuned) | 0.779 | 0.760 | 0.693 | **0.744 ± 0.045** | **0.463** | **0.331** |
| **Weighted Ensemble** (80/10/10) | 0.779 | 0.761 | 0.695 | **0.745 ± 0.044** | **0.463** | **0.331** |

> [!NOTE]
> Out-of-time chronological validation R² improved from **0.731** (Stage 0 baseline, RMSE = 0.475 t/ha) to **0.745** (Canonical Weighted Ensemble, RMSE = 0.463 t/ha). In head-to-head testing across all 2,521 out-of-time samples (`results/tft_vs_ensemble_kharif_rice.json`), the tree ensemble significantly outperformed the adapted TFT on paired absolute error (`paired t-test p = 3.43e-5`, `Wilcoxon p = 8.23e-4`).

### B. Rabi Wheat Chronological Performance (Canonical 103-Feature Panel, n = 10,348)

| Model | Fold 1 R² (2017–18) | Fold 2 R² (2019–20) | Fold 3 R² (2021–22) | **Average R² (± SD)** | **Average RMSE** | **Average MAE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** (Baseline) | 0.828 | 0.793 | 0.805 | **0.809 ± 0.018** | **0.521** | **0.389** |
| **LightGBM** (Baseline) | 0.850 | 0.855 | 0.833 | **0.846 ± 0.011** | **0.468** | **0.345** |
| **CatBoost** (Baseline) | 0.859 | 0.849 | 0.844 | **0.851 ± 0.008** | **0.461** | **0.338** |
| **Weighted Ensemble** (80/10/10) | 0.858 | 0.848 | 0.843 | **0.849 ± 0.008** | **0.463** | **0.340** |

> [!TIP]
> **Why Wheat Performs Better**: Rabi Wheat is heavily irrigated in India's Indo-Gangetic plains, buffering yields against short-term rainfall shocks compared to monsoon-dependent Kharif Rice.

### C. Benchmarking Performance: Taylor Diagram & Yield Scatter Plot

Validation predictions and individual learner statistics are mapped below:

| Taylor Diagram Benchmarking | Predicted vs. Actual Scatter Plot |
| :---: | :---: |
| ![Taylor Diagram Benchmarking](plots/model_taylor_diagram.png) | ![Predicted vs Actual](plots/predicted_vs_actual_scatter.png) |
| *Figure 7: Taylor Diagram benchmarking standard deviations and correlations.* | *Figure 8: Actual vs. Predicted Kharif rice yields across out-of-time test folds (n = 2,521).* |

### D. Complete 15-Crop Portfolio Validation Benchmarks (Weighted Ensemble: 80% CB / 10% XGB / 10% LGB)
The chronological out-of-time 3-fold cross-validation metrics (`results/all_crops_cv_summary.csv`) for the complete 15-crop portfolio under the standardized canonical feature configuration are compiled below:

| Crop Profile | Season | Ens Avg R² (± SD) | Ens RMSE | Ens MAE | CB Avg R² (± SD) | Fold 1 R² | Fold 2 R² | Fold 3 R² |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kharif Rice** (`kharif_rice`) | Kharif | **0.745 ± 0.044** | 0.463 | 0.331 | 0.744 ± 0.045 | 0.779 | 0.761 | 0.695 |
| **Rabi Wheat** (`rabi_wheat`) | Rabi | **0.849 ± 0.008** | 0.463 | 0.340 | 0.851 ± 0.008 | 0.858 | 0.848 | 0.843 |
| **Kharif Maize** (`kharif_maize`) | Kharif | **0.785 ± 0.053** | 0.776 | 0.515 | 0.779 ± 0.051 | 0.740 | 0.773 | 0.843 |
| **Kharif Groundnut** (`kharif_groundnut`) | Kharif | **0.639 ± 0.111** | 0.417 | 0.285 | 0.638 ± 0.111 | 0.637 | 0.530 | 0.751 |
| **Kharif Soyabean** (`kharif_soyabean`) | Kharif | **0.559 ± 0.165** | 0.402 | 0.272 | 0.559 ± 0.160 | 0.380 | 0.592 | 0.704 |
| **Kharif Cotton** (`kharif_cotton`) | Kharif | **0.331 ± 0.266** | 1.151 | 0.745 | 0.323 ± 0.273 | 0.532 | 0.431 | 0.030 |
| **Kharif Arhar** (`kharif_arhar`) | Kharif | **0.486 ± 0.060** | 0.324 | 0.212 | 0.488 ± 0.065 | 0.427 | 0.485 | 0.547 |
| **Rabi Potato** (`rabi_potato`) | Rabi | **0.683 ± 0.032** | 5.537 | 4.115 | 0.686 ± 0.030 | 0.671 | 0.719 | 0.659 |
| **Rabi Onion** (`rabi_onion`) | Rabi | **0.703 ± 0.206** | 4.661 | 3.014 | 0.699 ± 0.204 | 0.474 | 0.766 | 0.870 |
| **Rabi Tobacco** (`rabi_tobacco`) | Rabi | **0.250 ± 0.309** | 1.081 | 0.851 | 0.227 ± 0.341 | -0.105 | 0.393 | 0.462 |
| **Year Sugarcane** (`year_sugarcane`) | Year | **0.749 ± 0.079** | 17.107 | 11.455 | 0.751 ± 0.083 | 0.788 | 0.800 | 0.658 |
| **Year Banana** (`year_banana`) | Year | **0.737 ± 0.144** | 11.132 | 6.529 | 0.740 ± 0.136 | 0.572 | 0.833 | 0.805 |
| **Year Ginger** (`year_ginger`) | Year | **0.608 ± 0.049** | 4.009 | 2.562 | 0.612 ± 0.070 | 0.576 | 0.664 | 0.583 |
| **Year Turmeric** (`year_turmeric`) | Year | **0.440 ± 0.264** | 3.564 | 1.714 | 0.437 ± 0.260 | 0.294 | 0.745 | 0.281 |
| **Year Coconut** (`year_coconut`) | Year | **0.514 ± 0.061** | 3.837 | 2.439 | 0.514 ± 0.060 | 0.497 | 0.463 | 0.581 |

### E. Predictability Footprint Visualizations

The predictability of the complete portfolio and geographical error structures are shown below:

| Forest Performance Plot | Circular Radar Chart | Spatial Hexbin Map |
| :---: | :---: | :---: |
| ![Forest Plot](plots/multi_crop_performance_forest.png) | ![Radar Chart](plots/multi_crop_radial_predictability.png) | ![Hexbin Map](plots/spatial_accuracy_hexbin.png) |
| *Figure 9: Crop-specific model R² with standard deviations.* | *Figure 10: Radar chart illustrating predictability footprints.* | *Figure 11: Hexagonal map binning out-of-time spatial R² accuracy.* |

---

## Model Interpretability via SHAP & Feature Heatmap Analysis

To justify the physical validity of the predictions and extract agronomic insights, we computed global SHAP values and importance matrices:

### A. SHAP Beeswarm Feature Contribution
The beeswarm plot ranks features by their impact on yield prediction (high values in red, low values in blue):

![SHAP Beeswarm Summary Plot](plots/shap_beeswarm.png)
*Figure 12: SHAP Beeswarm Summary Plot ranking top features by prediction impact.*

*Key Insights:*
* **Historical & Lagged Yields (`Kharif_Yield_Lag1`, `Kharif_Yield_Hist_Mean`, `Kharif_Yield_Lag2`, `Kharif_Yield_Lag3`)**: Account for the largest share of TreeSHAP attribution (`0.291`, `0.159`, `0.115`, and `0.073` mean `|SHAP|` t/ha), capturing local agronomic baselines and yield persistence.
* **Spatial & Boundary Context (`District_mapped`, `Kharif_Yield_Spatial_Lag1`)**: Capture district-level fixed baseline differences and neighboring district yield signals (`0.121` and `0.021`).
* **Hydro-Climatic Anomalies (`SoilL1_Aug_Z`, `Temp_Jun`, `Precip_Sep_Anomaly`, `SoilL1_Aug_Anomaly`, `Precip_Jul_Anomaly`)**: Lead all non-yield predictors, reflecting sensitivity to peak-season soil moisture deficits, early monsoon thermal stress, and late-season rainfall shocks.

### B. Global Feature Importance Heatmap (15 Crops)
The normalized CatBoost feature-group importance shares across all 15 crop profiles (`results/feature_importance_matrix_15crops.json`) are shown below:

![Feature Importance Heatmap Matrix](plots/feature_importance_heatmap_matrix.png)
*Figure 13: Normalized CatBoost feature-group importance heatmap across all 15 crop profiles.*

---

## Stacking Ensemble Blending Weight Derivation

The repository implements a weighted ensemble combining CatBoost, XGBoost, and LightGBM. Grid search over out-of-fold validation predictions across the 3 chronological validation windows (`results/ensemble_weight_optimization.json`, `results/ensemble_generalization_check.json`) yielded:

### A. Individual Validation Performance
* **XGBoost**: Validation R² = 0.7514 | RMSE = 0.4811
* **LightGBM**: Validation R² = 0.7511 | RMSE = 0.4814
* **CatBoost**: Validation R² = 0.7477 | RMSE = 0.4847

### B. Blending Grid Search Landscape
1. **Validation Mathematical Optimum (`46% XGBoost / 36% LightGBM / 18% CatBoost`)**: Validation R² = 0.7533 (RMSE = 0.4793), dropping to **0.7409** on unseen out-of-time test folds.
2. **Standard Robust Blend (`80% CatBoost / 10% XGBoost / 10% LightGBM`)**: Validation R² = 0.7500 (RMSE = 0.4825; ΔR² = 0.0032 on validation), achieving **0.7449** on unseen out-of-time test folds (`0.7443` CatBoost alone, `0.7401` LightGBM, `0.7327` XGBoost). Weighting CatBoost at 80% avoids overfitting validation years while preserving generalization on unseen test years.

---

## Deep Learning: Temporal Fusion Transformer (TFT)

We implemented an adapted **Temporal Fusion Transformer (TFT)** using PyTorch to natively process the time-series structure of the climate data (June, July, August, September), instead of relying solely on flattened tabular features.

### TFT Architecture
* **Static Covariate Encoders**: Embeddings for categorical inputs (`State`, `District_mapped`) and a Variable Selection Network (VSN) for static continuous features (e.g., Lags, Historical Yields).
* **Temporal Encoders**: A shared VSN applied across each time step, followed by an LSTM sequence processor to capture temporal dependencies in weather and satellite indices.
* **Temporal Self-Attention**: Multi-Head Attention mechanisms to weigh the importance of specific months (e.g., peak vegetative stage) dynamically.
* **Gating and Residual Networks (GRN)**: To filter out irrelevant variables and prevent overfitting on smaller temporal datasets.

The TFT is trained with strict out-of-time chronological cross-validation and compared head-to-head against the robust tree-based ensemble.

---

## Directory Structure

```
TerraYield-ML/
├── CHANGELOG.md                # Release history and methodology notes
├── CITATION.cff                # Machine-readable citation metadata
├── data_descriptor.md          # Dataset descriptor and harmonization details
├── data_dictionary.md          # Column-level schema and units reference
├── requirements.txt            # System dependencies
├── train_crop.py               # Unified crop training, evaluation, and model serialization CLI
├── train_tft.py                # Temporal Fusion Transformer training and comparison CLI
├── error_analysis.py           # State/regime/year error breakdown script
├── shap_analysis.py            # TreeSHAP feature attribution script
├── tune_rice_optuna.py         # Optuna hyperparameter tuning utility
├── generate_plots.py           # Reproducible plot generator reading results/ and data/processed/
├── demo_load.py                # Minimal reference script to join yield and climate CSVs
├── plots/                      # 20 data-driven figures + 2 methodology figures + 3 static workflow diagrams
├── results/                    # Verified JSON/CSV outputs and master_results_index.json
├── scratch/                    # Ablation, weight optimization, and benchmark validation scripts
├── data/
│   ├── raw/                    # Web-scraped DESAgri CSVs
│   └── processed/              # Canonical harmonized CSVs, climate panel, crosswalk, and weights
├── data_ingestion/             # Collection, boundary harmonization, and cleaning scripts
│   ├── dataset_web_scrapper.py # Scrapes crop yields from DESAgri portal
│   ├── apply_weights_to_exports.py # Reallocates raw/split DESAgri records to canonical GADM parents
│   ├── clean_crop_data.py      # Coconut normalization & YIELD_THRESHOLDS outlier invalidation
│   ├── gee_climate_extraction.py # GEE climate & precipitation harvester
│   ├── add_modis_ndvi.py       # MODIS greenness index harvester
│   ├── add_soil_moisture.py    # Soil moisture grid appender
│   └── impute_modis_ndvi.py    # Reconstruct pre-2000 MODIS values using climatology
└── src/                        # Core ML package modules
    ├── __init__.py
    ├── config.py               # Crop profiles, thresholds, and hyperparameters
    ├── data_loader.py          # Data ingestion, causal expanding stats, lags, and CWSI
    ├── features.py             # Feature list builders
    ├── models.py               # Time-series CV folds, training, and summary stats
    ├── tft_model.py            # Temporal Fusion Transformer PyTorch model
    └── district_mappings.py    # Auxiliary dictionary for administrative district merges
```

---

## Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/AadityaChaturvedy/TerraYield-ML.git
   cd TerraYield-ML
   ```

2. **Set up a Virtual Environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Data Acquisition & Ingestion Pipeline

If you wish to harvest the datasets from scratch rather than using the processed CSV files, you can use the scripts in `data_ingestion/`. **You must configure your own credentials for these scripts**:

### 1. Yield Data Scraping & Boundary Harmonization
The yield pipeline crawls the government DESAgri APY Portal and then harmonizes historical boundaries.
* **Scrape Raw Yields**: You must enter your own browser session details. Run the script interactively, or pass them as command-line arguments:
  ```bash
  python data_ingestion/dataset_web_scrapper.py <XSRF-TOKEN> <laravel_session> <_token>
  ```
  *Get these cookie values from your browser's Developer Tools (Network tab) when requesting any crop report on the portal. This outputs raw yield tables into `data/raw/`.*

* **Apply Boundary Harmonization Weights**:
  Run the harmonization script to reallocate extensive variables (`Area`, `Production`) from post-split districts back onto stable historical GADM parent boundaries using the checked-in geometric area conversion weights (`weight_new_to_old`):
  ```bash
  python data_ingestion/apply_weights_to_exports.py
  ```
  *This scales extensive variables by normalized new-to-old geometric intersection weights, verifies 100% area and production conservation, recomputes yield as `Production / Valid_Area`, and writes harmonized CSV outputs to `data/processed/`.*

* **Clean Yield Outliers & Normalize Units**:
  Run the cleaning script to automatically drop empty seasonal columns, correct reporting errors/outliers, and normalize coconut yield units (convert from single nuts to thousands of nuts) to make the scales consistent for modeling:
  ```bash
  python data_ingestion/clean_crop_data.py
  ```
  *This modifies the processed files directly in `data/processed/`.*

### 2. Earth Engine Climate & Remote Sensing Extraction
The extraction scripts run on Google Earth Engine (GEE).
* **Setup GEE Authentication**:
  * You must have a Google Cloud Project with GEE enabled.
  * Set environment variables before running `data_ingestion/gee_climate_extraction.py`:
    ```bash
    export GEE_PROJECT="your-gcp-project-id"
    export GEE_USE_ASSET="true"   # optional; defaults to local GeoJSON
    export GEE_ASSET_ID="projects/${GEE_PROJECT}/assets/india_district_administered"
    ```
  * Place your harmonized district shapefile/GeoJSON at `data/raw/india_district_administered.geojson`.
* **Run Extraction Pipeline**:
  ```bash
  # 1. Extract ERA5 temperature and CHIRPS precipitation
  python data_ingestion/gee_climate_extraction.py
  
  # 2. Append MODIS NDVI and EVI bands (post-2000)
  python data_ingestion/add_modis_ndvi.py
  
  # 3. Append volumetric Soil Moisture Layer 1 & 2
  python data_ingestion/add_soil_moisture.py
  
  # 4. Impute pre-2000 MODIS values using district climatology
  python data_ingestion/impute_modis_ndvi.py
  ```

---

## Running the Yield Hindcasting Pipeline

To train and evaluate the hindcasting models under strict out-of-time chronological validation, place your processed CSV datasets in `data/processed/` and use the portability CLI:

### 1. Unified CLI (`train_crop.py`)
```bash
python train_crop.py [crop_profile] [options]
```

#### Core Command Options:
- `--data_path`: Optional path to custom crop yield CSV file.
- `--climate_path`: Optional path to custom GEE climate CSV file.
- `--neighbors_path`: Optional path to custom district neighbors JSON file.
- `--include_district`: Include mapped district boundaries as a categorical feature.
- `--include_ext_months`: Include May and October extended months climate data.
- `--include_soil_l1`: Include ERA5 Soil Moisture L1 feature.
- `--include_interactions`: Include engineered climate interaction features.
- `--include_yield_trend`: Include dynamic district-level yield trend slope feature.
- `--include_lag3`: Include a 3-year historical yield lag feature.
- `--include_phenology`: Enable dynamic phenological month alignment features.
- `--include_sensor_flag`: Include post-2000 satellite sensor boundary flags.
- `--no_yield_lags`: Disable all yield lag features for climate-only ablation experiments.
- `--output_json`: Optional path to save structured evaluation JSON results.

#### Kharif Rice Execution Examples:
* **Train Kharif Rice Canonical Model (Avg R² = 0.7449 ± 0.0439)**:
  ```bash
  PYTHONPATH=. python train_crop.py kharif_rice \
    --include_district --include_ext_months --include_soil_l1 --include_lag3
  ```
* **Train Kharif Rice with Sensor Harmonization Flag**:
  ```bash
  PYTHONPATH=. python train_crop.py kharif_rice \
    --include_district --include_ext_months --include_soil_l1 --include_lag3 --include_sensor_flag
  ```

#### Rabi Wheat Execution Example (`Avg R² = 0.8495 ± 0.0076`):
```bash
PYTHONPATH=. python train_crop.py rabi_wheat \
  --include_district --include_ext_months --include_soil_l1 --include_lag3
```

#### Regenerate Plots:
```bash
PYTHONPATH=. python shap_analysis.py --crop kharif_rice --output_dir plots
PYTHONPATH=. python generate_plots.py
```

---

### 2. Hyperparameter Tuning (`tune_rice_optuna.py`)
To run the Optuna hyperparameter optimization for Kharif Rice:
* **Fast Demo Mode** (30 trials CatBoost, 20 trials XGBoost, 20 trials LightGBM):
  ```bash
  PYTHONPATH=. python tune_rice_optuna.py
  ```
* **Full Tuning Mode** (100 trials CatBoost, 80 trials XGBoost, 80 trials LightGBM - replicates paper parameters):
  ```bash
  PYTHONPATH=. python tune_rice_optuna.py --full
  ```

---

## Ablation Studies & Statistical Visualizations

### A. Incremental Feature Engineering Ablation (Kharif Rice, Weighted Ensemble)

Exact unrounded values and deltas computed programmatically against Stage 0 (`results/ablation_waterfall_kharif_rice.csv`):

| Integration Stage | Feats | Avg R² | ΔR² vs S0 | Avg RMSE | Avg MAE | Fold 1 R² | Fold 2 R² | Fold 3 R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0: Baseline** (Jun–Sep Climate) | 74 | 0.7314 | +0.0000 | 0.4750 | 0.3414 | 0.7778 | 0.7306 | 0.6857 |
| **1: + District Mappings** | 75 | 0.7344 | +0.0031 | 0.4725 | 0.3386 | 0.7811 | 0.7268 | 0.6953 |
| **2: + Extended Months (May/Oct)** | 95 | 0.7349 | +0.0035 | 0.4720 | 0.3377 | 0.7801 | 0.7325 | 0.6920 |
| **3: + Soil Moisture L1** | 113 | 0.7377 | +0.0063 | 0.4698 | 0.3356 | 0.7809 | 0.7284 | 0.7038 |
| **4: + Interaction Features** | 120 | 0.7423 | +0.0109 | 0.4658 | 0.3329 | 0.7775 | 0.7461 | 0.7032 |
| **5: + Yield Trend Slope** | 121 | 0.7397 | +0.0083 | 0.4678 | 0.3346 | 0.7830 | 0.7380 | 0.6981 |
| **6: Canonical Production (+Lag3)** | 114 | **0.7449** | **+0.0135** | **0.4630** | **0.3308** | 0.7786 | 0.7608 | 0.6952 |
| **7: No-Yield-Lag (Stage 0 Climate-Only)** | 69 | 0.6037 | -0.1277 | 0.5779 | 0.4312 | 0.6571 | 0.5996 | 0.5542 |
| **8: No-Yield-Lag (Canonical Climate-Only)** | 108 | 0.6105 | -0.1209 | 0.5712 | 0.4325 | 0.6794 | 0.6291 | 0.5231 |

To run the incremental feature ablation study and regenerate the waterfall and variance partitioning figures:
```bash
PYTHONPATH=. python scratch/run_ablation_study.py
PYTHONPATH=. python generate_plots.py
```

| Ablation Waterfall | Error Distribution Over Time |
| :---: | :---: |
| ![Ablation Waterfall](plots/ablation_waterfall.png) | ![Error over Time](plots/residuals_distribution_over_time.png) |
| *Figure 14: Step-by-step performance waterfall.* | *Figure 15: Time-series showing wider error bounds for the 2022 crop season.* |

### B. Phenological Joyplot Progression & Network Collinearity

We evaluate monthly phenological stress progression and feature correlation structures:

| Joyplot Ridgeline | Feature Network Graph | Variance Partitioning |
| :---: | :---: | :---: |
| ![Ridgeline Plot](plots/phenological_stress_ridgeline.png) | ![Network Graph](plots/feature_collinearity_network.png) | ![Variance Partitioning](plots/variance_partitioning_donut.png) |
| *Figure 16: Joyplot showing phenological stress shifts.* | *Figure 17: Feature collinearity network (\|r\| > 0.65).* | *Figure 18: Donut chart showing partition of explained variance.* |

---

## How to Cite

If you use the TERRA pipeline, software, or model profiles in your research, please cite the code repository:

```bibtex
@software{terra_yield_ml_2026,
  author       = {Chaturvedy, Aaditya and Gururajan, Bhargavi},
  title        = {TerraYield-ML: Regional Crop Yield Hindcasting Engine (TERRA)},
  year         = {2026},
  version      = {1.1.0},
  url          = {https://github.com/AadityaChaturvedy/TerraYield-ML}
}
```

If you use the harmonized dataset panel, please cite the data release:

```bibtex
@dataset{chaturvedy_2026_terrayield_ml,
  author       = {Chaturvedy, Aaditya and Gururajan, Bhargavi},
  title        = {A Harmonized District-Level Crop Yield and Climatology Panel for India, 1997–2022},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.1.0},
  doi          = {10.5281/zenodo.21126177},
  url          = {https://doi.org/10.5281/zenodo.21126177}
}
```
