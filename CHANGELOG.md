# Changelog

All notable changes to the **TerraYield-ML (TERRA)** project will be documented in this file.

## [1.1.0] - 2026-11-30

### Added
- **Verified Results Index (`results/`)**: Added structured evaluation JSON/CSV artifacts including `master_results_index.json`, `pipeline_audit.json`, `all_crops_cv_results.json`, `harmonization_ablation_kharif_rice.json`, `ensemble_generalization_check.json`, `error_analysis_kharif_rice.json`, and `shap_feature_importance_kharif_rice.json`.
- **Deep Learning Benchmark (TFT)**: Added `train_tft.py` / `src/tft_model.py` and paired statistical significance tests (`results/tft_vs_ensemble_kharif_rice.json`; GBDT outperforms TFT with paired $t$-test $p = 3.43 \times 10^{-5}$, Wilcoxon $p = 8.23 \times 10^{-4}$).
- **Reproducible Plotting Suite**: Added `generate_plots.py`, `scratch/generate_methodology_figures.py`, `data/processed/india_states_soi.geojson`, and publication methodology figures (`plots/methodology_cv_protocol.png`, `plots/methodology_boundary_harmonization.png`).

### Changed
- **Boundary Harmonization & Mass Conservation**: Rebuilt all 15 harmonized crop panels via `data_ingestion/apply_weights_to_exports.py` using new-to-old geometric polygon intersection weights (`weight_new_to_old`), 108 canonical ingestion overrides across 29 states/UTs (242 crosswalk mappings), 100% area/production conservation (rel. err $< 10^{-6}$), and `clean_crop_data.py` threshold invalidation.
- **Anti-Leakage Methodology Fixes**: Fixed Optuna tuning to optimize validation folds only, enforced strictly causal expanding climate/yield means prior to merge, standardized sample standard deviation (`ddof=1`) across CV summaries, and enforced crop-specific fallback clipping thresholds.
- **Documentation Alignment**: Reconciled `README.md`, `data_descriptor.md`, and `data_dictionary.md` with the exact ingestion, masking (`MCD12Q1` on temperature and precipitation only), and new-to-old harmonization pipeline.

## [1.0.0] - 2026-06-23

### Added
- **Core Modeling Pipeline**: Standardized CLI (`train_crop.py`) supporting both the primary interpretable **XGBoost** model and a **Stacked Ensemble** (CatBoost + XGBoost + LightGBM).
- **Out-of-Time Chronological Validation**: Enforces temporal splits to eliminate data leakage and simulate true operational hindcasting.
- **Model Interpretability (SHAP)**: Added `shap_analysis.py` to generate and save SHAP beeswarm and feature importance plots.
- **Cropland Masking in GEE**: Integrated MODIS `MCD12Q1` cropland classification masking into the Earth Engine weather data aggregator (`gee_climate_extraction.py`).
- **Ensemble Weight Optimization**: Added `scratch/optimize_ensemble_weights.py` to run grid sweeps on out-of-fold validation predictions.
- **Imputation Validation**: Added `scratch/validate_ndvi_imputation.py` to validate pre-2000 MODIS climatology reconstruction against actual observed satellite pixels.
- **Version Pinning**: Staged exact versions in `requirements.txt` to prevent dependency breakage.

### Changed
- **Target Refit Logic**: Modified the final model fitting steps to use the average best iterations computed during chronological cross-validation folds instead of static values.
- **Unused Code Removal**: Integrated and utilized `cv_best_iters` in `train_crop.py` for model final training.
