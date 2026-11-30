## Title

**A Harmonized District-Level Crop Yield and Climatology Panel for India, 1997–2022**

---

## Abstract

District-level crop yield estimation in India is constrained by two persistent data challenges: administrative boundary instability, with over 120 new districts created between 1997 and 2022, and the misalignment of climate and satellite predictors with these shifting administrative units. We present a harmonized, analysis-ready panel dataset that resolves both issues, combining Directorate of Economics and Statistics (DESAgri) crop yield records for 15 major crops with monthly ERA5-Land reanalysis, CHIRPS precipitation, and MODIS vegetation indices, aggregated to a consistent set of 666 Indian districts over a 26-year period. Historical district splits and renames were reconciled to stable parent boundaries using new-to-old geometric polygon intersection area weighting, and temperature and precipitation variables were cropland-masked using annual MODIS land-cover classification (2001–2022, with the 2001 layer used as fallback for 1997–2000) to isolate agriculturally relevant signals (soil moisture and MODIS vegetation indices were extracted as unmasked district-polygon means). The dataset is released with a fully documented boundary crosswalk, a data dictionary, and validation evidence confirming key-matching integrity and baseline predictive usability, intended to support reproducible research in agricultural remote sensing, climate risk modeling, and crop yield hindcasting/nowcasting for India.

---

## 1. Background & Summary

Accurate and localized crop yield data is essential for food security monitoring, agricultural policy planning, and weather-index insurance design. In India, district-level crop statistics are compiled annually by state governments under the Directorate of Economics and Statistics (DESAgri) and published via the Area, Production, and Yield (APY) Portal. While these records span several decades, their utility for machine learning and climate-risk research is limited by two major bottlenecks:

1. **Administrative boundary changes.** Over 120 new districts were carved out of older parent districts between 1997 and 2022, creating sharp artificial discontinuities in area and production time series that are frequently mishandled or ignored in downstream analyses.
2. **Missing spatial-temporal alignment.** Environmental predictors — reanalysis weather and satellite vegetation indices — are rarely aggregated to match the shifting administrative boundaries of the underlying crop reporting units, producing spatial mismatches that degrade both descriptive and predictive analysis.

The TerraYield-ML dataset resolves these challenges by providing a harmonized, district-level spatio-temporal crop yield panel matched with monthly-aggregated climatological variables for 666 districts in India across 26 years (1997–2022). Post-split districts were reconciled to stable historical parent boundaries using normalized geometric polygon intersection area weights. Meteorological variables were spatially aggregated using Google Earth Engine (GEE), with temperature and precipitation cropland-masked via annual MODIS MCD12Q1 layers (2001–2022, 2001 fallback for 1997–2000) and soil moisture and MODIS NDVI/EVI extracted as unmasked district means. The result is a clean, ready-to-use, publicly documented dataset designed to support agricultural hindcasting and nowcasting research, and more broadly any study requiring a stable long-run administrative panel for India.

This dataset was developed as part of the TerraYield modeling framework (Chaturvedy & Gururajan, in preparation), which uses this panel to benchmark district-level yield prediction under anti-leakage chronological validation. This Data Descriptor documents the underlying panel independently and in full, including the complete boundary harmonization crosswalk and validation evidence not previously disclosed in that companion work, to support reuse by the broader research community beyond the original modeling application.

---

## 2. Methods

The data integration pipeline consists of three components: agricultural yield collection, boundary harmonization, and cropland-masked climate extraction.

```
                              [ DESAgri APY Portal ]
                                         │
                                         ▼
                            [ Raw District Yields ]
                                         │
                                         ▼
                      [ District Boundary Harmonization ]
                     (Reallocated to Stable Parent Boundaries)
                                         │
                                         ▼
                         [ Harmonized Yield Data (15 Crops) ]
                                         │
                                         ▼
                       [ Cropland-Masked GEE Aggregation ]
                         (ERA5-Land, CHIRPS, MODIS)
                                         │
                                         ▼
                            [ Inner Join on Keys ]
                                         │
                                         ▼
                            [ TerraYield-ML Panel ]
```

### 2.1. Agricultural Yield Data and Boundary Harmonization

Crop area, production, and yield records were collected from the DESAgri APY portal for 15 major crops: rice, wheat, maize, groundnut, soyabean, cotton (lint), arhar (pigeon pea/tur), potato, onion, tobacco, sugarcane, banana, ginger, turmeric, and coconut.

In the raw DESAgri exports, `-1.0` sentinels mark missing observations and autumn columns appear under the legacy typo `Autum_*`. The ingestion script (`data_ingestion/apply_weights_to_exports.py`) first normalizes column names (`Autum_*` to `Autumn_*`) and replaces `-1.0` with `NaN`. Because new districts were carved out across the 1997–2022 period, all district identifiers are resolved onto the 666 canonical GADM parent boundaries (`NAME_1`, `NAME_2`) using curated spelling/rename overrides (`RAW_DISTRICT_OVERRIDES`) and area weights (`weight_new_to_old`) from `clean_india_district_conversion_weights.csv` (post-2021 splits are assigned to their historical GADM parent district).

Extensive quantities (`Area`, `Production`) are multiplied by their reallocation weight and summed per `(Crop_Name, State, District, Year)` (`min_count=1`), yielding strictly unique `(State, District, Year)` rows while conserving 100.00% of crop area and production. `Yield` is recomputed as `Production / Valid_Area`, where `Valid_Area` counts only records with non-null `Production` so partially missing rows do not dilute yield while preserving full area totals. Finally, `data_ingestion/clean_crop_data.py` converts coconut production and yield from single nuts to thousand nuts (and thousand nuts/ha), invalidates reporting spikes exceeding crop-specific `YIELD_THRESHOLDS` in `src/config.py` (e.g., `10.0` t/ha for rice and wheat, `8.0` t/ha for arhar, `15.0` t/ha for cotton lint, `250.0` t/ha for sugarcane), and drops completely empty seasonal columns.

The boundary crosswalk (`data/processed/district_name_mappings.csv`, Section 3.3) records every non-identity state/district normalization and fractional reallocation weight applied across the 15 raw crop exports.

### 2.2. Google Earth Engine Climate Ingestion

Climate and remote sensing predictors were extracted over Google Earth Engine (GEE):

- **Precipitation**: Monthly precipitation sums aggregated from the UCSB CHIRPS Daily (v2.0) dataset at ~5.5 km resolution.
- **Temperature**: Monthly mean 2-meter air temperature aggregated from the ECMWF ERA5-Land Monthly Aggregated reanalysis dataset (~9 km resolution), converted from Kelvin to Celsius.
- **Soil moisture**: Volumetric soil water content for Layer 1 (0–7 cm) and Layer 2 (7–28 cm), extracted from ERA5-Land.
- **Vegetation indices**: NDVI and EVI bands aggregated from the MODIS MOD13A1 (v061) 16-day composite product at 500 m resolution, scaled by the standard MODIS factor of 10⁻⁴.

To isolate agriculturally relevant weather signal for temperature and precipitation (`data_ingestion/gee_climate_extraction.py`), a spatial cropland mask was applied using the annual MODIS MCD12Q1 (v061) land cover product (2001–2022, with the 2001 layer used as a fallback for 1997–2000). Only pixels classified as Croplands (IGBP Class 12) or Cropland/Natural Vegetation Mosaics (IGBP Class 14) were included in the temperature and precipitation district means (exported jointly at a 5,566 m reduction scale). Soil moisture (`add_soil_moisture.py`, 9 km scale) and MODIS vegetation indices (`add_modis_ndvi.py`, 10 km scale) were extracted separately as unmasked district-polygon means. District geometries were simplified at a 0.01° tolerance in GEE to meet API payload limits.

Vegetation index data for the pre-MODIS era (1997–1999, before MODIS sensor availability from February 2000) were backfilled using the district-level climatological average computed from the observed 2000–2022 record. This period should be treated by users as a synthetic baseline rather than an independent satellite observation, and is flagged accordingly (see Usage Notes, Section 5).

---

## 3. Data Records

The complete dataset is deposited on Zenodo [DOI: 10.5281/zenodo.21126177](https://doi.org/10.5281/zenodo.21126177) as a self-contained folder structure.

### 3.1. Crop Yield CSVs

Fifteen individual files named `crop_{crop_name}_season_year_wide_harmonized.csv` store the area, production, and yield records for each crop. Columns include:

- `Crop_Name`: Crop identifier string.
- `State`, `District`: Harmonized administrative keys, consistent across all files in the dataset.
- `Year`: Harvesting year (1997–2022).
- `{Season}_Area`, `{Season}_Production`, `{Season}_Yield`: Seasonal metrics, where `{Season}` corresponds to the crop's relevant cropping season(s) (Kharif, Rabi, Autumn, or Year-round as applicable). Yield is reported in tonnes/hectare, with the exception of coconut, reported in thousand nuts/hectare.

Missing records (administrative non-reporting) are represented as empty/NaN cells, not sentinel values.

### 3.2. Climate Panel CSV

The wide-format file `district_climate_data_1997_2022.csv` contains monthly climate records for all districts in the harmonized panel. Columns are prefixed by a sequential month index from `0` (January 1997) through `311` (December 2022), where month index *m* for calendar year *Y* and calendar month *M* (1–12) is computed as *m* = (*Y* − 1997) × 12 + (*M* − 1):

- `{m}_Precip_Sum`: Monthly precipitation sum (mm).
- `{m}_Temp_Mean`: Monthly mean 2-meter air temperature (°C).
- `{m}_Soil_L1`, `{m}_Soil_L2`: Volumetric soil moisture, layers 1 and 2 (m³/m³).
- `{m}_NDVI`, `{m}_EVI`: MODIS vegetation indices (computed for the June–September calendar window only, across all districts regardless of locally grown crop (not limited to Kharif-cropped areas); scaled by 0.0001).

### 3.3. Boundary Crosswalk CSV

The file `data/processed/district_name_mappings.csv` documents every non-identity boundary mapping and spelling reconciliation applied across all 15 raw crop files (242 entries):

- `raw_state`, `raw_district`: Original state and district strings as they appear in the raw DESAgri yield exports.
- `harmonized_state`, `harmonized_district`: Canonical administrative keys matching `NAME_1` and `NAME_2` in `district_climate_data_1997_2022.csv` and `district_neighbors.json`.
- `weight`: Area reallocation weight (`1.0` for 1:1 renames, spelling variants, and single-parent splits; fractional `weight_new_to_old` summing to `1.0` per split district for multi-parent splits).
- `mapping_source`: Resolution path applied — `override_canonical` (96 entries), `area_weight` (81 entries), `case_normalization` (53 entries), or `override_then_area_weight` (12 entries).

### 3.4. Data Dictionary

`data_dictionary.md` provides a complete column-level reference across all files, including units, source datasets, temporal coverage, and the GEE month-indexing convention described in Section 3.2.

---

## 4. Technical Validation

### 4.1. Key Harmonization Validation

To verify boundary mapping correctness, every distinct `(State, District)` key in the yield datasets was matched against the climate panel (`district_climate_data_1997_2022.csv`) and spatial adjacency graph (`district_neighbors.json`). Prior to harmonization, direct merges using raw district names achieved row match rates between 76.72% (`coconut`) and 87.61% (`tobacco`) due to unreconciled splits, renames, state reorganizations, and spelling variants. Following harmonization, inner joins on `State` and `District` achieve a 100.00% match rate against both the climate panel and neighbor graph across all 15 crop files.

Mass conservation and key uniqueness were verified programmatically after aggregation (`results/pipeline_audit.json`). Reallocating split districts back to canonical parent boundaries consolidates split district-year rows (for example, rice consolidates from 15,211 raw rows across 730 raw district keys to 14,898 harmonized rows across 649 canonical district keys), leaving zero duplicate `(State, District, Year)` records and conserving 100.00% of reported crop area and production (maximum relative conservation error $\le 2.20 \times 10^{-16}$ across all 15 crops).

Spot checks on newly mapped districts confirm the joined climate fields match physical geography. For example, `Leh ladakh` (mapped from Jammu & Kashmir and Ladakh to the canonical `Leh (Ladakh)` key) returns a June 2010 mean temperature of −4.75 °C, consistent with its high-altitude cold-desert climate. `Biswanath` and `Majuli` (Assam), districts carved out of `Sonitpur` and `Jorhat` in 2015–2016, are reallocated to their historical parents and inherit matching climate and adjacency keys verified against `clean_india_district_conversion_weights.csv` and `district_neighbors.json`.

### 4.2. Dataset Usability Validation

As a usability check confirming that the joined dataset supports downstream modeling, Gradient Boosted Decision Trees were evaluated on the harmonized Kharif rice panel (`n = 9,030` district-years, 2000–2022, 114 features) under three out-of-time chronological folds (test windows 2017–2018, 2019–2020, and 2021–2022; `results/train_crop_kharif_rice.json`). CatBoost achieves sample mean $R^2 = 0.744 \pm 0.045$ ($\text{RMSE} = 0.463\text{ t/ha}$), and the Weighted Ensemble (80% CatBoost / 10% XGBoost / 10% LightGBM) achieves $R^2 = 0.745 \pm 0.044$ ($\text{RMSE} = 0.463\text{ t/ha}$). Detailed multi-crop benchmarking, ablations, and validation comparisons are documented in `README.md` and the companion modeling manuscript (Chaturvedy & Gururajan, in preparation).

### 4.3. Sentinel and Missing-Value Handling Validation

The raw DESAgri exports encoded missing observations with a `-1.0` sentinel. Automated post-cleaning assertions in `data_ingestion/clean_crop_data.py` verify across all 15 harmonized files that zero `-1.0` sentinels remain, zero duplicate `(State, District, Year)` keys exist, and all non-null numerical quantities are non-negative and within crop-specific physical thresholds (`arhar_tur <= 8.0`, `cotton_lint <= 15.0`, `rice <= 10.0`, `wheat <= 10.0`, etc.), logged in `results/pipeline_audit.json`.

---

## 5. Usage Notes

- **Merging yield and climate data**: The climate panel is stored in wide format, with each row representing one district and columns representing sequential monthly indices. To join a given crop-year yield record to its corresponding climate variables, compute the month index using the formula in Section 3.2, or run `demo_load.py` as a reference implementation.
- **ERA5-Land island land-sea mask**: In `district_climate_data_1997_2022.csv`, two small coastal/island units — `Diu` (Daman and Diu) and `Lakshadweep` — contain 1,872 `NaN` cells across all 312 months for 2m air temperature and soil moisture because ERA5-Land masks small oceanic islands as sea. Neither unit has crop yield records in the 15 DESAgri crop panels, so inner joins exclude them cleanly.
- **Pre-2000 vegetation index caveat**: NDVI/EVI values for 1997–1999 are climatological backfills rather than observed satellite measurements (Section 2.2). Analyses spanning this period should treat 1997–1999 vegetation indices as a synthetic baseline or filter/flag records with `Year >= 2000`.
- **Missing shapefile**: The district boundary shapefile (`india_district_administered.geojson`) used for GEE raster extraction is excluded from this release due to size considerations; simplified district polygons remain embedded in the `.geo` column of `district_climate_data_1997_2022.csv`. Users reproducing raw GEE extraction must supply an equivalent district boundary asset, while downstream tabular merges and boundary crosswalks work directly with the released CSVs.
- **Recommended validation scheme for downstream modeling**: Predictive modeling on this panel should use chronological out-of-time validation rather than random k-fold cross-validation, which leaks spatial and temporal structure across adjacent districts and years (`0.826` random 5-fold CV vs. `0.745` chronological CV on Kharif rice).

---

## 6. Code & Data Availability

The full data ingestion, boundary harmonization, and modeling pipeline is available at https://github.com/AadityaChaturvedy/TerraYield-ML. Key pipeline scripts and audit files include:

- `data_ingestion/apply_weights_to_exports.py` — DESAgri normalization, area-weighted parent reallocation, and aggregation
- `data_ingestion/clean_crop_data.py` — coconut unit normalization, `YIELD_THRESHOLDS` outlier clipping, and integrity checks
- `data_ingestion/gee_climate_extraction.py` — GEE climate and satellite variable extraction (requires user-supplied GCP project and district boundary asset)
- `src/district_mappings.py` — auxiliary district mapping lookup used in feature loading
- `demo_load.py` — minimal reference script for loading and merging the released yield and climate panels
- `results/pipeline_audit.json` — per-crop mass conservation, key-matching, and outlier-clipping audit report

### Licensing
- **Code**: All processing and pipeline code is licensed under the open-source **MIT License**.
- **Data**: The harmonized dataset panel, standalone crosswalk, and data dictionary are released under the **Creative Commons Attribution 4.0 International License (CC-BY-4.0)**, allowing free reuse and redistribution with appropriate academic attribution.

---

## Acknowledgements

The authors acknowledge the Directorate of Economics and Statistics (DES), Department of Agriculture and Farmers Welfare, Ministry of Agriculture and Farmers Welfare, Government of India, as the primary source of crop area, production, and yield data via the Area, Production, and Yield (APY) Portal (data.desagri.gov.in), released under the Government Open Data License – India (GODL-India).

We also acknowledge the Copernicus Climate Change Service (C3S) Climate Data Store (CDS) for the ERA5-Land reanalysis dataset; the Climate Hazards Center (CHC) at the University of California, Santa Barbara, for the CHIRPS precipitation dataset; and the NASA Land Processes Distributed Active Archive Center (LP DAAC) for the MODIS land cover and vegetation index datasets. This dataset contains modified Copernicus Climate Change Service information [2026].

---

## Author Contributions

A.C. designed and implemented the boundary harmonization pipeline, GEE data extraction, and dataset validation, and wrote the manuscript. B.G. supervised the project, contributed to the validation framework design, and reviewed the final manuscript.

---

## Competing Interests

The authors declare no competing interests.
