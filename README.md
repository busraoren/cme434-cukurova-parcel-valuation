# A GIS and ML-Based Land Parcel Valuation System for Decision Support

**Land parcel valuation for Çukurova district, Adana (Türkiye)**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24930868.svg)](https://doi.org/10.5281/zenodo.24930868)

| | |
|---|---|
| **Course** | CME434 Geographic Information Systems, Karabük University |
| **Group members** | Büşra Ören (2310213050) · Zeynep Büşra Yıldız (2310213255) |
| **Supervisor** | Dr. Öğr. Üyesi Sohaib K. M. Abujayyab |
| **Hosted system** | [Streamlit Community Cloud app](https://cme434-cukurova-parcel-valuation-hkhyvsnqjmxqwjvhvr7lg2.streamlit.app) |
| **Zenodo archive** | [10.5281/zenodo.24930868](https://doi.org/10.5281/zenodo.24930868) |

> **Disclaimer:** Results are guidance only and not an official appraisal by a licensed valuation expert.
> (Sonuçlar yalnızca yol göstericidir; lisanslı bir değerleme uzmanının resmî değerlemesi değildir.)

## Overview
The system estimates the unit price (TL/m²) of land parcels in Çukurova district, Adana, from **304 manually collected, geolocated
land listings**. Each listing point is enriched with remote-sensing features (Sentinel-2, VIIRS, SRTM, Dynamic World) and accessibility
features (OpenStreetMap). Spatial autocorrelation is tested with Global Moran's I and LISA; Random Forest, XGBoost, LightGBM and
HistGradientBoosting are compared with neighbourhood-blocked spatial cross-validation; the best model produces a 30 m value map of
the whole district. A Streamlit web GIS application supports buyers, valuation experts, municipalities and planners.

## Repository structure
```
streamlit_app.py            web application (entry point)
app_lib.py, app_config.py   application helpers and project information
app_data/                   local data layers used by the app (raster stack, OSM layers, model, grid features)
scripts/                    data preparation, training, mapping and analysis scripts (02 … 10) and shared modules
notebooks/                  Colab notebooks (GEE feature extraction, Moran/LISA, model development, SHAP)
data/public/                value_points.{csv,gpkg,shp}, regression_dataset.csv (NO raw listing identifiers)
docs/                       data_dictionary.md and data sources
outputs/                    model comparison tables, maps, SHAP figures
requirements.txt            app dependencies (requirements-colab.txt: training / data preparation)
```

## Reproducing the results
1. **Listings:** collected manually from public listing sites (no automated scraping); stored as `data/public/value_points.csv`.
2. **GEE features:** `scripts/02_gee_features.py` (needs a Google Earth Engine account) → 11 rasters.
3. **OSM layers:** `scripts/03_osm_features.py`.
4. **Raster stack:** `scripts/04_build_stack.py` (11 rasters → common 30 m grid, 100 m buffer mean).
5. **Model comparison:** `scripts/05_train_compare.py` → `regression_dataset.csv`, comparison tables, `model_package.joblib`.
6. **30 m value map:** `scripts/06_predict_grid.py`.
7. **App data:** `scripts/07_prepare_app_data.py` → `app_data/`.
8. **Spatial autocorrelation and SHAP:** `scripts/08_moran_lisa_shap.py` → Global Moran's I, LISA map, SHAP figures in `outputs/`.
9. **Sentinel-2 image:** `scripts/09_sentinel2_rgb.py` → true-colour image of the study area with its acquisition date (`outputs/sentinel2_rgb_cukurova.png`).
10. **Hyperparameter check:** `scripts/10_tune_models.py` → tuned HistGradientBoosting / LightGBM with nested spatial CV (`outputs/tuning_results.csv`); the deployed model keeps the settings of step 5.
11. **Run the app:** `pip install -r requirements.txt`, then `streamlit run streamlit_app.py`.

Training, map generation and the web application all use **the same feature code** (`scripts/features_local.py`). The running app calls
no external service (no Google Earth Engine, no online API); the online basemap is an optional background only.

## Data and privacy
- Raw listing identifiers (listing number, URL, seller information) are **not** included in this repository or the Zenodo archive.
  Only the variables the model needs (coordinates, price, area, zoning, date, title-deed type, FAR/KAKS, building height/gabari) are
  published under a pseudonymous `parcel_id`. The mapping to listing numbers and URLs is kept in a private appendix of the report.
- Listings were collected **manually**, respecting each site's terms of use.
- Vector layers and basemap © OpenStreetMap contributors (ODbL).

## Limitations
Small sample (304 listings); asking prices are not transaction prices; some features have a coarse (500 m) resolution; the model is valid
for Çukurova district only. Details are in the app's "About" page and in the report.

## License
Code: MIT. Data: for use within this project with attribution.
