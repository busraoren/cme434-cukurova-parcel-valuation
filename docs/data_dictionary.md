# Data dictionary: `regression_dataset.csv` (one row per listing / parcel)

Coordinate systems: `latitude`, `longitude` = WGS84 (EPSG:4326); `x`, `y` = UTM zone 36N (EPSG:32636, metres).
Raster features were resampled to a common 30 m grid and, except VIIRS and land cover, averaged over a 100 m disk around each point.

## Identity, location and target
| Column | Unit | Description / source |
|---|---|---|
| parcel_id | – | Pseudonymous ID (not the listing number); listing number/URL mapping is not public |
| latitude, longitude | degrees | Parcel location (read manually from the listing map) |
| x, y | m | UTM 36N coordinates |
| unit_tl_m2 | TL/m² | **Target (label):** fiyat_tl / area_m2 (asking price per m²) |

## Listing attributes
| Column | Unit | Description / source |
|---|---|---|
| imar | category | Zoning status (from the listing) |
| area_m2 | m² | Parcel area (from the listing) |
| kaks | – | Floor area ratio, KAKS/Emsal (from the listing; may be missing) |
| gabari | m | Maximum building height, gabari (from the listing; may be missing) |
| tapu | category | Title-deed type (from the listing) |
| yapi_var | evet / hayir / belirsiz | Whether a building exists on the parcel (from listing text and photos, manually) |
| mahalle | category | Neighbourhood (from the listing); used only for spatial cross-validation groups, not as a model input |

## Remote-sensing features (Google Earth Engine)
| Column | Unit | Source / resolution / period |
|---|---|---|
| ndvi | – | Sentinel-2 SR Harmonized, 10 m, median of 2026-09-01 to 2026-11-30 |
| ndbi | – | Sentinel-2 SR Harmonized, 10 m, same period |
| mndwi | – | Sentinel-2 SR Harmonized, 10 m, same period |
| viirs_ntl | nW/cm²/sr | NOAA VIIRS DNB monthly, ~500 m, mean of the last 12 months |
| elevation | m | SRTM, 30 m |
| slope | degrees | Derived from SRTM, 30 m |
| built_share | 0–1 | Dynamic World "built" probability, 10 m, mean of autumn 2026 |
| built_change_5y | 0–1 difference | built_share (autumn 2026) − built (autumn 2021), 10 m |
| tree_share | 0–1 | Dynamic World "trees", 10 m, autumn 2026 |
| crop_share | 0–1 | Dynamic World "crops", 10 m, autumn 2026 |
| landcover | category (0–8) | Dynamic World label (mode): 0 water, 1 trees, 2 grass, 3 flooded vegetation, 4 crops, 5 shrub, 6 built, 7 bare, 8 snow |

## Accessibility features (OpenStreetMap, computed in UTM 36N)
| Column | Unit | Description |
|---|---|---|
| dist_center | m | Straight-line distance to the Adana city centre |
| dist_main_road | m | Nearest main road (motorway, trunk, primary) |
| dist_second_road | m | Nearest secondary road (secondary, tertiary) |
| dist_bus_stop | m | Nearest bus stop (OSM `highway=bus_stop`) |
| dist_school | m | Nearest school / university / college |
| dist_hospital | m | Nearest hospital / clinic |
| dist_park | m | Nearest park / garden (0 if inside) |
| dist_water | m | Nearest water body / river / canal (0 if inside) |
| dist_mall | m | Nearest shopping mall |
| bina_30m_var | 0/1 | Is there an OSM building within 30 m |
| bina_sayisi_250m | count | Number of OSM buildings within 250 m |
