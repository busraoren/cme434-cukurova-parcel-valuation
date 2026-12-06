# Veri sözlüğü: `regression_dataset.csv` (her satır bir ilan / parsel)

Koordinat sistemleri: `latitude`, `longitude` = WGS84 (EPSG:4326); `x`, `y` = UTM 36N (EPSG:32636, metre).
Raster özellikler 30 m ortak ızgaraya indirgenmiş ve (VIIRS ve arazi örtüsü hariç) nokta çevresindeki 100 m'lik disk üzerinden ortalaması alınmıştır.

## Kimlik, konum ve hedef
| Sütun | Birim | Açıklama / kaynak |
|---|---|---|
| parcel_id | – | Rumuz (ilan numarası değil); İlan No/URL eşleşmesi herkese açık değildir |
| latitude, longitude | derece | Parsel merkez konumu (ilan haritasından el ile) |
| x, y | m | UTM 36N koordinatları |
| unit_tl_m2 | TL/m² | **Hedef (label):** fiyat_tl / area_m2 |

## İlan ayrıntıları
| Sütun | Birim | Açıklama / kaynak |
|---|---|---|
| imar | kategori | İmar durumu (ilandan) |
| area_m2 | m² | Parsel alanı (ilandan) |
| kaks | – | KAKS / Emsal (ilandan; eksik olabilir) |
| gabari | m | Gabari (ilandan; eksik olabilir) |
| tapu | kategori | Tapu durumu (ilandan) |
| yapi_var | evet / hayir / belirsiz | Parselde yapı olup olmadığı (ilan metni ve fotoğrafından el ile) |
| mahalle | kategori | Mahalle (ilandan); yalnızca mekânsal çapraz doğrulama grupları için kullanılır, modele girmez |

## Uzaktan algılama özellikleri (Google Earth Engine)
| Sütun | Birim | Kaynak / çözünürlük / dönem |
|---|---|---|
| ndvi | – | Sentinel-2 SR Harmonized, 10 m, 01.09–30.11.2026 medyan |
| ndbi | – | Sentinel-2 SR Harmonized, 10 m, aynı dönem |
| mndwi | – | Sentinel-2 SR Harmonized, 10 m, aynı dönem |
| viirs_ntl | nW/cm²/sr | NOAA VIIRS DNB aylık, ~500 m, son 12 ay ortalaması |
| elevation | m | SRTM, 30 m |
| slope | derece | SRTM'den türetilmiş, 30 m |
| built_share | 0–1 | Dynamic World "built" olasılığı, 10 m, 2026 güzü ortalaması |
| built_change_5y | 0–1 fark | built_share (2026 güzü) − built (2021 güzü), 10 m |
| tree_share | 0–1 | Dynamic World "trees", 10 m, 2026 güzü |
| crop_share | 0–1 | Dynamic World "crops", 10 m, 2026 güzü |
| landcover | kategori (0–8) | Dynamic World etiketi (mod): 0 su, 1 ağaç, 2 çim, 3 sulak, 4 ekin, 5 çalı, 6 yapı, 7 çıplak, 8 kar |

## Erişilebilirlik özellikleri (OpenStreetMap, UTM 36N'de hesaplanır)
| Sütun | Birim | Açıklama |
|---|---|---|
| dist_center | m | Adana şehir merkezine kuş uçuşu uzaklık |
| dist_main_road | m | En yakın ana yol (motorway, trunk, primary) |
| dist_second_road | m | En yakın ikincil yol (secondary, tertiary) |
| dist_bus_stop | m | En yakın otobüs durağı (OSM `highway=bus_stop`) |
| dist_school | m | En yakın okul / üniversite / kolej |
| dist_hospital | m | En yakın hastane / klinik |
| dist_park | m | En yakın park / bahçe (içindeyse 0) |
| dist_water | m | En yakın su yüzeyi / nehir / kanal (içindeyse 0) |
| dist_mall | m | En yakın AVM |
| bina_30m_var | 0/1 | 30 m içinde OSM binası var mı |
| bina_sayisi_250m | adet | 250 m yarıçapta OSM bina sayısı |
