"""
07_prepare_app_data.py  -  web uygulamasının ihtiyaç duyduğu TÜM dosyaları app_data/ klasöründe toplar.
Uygulama çalışırken Google/Earth Engine/OSM servisi çağrılmaz; her şey bu klasörden okunur.

Çıktılar (app_data/):
  features_stack_30m.tif   ilçeye kırpılmış raster yığını (11 bant)
  osm_layers.gpkg          OSM vektör katmanları
  grid_features_60m.parquet  60 m ızgara hücrelerinin özellikleri (senaryolar ve haritalar için)
  listings_base.csv        ilanlar (herkese açık değişkenler + özellikler + çapraz doğrulama tahmini)
  study_area.geojson       ilçe sınırı
  model_package.joblib     eğitilmiş model (v1)
  model_comparison.csv     model karşılaştırma tablosu
  meta.json                sürüm/tarih/ızgara bilgisi
"""
import os, json, shutil, datetime
from pathlib import Path
import numpy as np, pandas as pd, joblib, rasterio, shapely, sklearn
import geopandas as gpd
from rasterio.windows import from_bounds, Window
import features_local as fl

APP = Path(os.environ.get('APP_DATA', fl.PROJECT_DIR / 'app_data'))
GRID_RES = 60
APP.mkdir(parents=True, exist_ok=True)

pkg = joblib.load(fl.OUT_DIR / 'model_package.joblib')
poly = gpd.read_file(fl.STUDY_GPKG).to_crs(fl.CRS).geometry.union_all()
minx, miny, maxx, maxy = poly.bounds

# 1) raster yığınını ilçeye kırp
with rasterio.open(fl.STACK_TIF) as s:
    win = from_bounds(minx - 600, miny - 600, maxx + 600, maxy + 600, s.transform).round_offsets().round_lengths()
    win = win.intersection(Window(0, 0, s.width, s.height))      # raster sınırının dışına taşmasın (taşarsa görüntü kayar)
    arr = s.read(window=win)
    tr = s.window_transform(win)
    desc = list(s.descriptions)
stack_out = APP / 'features_stack_30m.tif'
with rasterio.open(stack_out, 'w', driver='GTiff', height=arr.shape[1], width=arr.shape[2],
                   count=arr.shape[0], dtype='float32', crs=fl.CRS, transform=tr, nodata=np.nan,
                   compress='deflate', predictor=3, tiled=True) as d:
    for i in range(arr.shape[0]):
        d.write(arr[i], i + 1)
        d.set_band_description(i + 1, desc[i])
print(f'Raster yığını kırpıldı: {stack_out.stat().st_size / 1e6:.1f} MB')
_t = pd.read_csv(fl.POINTS_CSV, encoding='utf-8-sig')
_a = fl.sample_stack(_t['x'], _t['y'], fl.STACK_TIF)
_b = fl.sample_stack(_t['x'], _t['y'], stack_out)
_diff = np.nanmax(np.abs(_a.values - _b.values))
assert (np.isnan(_a.values) == np.isnan(_b.values)).all() and _diff < 1e-6, f'Kırpılmış yığın orijinalden farklı! maks fark={_diff}'
print('Doğrulama: kırpılmış yığın, ilan noktalarında orijinalle birebir aynı.')

# 2) OSM ve model
shutil.copy(fl.OSM_GPKG, APP / 'osm_layers.gpkg')
shutil.copy(fl.OUT_DIR / 'model_package.joblib', APP / 'model_package.joblib')
shutil.copy(fl.OUT_DIR / 'model_comparison_v2.csv', APP / 'model_comparison.csv')

# 3) ilçe sınırı (WGS84, sadeleştirilmiş)
simp = poly.simplify(20)
gpd.GeoSeries([simp], crs=fl.CRS).to_crs('EPSG:4326').to_file(APP / 'study_area.geojson', driver='GeoJSON')

# 4) ilanlar: herkese açık değişkenler + özellikler + çapraz doğrulama tahmini
reg = pd.read_csv(fl.POINTS_CSV.parent / 'regression_dataset.csv')
vp = pd.read_csv(fl.POINTS_CSV, encoding='utf-8-sig')[['parcel_id', 'ilan_tarihi', 'fiyat_tl']]
oof = pd.read_csv(fl.OUT_DIR / 'model_oof_predictions_v2.csv')
col = f"{pkg['config']}|{pkg['algorithm']}"
lst = (reg.merge(vp, on='parcel_id', how='left')
          .merge(oof[['parcel_id', col]].rename(columns={col: 'pred_oof'}), on='parcel_id', how='left'))
lst.to_csv(APP / 'listings_base.csv', index=False, encoding='utf-8-sig')
print('İlan sayısı:', len(lst))

# 5) 60 m ızgara (ilçe içi) ve özellikleri
x0, y0 = np.floor(minx / GRID_RES) * GRID_RES, np.ceil(maxy / GRID_RES) * GRID_RES
W, H = int(np.ceil((maxx - x0) / GRID_RES)), int(np.ceil((y0 - miny) / GRID_RES))
rr, cc = np.mgrid[0:H, 0:W]
xc = (x0 + (cc + 0.5) * GRID_RES).ravel()
yc = (y0 - (rr + 0.5) * GRID_RES).ravel()
shapely.prepare(poly)
inside = shapely.contains_xy(poly, xc, yc)
xc, yc, rr, cc = xc[inside], yc[inside], rr.ravel()[inside], cc.ravel()[inside]
feat = fl.all_features(xc, yc, stack=stack_out)
ok = feat[fl.RASTER_BANDS].notna().all(axis=1).values
feat = feat[ok].reset_index(drop=True)
lon, lat = fl.Transformer.from_crs(fl.CRS, 'EPSG:4326', always_xy=True).transform(xc[ok], yc[ok])
grid = pd.concat([pd.DataFrame({'x': xc[ok], 'y': yc[ok], 'row': rr[ok], 'col': cc[ok], 'lat': lat, 'lon': lon}),
                  feat], axis=1)
grid[fl.RASTER_BANDS + fl.OSM_COLS] = grid[fl.RASTER_BANDS + fl.OSM_COLS].astype('float32')
grid.to_parquet(APP / 'grid_features_60m.parquet', index=False)
print(f'60 m ızgara: {len(grid):,} hücre ({(APP / "grid_features_60m.parquet").stat().st_size / 1e6:.1f} MB)')

meta = {
    'prepared_at': datetime.datetime.now().isoformat(timespec='seconds'),
    'sklearn_version': sklearn.__version__,
    'crs': fl.CRS,
    'grid': {'res': GRID_RES, 'x0': float(x0), 'y0': float(y0), 'W': W, 'H': H},
    'model': {'version': pkg['version'], 'algorithm': pkg['algorithm'], 'config': pkg['config'],
              'trained_at': pkg['trained_at'], 'n_train': pkg['n_train'], 'cv_metrics': pkg['cv_metrics']},
}
(APP / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
tot = sum(f.stat().st_size for f in APP.iterdir()) / 1e6
print(f'app_data hazır: {APP}  (toplam {tot:.1f} MB)')
