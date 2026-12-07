"""
06_predict_grid.py  -  Çukurova için 30 m değer haritası (referans parsel için TL/m²) ve fiyat endeksi (medyan = 100).

Haritalar ilan noktaları için değil, ilçenin her 30 m'lik hücresi için üretilir; tamamen yerel dosyalardan hesaplanır.
Referans parsel: 500 m², hisseli tapu, yapı yok. İmar durumu REF_IMAR listesindeki her biri için ayrı harita çıkar.
"""
import numpy as np, pandas as pd, joblib, rasterio, shapely
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import features_local as fl

REF_IMAR = ['Konut', 'Tarla']
pkg = joblib.load(fl.OUT_DIR / 'model_package.joblib')
model, num, cat = pkg['model'], pkg['num_features'], pkg['cat_features']

poly = gpd.read_file(fl.STUDY_GPKG).to_crs(fl.CRS).geometry.union_all()
shapely.prepare(poly)
with rasterio.open(fl.STACK_TIF) as s:
    tr, H, W = s.transform, s.height, s.width
rows, cols = np.mgrid[0:H, 0:W]
xc = (tr.c + (cols + 0.5) * tr.a).ravel()
yc = (tr.f + (rows + 0.5) * tr.e).ravel()
inside = shapely.contains_xy(poly, xc, yc)
xc, yc = xc[inside], yc[inside]
print(f'İlçe içindeki 30 m hücre sayısı: {len(xc):,}')

feat = fl.all_features(xc, yc)
ok = feat[fl.RASTER_BANDS].notna().all(axis=1).values
feat, xc, yc = feat[ok].reset_index(drop=True), xc[ok], yc[ok]
feat['landcover'] = feat['landcover'].round().astype(int).astype(str)
idx_flat = (np.floor((yc - tr.f) / tr.e).astype(int) * W + np.floor((xc - tr.c) / tr.a).astype(int))

fl.OUT_DIR.mkdir(parents=True, exist_ok=True)
for imar in REF_IMAR:
    X = feat.copy()
    for k, v in pkg['reference_parcel'].items():
        X[k] = v
    X['imar'] = imar
    if 'mahalle' in cat:
        X['mahalle'] = 'Diğer'
    pred = np.maximum(model.predict(X[num + cat]), 0)
    grid = np.full(H * W, np.nan, np.float32)
    grid[idx_flat] = pred
    grid = grid.reshape(H, W)
    index = grid / np.nanmedian(grid) * 100
    prof = dict(driver='GTiff', height=H, width=W, count=1, dtype='float32', crs=fl.CRS, transform=tr,
                nodata=np.nan, compress='deflate', predictor=3, tiled=True)
    for name, arr in (('tl_m2', grid), ('index', index)):
        with rasterio.open(fl.OUT_DIR / f'land_value_{imar}_{name}_30m.tif', 'w', **prof) as d:
            d.write(arr.astype('float32'), 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    vmax = np.nanpercentile(grid, 98)
    im = ax.imshow(grid, cmap='viridis', vmax=vmax,
                   extent=(tr.c, tr.c + W * tr.a, tr.f + H * tr.e, tr.f))
    fig.colorbar(im, ax=ax, label='Estimated land value (TL/m²)')
    ax.set_title(f'Çukurova, Adana - estimated land value (reference parcel: {imar}, 500 m²)\nModel: {pkg["algorithm"]}, {pkg["version"]}, {pkg["trained_at"][:10]}')
    ax.set_xlabel('X (m, UTM 36N)'); ax.set_ylabel('Y (m)')
    fig.savefig(fl.OUT_DIR / f'land_value_map_{imar}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'{imar}: medyan {np.nanmedian(grid):.0f} TL/m², %5-%95: {np.nanpercentile(grid, 5):.0f}-{np.nanpercentile(grid, 95):.0f}')
print('Bitti. Çıktılar:', fl.OUT_DIR)
