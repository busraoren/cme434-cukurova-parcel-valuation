"""
features_local.py  -  ORTAK özellik çıkarma kodu

Eğitimde, değer haritasında ve web uygulamasında AYNI fonksiyonlar kullanılır. Böylece modelin eğitimde
gördüğü özellikler ile uygulamada hesaplanan özellikler birbirinden farklı olmaz. Uygulama çalışırken
Google Earth Engine veya başka dış servis çağrılmaz: her şey yerel dosyalardan hesaplanır.

Girdiler (yerel dosyalar):
  * features_stack_30m.tif : 11 bantlı, 30 m'ye hizalanmış raster yığını (04_build_stack.py üretir)
  * osm_layers.gpkg        : OSM vektör katmanları (03_osm_features.py üretti)
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from scipy.ndimage import convolve
from scipy.spatial import cKDTree
import geopandas as gpd
import shapely
from pyproj import Transformer

CRS = 'EPSG:32636'
RES = 30                   # m, ortak ızgara çözünürlüğü
BUFFER_M = 100             # m, GEE'deki 100 m tampon ortalamasının karşılığı
CENTER_LATLON = (36.9990, 35.3130)   # Adana şehir merkezi (enlem, boylam): Google Maps'te doğrulayın

PROJECT_DIR = Path(os.environ.get('PROJECT_DIR', '/content/drive/MyDrive/gis/proje'))
GEE_DIR = Path(os.environ.get('GEE_DIR', '/content/drive/MyDrive/GEE_export'))
OSM_GPKG = Path(os.environ.get('OSM_GPKG', PROJECT_DIR / 'outputs' / 'osm_layers.gpkg'))
STACK_TIF = Path(os.environ.get('STACK_TIF', PROJECT_DIR / 'data' / 'public' / 'features_stack_30m.tif'))
STUDY_GPKG = Path(os.environ.get('STUDY_GPKG', PROJECT_DIR / 'data' / 'public' / 'study_area.gpkg'))
POINTS_CSV = Path(os.environ.get('POINTS_CSV', PROJECT_DIR / 'data' / 'public' / 'value_points.csv'))
OUT_DIR = Path(os.environ.get('OUT_DIR', PROJECT_DIR / 'outputs'))

RASTER_BANDS = ['ndvi', 'ndbi', 'mndwi', 'viirs_ntl', 'elevation', 'slope',
                'built_share', 'built_change_5y', 'tree_share', 'crop_share', 'landcover']
NO_SMOOTH = {'viirs_ntl', 'landcover'}   # ~500 m piksel ve kategorik katman: tampon ortalaması alınmaz
OSM_DIST = {'main_road': 'dist_main_road', 'second_road': 'dist_second_road', 'bus_stop': 'dist_bus_stop',
            'school': 'dist_school', 'hospital': 'dist_hospital', 'park': 'dist_park',
            'water': 'dist_water', 'mall': 'dist_mall'}
OSM_COLS = ['dist_center'] + list(OSM_DIST.values()) + ['bina_30m_var', 'bina_sayisi_250m']
POLY = {'Polygon', 'MultiPolygon'}


# ---------------------------------------------------------------- raster yığını
def build_stack(gee_dir=GEE_DIR, out=STACK_TIF):
    """11 GeoTIFF'i tek bir 30 m ızgaraya oturtur ve sürekli katmanlara 100 m disk ortalaması uygular."""
    gee_dir, out = Path(gee_dir), Path(out)
    with rasterio.open(gee_dir / 'ndvi.tif') as ref:
        b = ref.bounds
        if ref.crs is not None and ref.crs.to_string() != CRS:     # GEE çoğu zaman EPSG:4326 verir -> UTM'ye çevir
            from rasterio.warp import transform_bounds
            b = rasterio.coords.BoundingBox(*transform_bounds(ref.crs, CRS, *b, densify_pts=21))
    left = np.floor(b.left / RES) * RES
    top = np.ceil(b.top / RES) * RES
    width = int(np.ceil((b.right - left) / RES))
    height = int(np.ceil((top - b.bottom) / RES))
    transform = from_origin(left, top, RES, RES)

    r = int(np.floor(BUFFER_M / RES))
    ax = np.arange(-r, r + 1)
    dx, dy = np.meshgrid(ax, ax)
    kernel = (((dx ** 2 + dy ** 2) * RES ** 2) <= BUFFER_M ** 2).astype('float32')

    layers = []
    for name in RASTER_BANDS:
        dst = np.full((height, width), np.nan, np.float32)
        with rasterio.open(gee_dir / f'{name}.tif') as src:
            method = (Resampling.nearest if name == 'viirs_ntl'
                      else Resampling.mode if name == 'landcover' else Resampling.average)
            src_nodata = src.nodata
            if src_nodata is None and np.issubdtype(np.dtype(src.dtypes[0]), np.floating):
                src_nodata = np.nan
            reproject(rasterio.band(src, 1), dst, src_transform=src.transform, src_crs=src.crs,
                      src_nodata=src_nodata, dst_transform=transform, dst_crs=CRS,
                      dst_nodata=np.nan, resampling=method)
        if name not in NO_SMOOTH:
            valid = np.isfinite(dst)
            num = convolve(np.where(valid, dst, 0).astype('float32'), kernel, mode='constant')
            den = convolve(valid.astype('float32'), kernel, mode='constant')
            dst = np.where(valid, num / np.maximum(den, 1e-6), np.nan).astype('float32')
        layers.append(dst)
        print(f'{name:16s} hazır  geçerli piksel: {int(np.isfinite(dst).sum()):,}')

    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, 'w', driver='GTiff', height=height, width=width, count=len(layers),
                       dtype='float32', crs=CRS, transform=transform, nodata=np.nan,
                       compress='deflate', predictor=3, tiled=True) as dstf:
        for i, (name, arr) in enumerate(zip(RASTER_BANDS, layers), 1):
            dstf.write(arr, i)
            dstf.set_band_description(i, name)
    print('Yığın yazıldı:', out, f'({out.stat().st_size / 1e6:.1f} MB)')
    _cache.clear()
    return out


_cache = {}


def _load_stack(path):
    path = str(path)
    if path not in _cache:
        with rasterio.open(path) as s:
            _cache[path] = (s.read(), s.transform, list(s.descriptions))
    return _cache[path]


def sample_stack(x, y, path=STACK_TIF):
    """UTM 36N (x, y) noktalarında raster özelliklerini okur. Yığının dışında kalan noktalar NaN olur."""
    arr, tr, names = _load_stack(path)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    col = np.floor((x - tr.c) / tr.a).astype(int)
    row = np.floor((y - tr.f) / tr.e).astype(int)
    ok = (row >= 0) & (row < arr.shape[1]) & (col >= 0) & (col < arr.shape[2])
    out = np.full((len(x), arr.shape[0]), np.nan, np.float32)
    out[ok] = arr[:, row[ok], col[ok]].T
    return pd.DataFrame(out, columns=names)


# ---------------------------------------------------------------- OSM
def _vertices(geoms, step=20):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    lines = [g.boundary if g.geom_type in POLY else g for g in geoms]
    lines = [g for g in lines if not g.is_empty]
    if not lines:
        return np.empty((0, 2))
    seg = shapely.segmentize(np.array(lines, dtype=object), step)
    return shapely.get_coordinates(seg)


class OSMFeatures:
    """OSM katmanlarını bir kez yükler; istenen noktalar için mesafe ve bina özelliklerini hesaplar."""

    def __init__(self, gpkg=OSM_GPKG, center_latlon=CENTER_LATLON):
        gpkg = Path(gpkg)
        have = set(gpd.list_layers(gpkg)['name'])
        self.trees, self.inside = {}, {}
        for layer in OSM_DIST:
            if layer not in have:
                print('Uyarı: katman yok ->', layer)
                continue
            g = gpd.read_file(gpkg, layer=layer).to_crs(CRS)
            geoms = list(g.geometry.values)
            pts = _vertices(geoms)
            if len(pts):
                self.trees[layer] = cKDTree(pts)
            polys = [x for x in geoms if x is not None and x.geom_type in POLY and not x.is_empty]
            if polys:
                u = shapely.union_all(np.array(polys, dtype=object))
                shapely.prepare(u)
                self.inside[layer] = u
        b = gpd.read_file(gpkg, layer='buildings').to_crs(CRS)
        cent = shapely.get_coordinates(shapely.centroid(b.geometry.values))
        self.bld_tree = cKDTree(cent)
        t = Transformer.from_crs('EPSG:4326', CRS, always_xy=True)
        self.center = np.array(t.transform(center_latlon[1], center_latlon[0]))

    def compute(self, x, y, chunk=200_000):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        parts = []
        for s in range(0, len(x), chunk):
            xs, ys = x[s:s + chunk], y[s:s + chunk]
            P = np.column_stack([xs, ys])
            d = {'dist_center': np.hypot(xs - self.center[0], ys - self.center[1])}
            for layer, col in OSM_DIST.items():
                if layer in self.trees:
                    dist = self.trees[layer].query(P, workers=-1)[0]
                    if layer in self.inside:
                        dist = np.where(shapely.contains_xy(self.inside[layer], xs, ys), 0.0, dist)
                    d[col] = dist
                else:
                    d[col] = np.full(len(xs), np.nan)
            d['bina_30m_var'] = (self.bld_tree.query(P, distance_upper_bound=30, workers=-1)[0] < np.inf).astype(int)
            d['bina_sayisi_250m'] = self.bld_tree.query_ball_point(P, 250, return_length=True, workers=-1)
            parts.append(pd.DataFrame(d))
        return pd.concat(parts, ignore_index=True)[OSM_COLS]


def all_features(x, y, osm=None, stack=STACK_TIF):
    """Raster + OSM özelliklerini tek tabloda döndürür (satır sırası x, y ile aynı)."""
    osm = osm or OSMFeatures()
    return pd.concat([sample_stack(x, y, stack), osm.compute(x, y)], axis=1)
