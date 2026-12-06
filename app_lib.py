"""app_lib.py - web uygulamasının hesaplama yardımcıları (Streamlit'ten bağımsız, test edilebilir)."""
import io, re, json, base64, datetime
from pathlib import Path
import numpy as np, pandas as pd, joblib, shapely
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform, reproject, Resampling
from pyproj import Transformer
from PIL import Image
import features_local as fl
import model_utils as mu

TO_UTM = Transformer.from_crs('EPSG:4326', fl.CRS, always_xy=True)
TO_LL = Transformer.from_crs(fl.CRS, 'EPSG:4326', always_xy=True)

# ---- fiyat endeksi sınıfları (çalışma alanı medyanı = 100)
CLASS_BREAKS = [50, 80, 120, 200]
CLASS_LABELS_L = {
    'tr': ['Çok düşük (<50)', 'Düşük (50–80)', 'Orta (80–120)', 'Yüksek (120–200)', 'Çok yüksek (>200)'],
    'en': ['Very low (<50)', 'Low (50–80)', 'Medium (80–120)', 'High (120–200)', 'Very high (>200)'],
}
CLASS_COLORS = ['#ffffb2', '#fecc5c', '#fd8d3c', '#f03b20', '#bd0026']
FAIR_L = {
    'tr': {'alt': 'Düşük fiyatlı (underpriced)', 'makul': 'Makul (fair)', 'ust': 'Pahalı (overpriced)'},
    'en': {'alt': 'Underpriced', 'makul': 'Fair', 'ust': 'Overpriced'},
}


def class_labels(lang='tr'):
    return CLASS_LABELS_L[lang]


def _m(lang, tr, en):
    return en if lang == 'en' else tr


def classify_index(idx):
    idx = np.asarray(idx, float)
    out = np.digitize(idx, CLASS_BREAKS)
    return np.where(np.isfinite(idx), out, -1)


def fair_label(ratio, tol=0.15, lang='tr'):
    """ratio = istenen fiyat / tahmin edilen değer"""
    if not np.isfinite(ratio):
        return ''
    k = 'alt' if ratio < 1 - tol else 'ust' if ratio > 1 + tol else 'makul'
    return FAIR_L[lang][k]


def fair_key(ratio, tol=0.15):
    return 'alt' if ratio < 1 - tol else 'ust' if ratio > 1 + tol else 'makul'


# ---- kaynakların yüklenmesi
def load_resources(app_data):
    app_data = Path(app_data)
    meta = json.loads((app_data / 'meta.json').read_text(encoding='utf-8'))
    train = pd.read_csv(app_data / 'listings_base.csv')
    pkg = load_package(app_data / 'model_package.joblib', train)
    poly_ll = gpd.read_file(app_data / 'study_area.geojson')
    poly_utm = poly_ll.to_crs(fl.CRS).geometry.union_all()
    shapely.prepare(poly_utm)
    grid = pd.read_parquet(app_data / 'grid_features_60m.parquet')
    osm = fl.OSMFeatures(app_data / 'osm_layers.gpkg')
    b = poly_ll.total_bounds
    imar_opts = sorted(train['imar'].dropna().astype(str).unique().tolist())
    comp = pd.read_csv(app_data / 'model_comparison.csv') if (app_data / 'model_comparison.csv').exists() else None
    return {'meta': meta, 'train': train, 'pkg': pkg, 'poly_geojson': json.loads(poly_ll.to_json()),
            'poly_utm': poly_utm, 'grid': grid, 'osm': osm, 'bounds_ll': [[b[1], b[0]], [b[3], b[2]]],
            'center': [float((b[1] + b[3]) / 2), float((b[0] + b[2]) / 2)], 'imar_options': imar_opts,
            'comparison': comp, 'stack': str(app_data / 'features_stack_30m.tif')}


class _Stub:
    """Yüklenemeyen (sürüm farkı yüzünden bulunamayan) sınıfların yerine geçen boş nesne."""
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self._state = state


def _load_ignoring_missing_classes(path):
    """joblib.load gibi okur, ama sınıfı bulunamayan nesneleri _Stub ile geçer.
    Böylece eğitilmiş model açılamasa bile paketteki AYARLAR (özellik listesi, algoritma...) okunabilir."""
    from joblib import numpy_pickle as npk
    orig = npk.NumpyUnpickler

    class Tolerant(orig):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (AttributeError, ImportError, ModuleNotFoundError):
                return _Stub

    npk.NumpyUnpickler = Tolerant
    try:
        return joblib.load(path)
    finally:
        npk.NumpyUnpickler = orig


def load_package(path, train_df):
    """Paketi yükler; sürüm uyuşmazlığı/hata olursa aynı ayarlarla veriden yeniden eğitir."""
    try:
        pkg = joblib.load(path)
        pkg['model'].predict(mu.finalize_columns(train_df.head(3))[pkg['num_features'] + pkg['cat_features']])
        return pkg
    except Exception as e:                                   # noqa
        print('Model paketi yüklenemedi, yeniden eğitiliyor:', repr(e)[:200])
        pkg = _load_ignoring_missing_classes(path)           # yalnızca ayarlar kullanılır
        pkg['model'] = mu.refit(pkg, train_df)
        pkg['retrained_on_load'] = True
        return pkg


# ---- özellik hesaplama ve tahmin
def point_features(R, lat, lon):
    x, y = TO_UTM.transform(lon, lat)
    f = fl.all_features([x], [y], osm=R['osm'], stack=R['stack'])
    f['x'], f['y'] = x, y
    inside = bool(shapely.contains_xy(R['poly_utm'], x, y))
    return f, inside


def _frame(feat, params, n):
    X = feat.copy()
    for k, v in params.items():
        X[k] = v
    X['mahalle'] = 'Diğer'
    return mu.finalize_columns(X)


def default_params(pkg):
    p = dict(pkg['reference_parcel'])
    p['imar'] = 'Konut'
    return p


def predict_point(R, pkg, lat, lon, params):
    feat, inside = point_features(R, lat, lon)
    if feat[fl.RASTER_BANDS].isna().any(axis=1).iloc[0]:
        return None, inside, feat
    X = _frame(feat, params, 1)
    pred = float(np.maximum(pkg['model'].predict(X[pkg['num_features'] + pkg['cat_features']]), 0)[0])
    return pred, inside, feat


def predict_frame(pkg, feat, params):
    X = _frame(feat, params, len(feat))
    return np.maximum(pkg['model'].predict(X[pkg['num_features'] + pkg['cat_features']]), 0)


def to_index(pred):
    return pred / np.nanmedian(pred) * 100


def grid_transform(meta):
    g = meta['grid']
    return from_origin(g['x0'], g['y0'], g['res'], g['res'])


def to_raster(R, values):
    g = R['meta']['grid']
    arr = np.full((g['H'], g['W']), np.nan, np.float32)
    arr[R['grid']['row'].values, R['grid']['col'].values] = values
    return arr


def nearest_cell_values(R, values, x, y):
    """Ham raster değerlerinden (x, y) noktalarındaki hücre değerini okur."""
    g = R['meta']['grid']
    arr = to_raster(R, values)
    col = np.floor((np.asarray(x) - g['x0']) / g['res']).astype(int)
    row = np.floor((g['y0'] - np.asarray(y)) / g['res']).astype(int)
    ok = (row >= 0) & (row < g['H']) & (col >= 0) & (col < g['W'])
    out = np.full(len(col), np.nan)
    out[ok] = arr[row[ok], col[ok]]
    return out


# ---- harita katmanı: UTM raster -> WGS84 RGBA PNG (folium ImageOverlay)
def _warp_to_ll(arr, transform):
    h, w = arr.shape
    left, top = transform.c, transform.f
    right, bottom = left + w * transform.a, top + h * transform.e
    dtr, dw, dh = calculate_default_transform(fl.CRS, 'EPSG:4326', w, h, left, bottom, right, top)
    dst = np.full((dh, dw), np.nan, np.float32)
    reproject(arr.astype('float32'), dst, src_transform=transform, src_crs=fl.CRS, src_nodata=np.nan,
              dst_transform=dtr, dst_crs='EPSG:4326', dst_nodata=np.nan, resampling=Resampling.nearest)
    west, north = dtr.c, dtr.f
    east, south = west + dw * dtr.a, north + dh * dtr.e
    return dst, [[south, west], [north, east]]


def _png_uri(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba, 'RGBA').save(buf, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def _hex_rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def overlay_classes(R, index_values, visible=None, alpha=190):
    """Fiyat endeksi sınıf haritası. visible: gösterilecek sınıf numaraları (None = hepsi)."""
    arr = to_raster(R, classify_index(index_values).astype('float32'))
    arr[arr < 0] = np.nan
    if visible is not None:
        arr = np.where(np.isin(arr, list(visible)), arr, np.nan)
    dst, bounds = _warp_to_ll(arr, grid_transform(R['meta']))
    rgba = np.zeros(dst.shape + (4,), np.uint8)
    pal = np.array([_hex_rgb(c) for c in CLASS_COLORS], np.uint8)
    m = np.isfinite(dst)
    rgba[m, :3] = pal[dst[m].astype(int)]
    rgba[m, 3] = alpha
    return _png_uri(rgba), bounds


def overlay_diverging(R, delta_pct, vmax=10.0, alpha=200):
    """Değişim haritası (% fark): mavi = düşüş, kırmızı = artış."""
    import matplotlib
    arr = to_raster(R, np.clip(delta_pct, -vmax, vmax))
    dst, bounds = _warp_to_ll(arr, grid_transform(R['meta']))
    cmap = matplotlib.colormaps['RdBu_r']
    rgba = (cmap((dst + vmax) / (2 * vmax)) * 255).astype(np.uint8)
    m = np.isfinite(dst)
    rgba[..., 3] = np.where(m, alpha, 0)
    rgba[m & (np.abs(dst) < 0.05), 3] = 0          # değişmeyen hücreler saydam
    return _png_uri(rgba), bounds


def geotiff_bytes(R, values, nodata=np.nan):
    arr = to_raster(R, values)
    prof = dict(driver='GTiff', height=arr.shape[0], width=arr.shape[1], count=1, dtype='float32', crs=fl.CRS,
                transform=grid_transform(R['meta']), nodata=nodata, compress='deflate')
    with rasterio.MemoryFile() as mf:
        with mf.open(**prof) as d:
            d.write(arr, 1)
        return mf.read()


# ---- senaryolar
def scenario_features(R, kind, lat, lon, radius_m=100):
    """Izgara özelliklerinin kopyasını, eklenen nesneye göre günceller."""
    G = R['grid'].copy()
    px, py = TO_UTM.transform(lon, lat)
    d = np.hypot(G['x'].values - px, G['y'].values - py)
    if kind == 'park':
        G['dist_park'] = np.minimum(G['dist_park'].values, np.maximum(d - radius_m, 0))
    elif kind == 'transit':
        G['dist_bus_stop'] = np.minimum(G['dist_bus_stop'].values, d)
    return G, d


# ---- yükleme doğrulaması
TEMPLATE_COLS = ['parcel_id', 'latitude', 'longitude', 'imar', 'area_m2', 'fiyat_tl', 'tapu', 'kaks', 'gabari',
                 'yapi_var', 'ilan_tarihi', 'mahalle']
ALIASES = {'enlem': 'latitude', 'lat': 'latitude', 'boylam': 'longitude', 'lon': 'longitude', 'lng': 'longitude',
           'm2': 'area_m2', 'm²': 'area_m2', 'alan': 'area_m2', 'imar_durumu': 'imar', 'fiyat': 'fiyat_tl',
           'tapu_durumu': 'tapu', 'emsal': 'kaks', 'ilan_no': 'parcel_id'}
OPTIONAL_FEATURES = fl.RASTER_BANDS + fl.OSM_COLS


def template_csv():
    ex = pd.DataFrame([
        ['ORNEK1', 37.0450, 35.2600, 'Konut', 600, 1500000, 'Hisseli Tapu', 0.5, 7.5, 'hayir', '2026-12-01', ''],
        ['ORNEK2', 37.0900, 35.2000, 'Tarla', 5000, 2500000, 'Müstakil Tapulu', '', '', 'hayir', '2026-12-01', ''],
    ], columns=TEMPLATE_COLS)
    return ex.to_csv(index=False).encode('utf-8-sig')


def _num(s):
    return pd.to_numeric(s.astype(str).str.strip().str.replace(' ', '').str.replace(',', '.'), errors='coerce')


def read_upload(name, raw, lang='tr'):
    """CSV veya GeoJSON dosyasını DataFrame'e çevirir. (df, mesaj_listesi)"""
    errs = []
    try:
        if name.lower().endswith(('.geojson', '.json')):
            g = gpd.read_file(io.BytesIO(raw))
            if g.crs is not None and g.crs.to_epsg() != 4326:
                g = g.to_crs(4326)
            if len(g) and not set(g.geometry.geom_type.dropna()) <= {'Point'}:
                errs.append(_m(lang, 'Uyarı: nokta olmayan geometriler merkez noktasına (centroid) çevrildi.',
                               'Warning: non-point geometries were converted to their centroids.'))
            c = g.geometry.centroid
            df = pd.DataFrame(g.drop(columns='geometry'))
            df['longitude'], df['latitude'] = c.x.values, c.y.values
        else:
            text = raw.decode('utf-8-sig', errors='replace')
            df = pd.read_csv(io.StringIO(text), sep=None, engine='python')
    except Exception as e:                                       # noqa
        return None, [_m(lang, f'HATA: Dosya okunamadı ({type(e).__name__}). CSV (UTF-8) veya GeoJSON olmalı.',
                         f'ERROR: The file could not be read ({type(e).__name__}). It must be a UTF-8 CSV or a GeoJSON file.')]
    df.columns = [ALIASES.get(re.sub(r'\s+', '_', str(c).strip().lower()), re.sub(r'\s+', '_', str(c).strip().lower()))
                  for c in df.columns]
    return df, errs


def validate_upload(df, R, drop_bad=True, lang='tr'):
    """Sütun, değer ve koordinat doğrulaması. (temiz_df, hatalar, uyarılar)"""
    errors, warns = [], []
    need = ['latitude', 'longitude', 'imar', 'area_m2']
    miss = [c for c in need if c not in df.columns]
    if miss:
        return None, [_m(lang, f'HATA: Zorunlu sütun(lar) eksik: {", ".join(miss)}. Şablonu indirip aynı sütun adlarını kullanın.',
                         f'ERROR: Required column(s) missing: {", ".join(miss)}. Download the template and use the same column names.')], warns
    if 'unit_tl_m2' not in df.columns and 'fiyat_tl' not in df.columns:
        return None, [_m(lang, 'HATA: Fiyat bilgisi yok. "fiyat_tl" (toplam fiyat) ya da "unit_tl_m2" (TL/m²) sütunu gerekli.',
                         'ERROR: No price column. Provide "fiyat_tl" (total price) or "unit_tl_m2" (TL/m²).')], warns
    d = df.copy().reset_index(drop=True)
    d['_satir'] = d.index + 2                                    # dosyadaki satır numarası (başlık = 1)
    for c in ['latitude', 'longitude', 'area_m2', 'fiyat_tl', 'unit_tl_m2', 'kaks', 'gabari'] + OPTIONAL_FEATURES:
        if c in d.columns:
            d[c] = _num(d[c]).where(d[c].astype(str).str.strip().ne('') & d[c].notna(), np.nan)
    bad = pd.Series(False, index=d.index)

    def flag(mask, tr, en):
        nonlocal bad
        msg = _m(lang, tr, en)
        for i in d.index[mask & ~bad][:15]:
            errors.append(_m(lang, f'Satır {d.loc[i, "_satir"]}: {msg}', f'Row {d.loc[i, "_satir"]}: {msg}'))
        if mask.sum() > 15:
            errors.append(_m(lang, f'… "{msg}" hatası toplam {int(mask.sum())} satırda var.',
                             f'… "{msg}" occurs in {int(mask.sum())} rows in total.'))
        bad = bad | mask

    flag(d['latitude'].isna() | d['longitude'].isna(), 'enlem/boylam sayı değil veya boş', 'latitude/longitude is not a number or is empty')
    flag(~d['latitude'].between(-90, 90) | ~d['longitude'].between(-180, 180),
         'koordinat geçersiz (enlem −90..90, boylam −180..180)', 'invalid coordinate (latitude −90..90, longitude −180..180)')
    flag(d['area_m2'].isna() | ~d['area_m2'].between(20, 5_000_000), 'm² boş ya da 20–5.000.000 aralığında değil',
         'area (m²) is empty or outside 20–5,000,000')
    d['imar'] = d['imar'].astype(str).str.strip().str.title().replace({'Nan': np.nan, '': np.nan})
    flag(d['imar'].isna(), 'imar durumu boş', 'zoning (imar) is empty')
    if 'unit_tl_m2' not in d.columns:
        d['unit_tl_m2'] = d['fiyat_tl'] / d['area_m2']
    elif 'fiyat_tl' in d.columns:
        d['unit_tl_m2'] = d['unit_tl_m2'].fillna(d['fiyat_tl'] / d['area_m2'])
    flag(d['unit_tl_m2'].isna() | ~d['unit_tl_m2'].between(1, 1_000_000),
         'fiyat boş ya da birim fiyat 1–1.000.000 TL/m² aralığında değil', 'price is empty or unit price is outside 1–1,000,000 TL/m²')
    if 'kaks' in d:
        flag(d['kaks'].notna() & ~d['kaks'].between(0, 20), 'KAKS 0–20 aralığında değil', 'KAKS is outside 0–20')
    if 'gabari' in d:
        flag(d['gabari'].notna() & ~d['gabari'].between(0, 300), 'gabari 0–300 m aralığında değil', 'gabari is outside 0–300 m')
    ok_geo = ~bad
    if ok_geo.any():
        x, y = TO_UTM.transform(d.loc[ok_geo, 'longitude'].values, d.loc[ok_geo, 'latitude'].values)
        inside = shapely.contains_xy(R['poly_utm'], x, y)
        mask = pd.Series(False, index=d.index)
        mask[d.index[ok_geo]] = ~inside
        flag(mask, 'konum Çukurova ilçe sınırı dışında (model yalnızca bu ilçe için eğitildi)',
             'location is outside Çukurova district (the model was trained for this district only)')
    dup = d.duplicated(subset=['latitude', 'longitude', 'area_m2', 'unit_tl_m2'], keep='first') & ~bad
    if dup.any():
        warns.append(_m(lang, f'{int(dup.sum())} satır aynı konum/alan/fiyatla tekrar ediyor; tekrarlar çıkarıldı.',
                        f'{int(dup.sum())} rows repeat the same location/area/price; duplicates were removed.'))
        d = d[~dup].copy(); bad = bad[~dup]
    known = set(R['imar_options'])
    new_imar = sorted(set(d.loc[~bad, 'imar'].dropna()) - known)
    if new_imar:
        warns.append(_m(lang, f'Modelin görmediği imar değerleri var: {", ".join(new_imar)}. Kabul edilir ama tahmin güvenilirliği düşüktür.',
                        f'Zoning values unseen by the model: {", ".join(new_imar)}. Accepted, but prediction reliability is low.'))
    for c in ['tapu', 'yapi_var']:
        if c not in d:
            d[c] = np.nan
    d['yapi_var'] = d['yapi_var'].astype(str).str.strip().str.lower().replace({'hayır': 'hayir', 'nan': np.nan, '': np.nan, 'yok': 'hayir', 'var': 'evet'})
    d['tapu'] = d['tapu'].astype(str).str.strip().replace({'nan': np.nan, '': np.nan})
    for c in ['kaks', 'gabari']:
        if c not in d:
            d[c] = np.nan
    if 'parcel_id' not in d or d['parcel_id'].isna().all():
        d['parcel_id'] = [f'YENI{i + 1:04d}' for i in range(len(d))]
    d['parcel_id'] = d['parcel_id'].astype(str)
    if bad.any() and not drop_bad:
        return None, errors, warns
    clean = d[~bad].copy()
    if len(clean) == 0:
        errors.append(_m(lang, 'HATA: Geçerli satır kalmadı.', 'ERROR: No valid rows left.'))
        return None, errors, warns
    if bad.any():
        warns.append(_m(lang, f'{int(bad.sum())} hatalı satır atlandı, {len(clean)} satır kullanılacak.',
                        f'{int(bad.sum())} invalid rows were skipped; {len(clean)} rows will be used.'))
    return clean, errors, warns


def build_new_rows(R, clean):
    """Temiz yüklemeye özellikleri yerelde hesaplar (isteğe bağlı özellik sütunları üzerine yazar)."""
    x, y = TO_UTM.transform(clean['longitude'].values, clean['latitude'].values)
    feat = fl.all_features(x, y, osm=R['osm'], stack=R['stack'])
    for c in OPTIONAL_FEATURES:
        if c in clean.columns:
            v = clean[c].values
            feat[c] = np.where(np.isfinite(v), v, feat[c].values)
    out = clean.reset_index(drop=True).copy()
    out = pd.concat([out[['parcel_id', 'latitude', 'longitude', 'imar', 'area_m2', 'unit_tl_m2', 'kaks', 'gabari',
                          'tapu', 'yapi_var'] + [c for c in ['ilan_tarihi', 'mahalle', 'fiyat_tl'] if c in out.columns]],
                     feat], axis=1)
    out['x'], out['y'] = x, y
    if 'mahalle' not in out:
        out['mahalle'] = 'Yeni'
    out['mahalle'] = out['mahalle'].fillna('Yeni')
    if 'fiyat_tl' not in out or out['fiyat_tl'].isna().any():
        out['fiyat_tl'] = (out['unit_tl_m2'] * out['area_m2']).round()
    off = out[fl.RASTER_BANDS].isna().any(axis=1)
    return out, int(off.sum())
