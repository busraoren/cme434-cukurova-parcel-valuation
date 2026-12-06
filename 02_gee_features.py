"""
02_gee_features.py  -  Google Earth Engine'den özellik çıkarma (Colab'da çalıştırın)

Girdi : data/public/value_points.csv   (latitude, longitude, parcel_id)
Çıktı : data/features_gee.csv          (parcel_id + GEE özellikleri)
        Google Drive/GEE_export/*.tif  (30 m GeoTIFF'ler; web uygulamasında yerel kullanılacak)

Her özellik: nokta çevresinde 100 m tampon içinde ortalama (kategorik katman için çoğunluk).
Tarihleri ve kaynakları data_dictionary.md'ye aynen yazın.
"""
import ee, pandas as pd

ee.Authenticate()                        # tarayıcıda Google hesabıyla onaylayın
ee.Initialize(project='BURAYA-GEE-PROJE-ID')   # earthengine.google.com'da oluşturduğunuz proje

CSV = 'value_points.csv'
BUF = 100                                 # m, ortalama alınacak tampon yarıçapı
START, END = '2026-09-01', '2026-11-30'   # Sentinel-2 / Dynamic World dönemi (ilan dönemine yakın)
AOI = ee.Geometry.Rectangle([34.95, 36.95, 35.40, 37.30])   # Çukurova'yı kapsayan kutu

pts = pd.read_csv(CSV)
fc = ee.FeatureCollection([
    ee.Feature(ee.Geometry.Point([r.longitude, r.latitude]), {'parcel_id': r.parcel_id})
    for r in pts.itertuples()])

# ---- Sentinel-2 (10-20 m): bulutsuz medyan kompozit
def mask_clouds(img):
    scl = img.select('SCL')
    ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(1))
    return img.updateMask(ok)
s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(AOI)
      .filterDate(START, END).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
      .map(mask_clouds).median().divide(10000))
ndvi  = s2.normalizedDifference(['B8',  'B4' ]).rename('ndvi')
ndbi  = s2.normalizedDifference(['B11', 'B8' ]).rename('ndbi')
mndwi = s2.normalizedDifference(['B3',  'B11']).rename('mndwi')

# ---- VIIRS gece ışıkları (~500 m): son 12 aylık ortalama
viirs = (ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG').select('avg_rad')
         .sort('system:time_start', False).limit(12).mean().rename('viirs_ntl'))

# ---- Yükseklik ve eğim (SRTM 30 m)
dem = ee.Image('USGS/SRTMGL1_003')
elev = dem.rename('elevation')
slope = ee.Terrain.slope(dem).rename('slope')

# ---- Arazi örtüsü ve yapılaşma (Dynamic World 10 m)
dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(AOI)
dw_now = dw.filterDate(START, END)
built_now = dw_now.select('built').mean().rename('built_share')
dw_old = dw.filterDate('2021-09-01', '2021-11-30')
built_chg = built_now.subtract(dw_old.select('built').mean()).rename('built_change_5y')
landcover = dw_now.select('label').mode().rename('landcover')   # 0 su,1 ağaç,2 çim,3 sulak,4 ekin,5 çalı,6 yapı,7 çıplak,8 kar
trees = dw_now.select('trees').mean().rename('tree_share')
crops = dw_now.select('crops').mean().rename('crop_share')

mean_stack = ee.Image.cat([ndvi, ndbi, mndwi, viirs, elev, slope, built_now, built_chg, trees, crops])
mode_stack = landcover

def sample(img, reducer, scale):
    return img.reduceRegions(collection=fc.map(lambda f: f.buffer(BUF)),
                             reducer=reducer, scale=scale)

out_mean = sample(mean_stack, ee.Reducer.mean(), 30).getInfo()['features']
out_mode = sample(mode_stack, ee.Reducer.mode(), 30).getInfo()['features']
a = pd.DataFrame([f['properties'] for f in out_mean]).set_index('parcel_id')
b = pd.DataFrame([f['properties'] for f in out_mode]).set_index('parcel_id')
b.columns = ['landcover']
res = a.join(b).reset_index()
res.to_csv('features_gee.csv', index=False)
print(res.describe().T)

# ---- Web uygulaması için 30 m GeoTIFF dışa aktarma (Drive'a gider)
layers = {'ndvi': ndvi, 'ndbi': ndbi, 'mndwi': mndwi, 'viirs_ntl': viirs, 'elevation': elev,
          'slope': slope, 'built_share': built_now, 'built_change_5y': built_chg,
          'tree_share': trees, 'crop_share': crops, 'landcover': landcover}
for name, img in layers.items():
    ee.batch.Export.image.toDrive(image=img.toFloat().clip(AOI), description=name, folder='GEE_export',
                                  fileNamePrefix=name, region=AOI, scale=30, crs='EPSG:32636',
                                  maxPixels=1e9).start()
print('Dışa aktarma görevleri başlatıldı; code.earthengine.google.com > Tasks sekmesinden izleyin.')
