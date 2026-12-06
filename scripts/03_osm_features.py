"""
03_osm_features.py  -  OpenStreetMap erişilebilirlik özellikleri (Colab'da çalıştırın)

Girdi : value_points.csv
Çıktı : features_osm.csv  +  osm_layers.gpkg (web uygulamasında yerel kullanılacak vektör katmanları)

Mesafeler UTM 36N (EPSG:32636) içinde metre olarak hesaplanır.
OSM verisinin indirme tarihini data_dictionary.md'ye yazın (ODbL lisansı, kaynak: © OpenStreetMap contributors).
"""
import datetime, pandas as pd, geopandas as gpd, osmnx as ox
from shapely.geometry import Point

CRS = 32636
CENTER = (36.9990, 35.3130)   # (enlem, boylam) Adana şehir merkezi -- Google Maps'te kontrol edip düzeltin
pts = pd.read_csv('value_points.csv')
g = gpd.GeoDataFrame(pts[['parcel_id']], geometry=gpd.points_from_xy(pts.longitude, pts.latitude), crs=4326).to_crs(CRS)

# Çalışma alanı: Çukurova ilçesi + 5 km tampon (kenardaki noktaların en yakın nesnesi sınırın dışında olabilir)
area = ox.geocode_to_gdf('Çukurova, Adana, Türkiye').to_crs(CRS)
poly = area.geometry.iloc[0].buffer(5000)
poly_ll = gpd.GeoSeries([poly], crs=CRS).to_crs(4326).iloc[0]

def get(tags):
    try:
        x = ox.features_from_polygon(poly_ll, tags).to_crs(CRS)
        return x[x.geometry.notna()]
    except Exception as e:           # nesne bulunamazsa
        print('uyarı', tags, e); return gpd.GeoDataFrame(geometry=[], crs=CRS)

layers = {
  'main_road':   get({'highway': ['motorway', 'trunk', 'primary']}),
  'second_road': get({'highway': ['secondary', 'tertiary']}),
  'bus_stop':    get({'highway': 'bus_stop'}),
  'school':      get({'amenity': ['school', 'university', 'college']}),
  'hospital':    get({'amenity': ['hospital', 'clinic']}),
  'park':        get({'leisure': ['park', 'garden']}),
  'water':       get({'natural': 'water', 'waterway': ['river', 'canal']}),
  'mall':        get({'shop': 'mall'}),
  'buildings':   get({'building': True}),
}
for k, v in layers.items(): print(k, len(v))

def dist_to(layer, name):
    if len(layer) == 0: return pd.Series(float('nan'), index=g.index, name=name)
    j = gpd.sjoin_nearest(g[['geometry']], layer[['geometry']], distance_col=name, how='left')
    return j[~j.index.duplicated()][name]

feat = g[['parcel_id']].copy()
c = gpd.GeoSeries([Point(CENTER[1], CENTER[0])], crs=4326).to_crs(CRS).iloc[0]
feat['dist_center']      = g.geometry.distance(c)
feat['dist_main_road']   = dist_to(layers['main_road'],   'd')
feat['dist_second_road'] = dist_to(layers['second_road'], 'd')
feat['dist_bus_stop']    = dist_to(layers['bus_stop'],    'd')
feat['dist_school']      = dist_to(layers['school'],      'd')
feat['dist_hospital']    = dist_to(layers['hospital'],    'd')
feat['dist_park']        = dist_to(layers['park'],        'd')
feat['dist_water']       = dist_to(layers['water'],       'd')
feat['dist_mall']        = dist_to(layers['mall'],        'd')
b = layers['buildings']
feat['bina_30m_var'] = [int(b.intersects(p.buffer(30)).any()) for p in g.geometry]            # arsada/yakınında bina var mı
feat['bina_sayisi_250m'] = [int(b.intersects(p.buffer(250)).sum()) for p in g.geometry]       # bina yoğunluğu
feat['osm_indirme_tarihi'] = datetime.date.today().isoformat()
feat.round(1).to_csv('features_osm.csv', index=False)
print(feat.describe().T)

# Web uygulaması için katmanları kaydet (uygulama çalışırken internet gerekmesin)
for k, v in layers.items():
    if k != 'buildings' and len(v): v[['geometry']].to_file('osm_layers.gpkg', layer=k, driver='GPKG')
layers['buildings'][['geometry']].to_file('osm_layers.gpkg', layer='buildings', driver='GPKG')
