"""
04_build_stack.py  -  Bir kez çalıştırılır.
GEE'den indirilen 11 GeoTIFF'i (10/20/30/500 m) tek bir 30 m yığına çevirir ve Çukurova sınır poligonunu kaydeder.
Çıktılar data/public/ içine yazılır; web uygulaması bunları yerel olarak kullanır.
"""
import geopandas as gpd
import features_local as fl

fl.build_stack()

if not fl.STUDY_GPKG.exists():
    import osmnx as ox            # internet gerekir (yalnızca bu hazırlık adımında)
    area = ox.geocode_to_gdf('Çukurova, Adana, Türkiye').to_crs(fl.CRS)
    area[['geometry']].to_file(fl.STUDY_GPKG, layer='study_area', driver='GPKG')
    print('Çalışma alanı kaydedildi:', fl.STUDY_GPKG)
