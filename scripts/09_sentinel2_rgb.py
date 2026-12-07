"""
09_sentinel2_rgb.py  -  Sentinel-2 true-colour (RGB) image of the study area, with the acquisition date annotated

Run in Colab (needs Google Earth Engine, same account/project as 02_gee_features.py).
Output: outputs/sentinel2_rgb_cukurova.png   (date is written on the figure)
        outputs/sentinel2_rgb_info.txt       (image ID, date, cloud percentage, how it was chosen)

How the image is chosen: among Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED) scenes that cover the study area
between START and END, the one with the lowest cloud share *inside the district* is used.
The scenes of that same day are mosaicked so the whole district is covered.
Change GEE_PROJECT below (the same project id that you used in script 02).
"""
import os
from io import BytesIO
from pathlib import Path
import numpy as np
import requests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import ee

GEE_PROJECT = 'BURAYA-GEE-PROJE-ID'            # <- 02_gee_features.py'de yazdığınız proje kimliği
START, END = '2026-09-01', '2026-12-05'        # period close to the listing dates (3 Nov - 6 Dec 2026)

ROOT = Path(os.environ.get('PROJECT_DIR', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)

ee.Authenticate()
ee.Initialize(project=GEE_PROJECT)

# --- study area (EPSG:4326 polygon saved by the pipeline)
import geopandas as gpd
from shapely.geometry import mapping
area = gpd.read_file(ROOT / 'app_data' / 'study_area.geojson').to_crs(4326)
shape = area.unary_union
geom = ee.Geometry(mapping(shape))
minx, miny, maxx, maxy = shape.bounds
pad = 0.02
box = ee.Geometry.Rectangle([minx - pad, miny - pad, maxx + pad, maxy + pad])
print('Study area bounds (lon/lat):', round(minx, 4), round(miny, 4), round(maxx, 4), round(maxy, 4))

# --- candidate scenes, ranked by cloud share inside the district (SCL classes 3, 8, 9, 10, 11 = shadow/cloud/cirrus/snow)
col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(geom).filterDate(START, END)
       .sort('CLOUDY_PIXEL_PERCENTAGE').limit(20))
ids = col.aggregate_array('system:index').getInfo()
print(len(ids), 'candidate scenes')

def cloud_share(img):
    scl = img.select('SCL')
    bad = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11))
    return bad.reduceRegion(ee.Reducer.mean(), geom, 60, maxPixels=1e9).get('SCL')

rows = []
for i in ids:
    img = ee.Image('COPERNICUS/S2_SR_HARMONIZED/' + i)
    clouds = cloud_share(img).getInfo()
    date = ee.Date(img.get('system:time_start')).format('YYYY-MM-dd').getInfo()
    cov = img.select('B4').mask().reduceRegion(ee.Reducer.mean(), geom, 60, maxPixels=1e9).get('B4').getInfo()
    rows.append((i, date, clouds if clouds is not None else 1.0, cov if cov is not None else 0.0))
# keep scenes that cover the district fully (>= 95 % valid pixels), then lowest cloud share
good = [r for r in rows if r[3] >= 0.95] or rows
best = sorted(good, key=lambda r: r[2])[0]
day = best[1]
print('Chosen date:', day, '| scene:', best[0], '| cloud share inside district: %.1f %%' % (100 * best[2]))

# --- mosaic of that day's scenes (RGB = B4, B3, B2; surface reflectance 0-10000)
d0 = ee.Date(day)
mos = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(geom)
       .filterDate(d0, d0.advance(1, 'day')).mosaic())
rgb = mos.select(['B4', 'B3', 'B2']).visualize(min=200, max=2800, gamma=1.15)
url = rgb.getThumbURL({'region': box, 'dimensions': 2000, 'format': 'png', 'crs': 'EPSG:4326'})
r = requests.get(url, timeout=300); r.raise_for_status()
im = np.array(Image.open(BytesIO(r.content)).convert('RGB'))

# --- figure: image + district boundary + date label
fig, ax = plt.subplots(figsize=(11, 6.2))
ax.imshow(im, extent=(minx - pad, maxx + pad, miny - pad, maxy + pad))
for p in (shape.geoms if shape.geom_type == 'MultiPolygon' else [shape]):
    x, y = p.exterior.xy; ax.plot(x, y, color='yellow', lw=1.4)
ax.set_aspect(1 / np.cos(np.radians((miny + maxy) / 2)))
ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)')
ax.set_title('Sentinel-2 true-colour image (B4-B3-B2) of Çukurova, Adana\nAcquisition date: %s' % day, fontsize=13)
ax.text(0.01, 0.015, 'Image date: %s | Source: Copernicus Sentinel-2 L2A (ESA), via Google Earth Engine | Yellow line: district boundary' % day,
        transform=ax.transAxes, color='white', fontsize=8,
        bbox=dict(facecolor='black', alpha=0.55, pad=3, edgecolor='none'))
fig.tight_layout()
fig.savefig(OUT / 'sentinel2_rgb_cukurova.png', dpi=200)
plt.close(fig)
with open(OUT / 'sentinel2_rgb_info.txt', 'w', encoding='utf-8') as f:
    f.write('Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED)\nDate: %s\nScene index: %s\nCloud share inside district: %.1f %%\n'
            'Search window: %s to %s\nRGB = B4, B3, B2; stretch 200-2800, gamma 1.15\n' % (day, best[0], 100 * best[2], START, END))
print('Saved:', OUT / 'sentinel2_rgb_cukurova.png')
