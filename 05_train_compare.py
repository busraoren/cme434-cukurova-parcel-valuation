"""
05_train_compare.py
  1) Eğitim özelliklerini yerel koddan (features_local) yeniden hesaplar -> regression_dataset.csv
  2) 3 özellik kümesi x 4 model, mahalle bazlı (mekânsal blok) 5 katlı çapraz doğrulama
        A: arkadaşın ilk kurulumu (KAKS/gabari yok, mahalle var)
        B: KAKS/gabari eklendi, mahalle var
        C: KAKS/gabari var, mahalle YOK  (web uygulamasında her tıklanan yer için mahalle bilinmediğinden)
  3) RMSE'ye göre en iyiyi seçer, tüm veriyle eğitir, model_package.joblib olarak kaydeder.
Sonuç tablosu: model_comparison_v2.csv  (R², RMSE, MAE; TL/m²)
"""
import json, datetime
import numpy as np, pandas as pd, joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
import features_local as fl
from model_utils import (SEED, TARGET, RASTER_NUM, BASE_NUM, BASE_CAT, CONFIGS, MODELS,
                         make_model, finalize_columns)
pts = pd.read_csv(fl.POINTS_CSV, encoding='utf-8-sig')

# ---- 1) özellikler: eğitim ve uygulama için aynı kod
feat = fl.all_features(pts['x'], pts['y'])
data = pd.concat([pts.reset_index(drop=True), feat], axis=1)
data = finalize_columns(data)
miss = data[fl.RASTER_BANDS].isna().sum()
if miss.sum():
    bad = data.loc[data[fl.RASTER_BANDS].isna().any(axis=1), 'parcel_id'].tolist()
    print(f'UYARI: {len(bad)} noktada raster değeri yok (raster dışı veya boş piksel): {bad[:10]}...'
          ' Eksik değerler medyan ile doldurulur; bu noktaları GEE sınırlarına göre kontrol edin.')
fl.POINTS_CSV.parent.mkdir(parents=True, exist_ok=True)
data.drop(columns=['ilan_tarihi', 'fiyat_tl', 'kimden', 'konum_tipi'], errors='ignore') \
    .to_csv(fl.POINTS_CSV.parent / 'regression_dataset.csv', index=False, encoding='utf-8-sig')

# ---- 2) özellik kümeleri ve modeller: model_utils.py (uygulama ile ortak)


# mahalle gruplarına göre bölme: bir mahalle ya tamamen eğitimde ya tamamen testte
groups = data['mahalle'].astype(str)
cv = GroupKFold(n_splits=5)
y = data[TARGET].values
rows, oof_all = [], pd.DataFrame({'parcel_id': data['parcel_id'], 'gercek': y})
for cname, (num, cat) in CONFIGS.items():
    X = data[num + cat]
    for mname, algo in MODELS.items():
        pred = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            m = make_model(num, cat, algo).fit(X.iloc[tr], y[tr])
            pred[te] = np.maximum(m.predict(X.iloc[te]), 0)
        rows.append({'Ozellik_kumesi': cname, 'Model': mname,
                     'R2': r2_score(y, pred), 'RMSE_TL_m2': np.sqrt(mean_squared_error(y, pred)),
                     'MAE_TL_m2': mean_absolute_error(y, pred)})
        oof_all[f'{cname}|{mname}'] = pred
        print(f'{cname:24s} {mname:22s} R2={rows[-1]["R2"]:.3f}  RMSE={rows[-1]["RMSE_TL_m2"]:.0f}  MAE={rows[-1]["MAE_TL_m2"]:.0f}')

res = pd.DataFrame(rows).sort_values('RMSE_TL_m2').reset_index(drop=True)
fl.OUT_DIR.mkdir(parents=True, exist_ok=True)
res.round(3).to_csv(fl.OUT_DIR / 'model_comparison_v2.csv', index=False, encoding='utf-8-sig')
oof_all.to_csv(fl.OUT_DIR / 'model_oof_predictions_v2.csv', index=False, encoding='utf-8-sig')
print('\nSIRALAMA (RMSE):\n', res.round(3).to_string(index=False))

# ---- 3) en iyi model: mahalle-siz kümeler (uygulamada kullanılabilir olanlar) arasından
usable = res[~res['Ozellik_kumesi'].str.contains('\\+mahalle|A_')]
best = usable.iloc[0]
num, cat = CONFIGS[best['Ozellik_kumesi']]
final = make_model(num, cat, MODELS[best['Model']]).fit(data[num + cat], y)
package = {
    'model': final, 'num_features': num, 'cat_features': cat,
    'config': best['Ozellik_kumesi'], 'algorithm': best['Model'],
    'cv_metrics': {k: float(best[k]) for k in ['R2', 'RMSE_TL_m2', 'MAE_TL_m2']},
    'n_train': int(len(data)), 'version': 'v1',
    'trained_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).isoformat(timespec='seconds'),
    'reference_parcel': {'area_m2': 500.0, 'tapu': 'Hisseli Tapu', 'yapi_var': 'hayir', 'kaks': np.nan, 'gabari': np.nan},
}
joblib.dump(package, fl.OUT_DIR / 'model_package.joblib')
print(f"\nSeçilen model: {best['Model']}  küme: {best['Ozellik_kumesi']}  CV R2={best['R2']:.3f}  RMSE={best['RMSE_TL_m2']:.0f}")
print('Kaydedildi: model_package.joblib, regression_dataset.csv, model_comparison_v2.csv')
