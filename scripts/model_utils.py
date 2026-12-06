"""
model_utils.py - ortak model ve özellik tanımları
05_train_compare.py ve web uygulaması AYNI tanımları kullanır (eğitim = uygulama).
"""
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import features_local as fl

SEED = 42
TARGET = 'unit_tl_m2'

RASTER_NUM = [b for b in fl.RASTER_BANDS if b != 'landcover']
BASE_NUM = ['area_m2'] + RASTER_NUM + fl.OSM_COLS
BASE_CAT = ['imar', 'tapu', 'yapi_var', 'landcover']
CONFIGS = {
    'A_eski_kurulum':         (BASE_NUM,                      BASE_CAT + ['mahalle']),
    'B_kaks_gabari+mahalle':  (BASE_NUM + ['kaks', 'gabari'], BASE_CAT + ['mahalle']),
    'C_kaks_gabari-mahalle':  (BASE_NUM + ['kaks', 'gabari'], BASE_CAT),
}
MODELS = {
    'Random Forest': RandomForestRegressor(n_estimators=400, min_samples_split=2, min_samples_leaf=2,
                                           max_features=0.7, max_depth=30, random_state=SEED, n_jobs=-1),
    'XGBoost': XGBRegressor(n_estimators=400, max_depth=2, learning_rate=0.03, subsample=1.0,
                            colsample_bytree=1.0, min_child_weight=3, random_state=SEED, n_jobs=-1),
    'LightGBM': LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=8, min_child_samples=8,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                              n_jobs=-1, verbose=-1),
    'HistGradientBoosting': HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                          l2_regularization=1.0, random_state=SEED),
}


def finalize_columns(df):
    """Kategorik sütunları eğitimdeki biçime getirir (landcover -> metin, yapi_var -> 'belirsiz')."""
    d = df.copy()
    if 'landcover' in d:
        d['landcover'] = pd.to_numeric(d['landcover'], errors='coerce').round().astype('Int64').astype(str)
    if 'yapi_var' in d:
        d['yapi_var'] = d['yapi_var'].fillna('belirsiz')
    return d


def make_model(num, cat, algo):
    prep = ColumnTransformer([
        ('num', SimpleImputer(strategy='median', add_indicator=True), num),   # eksik KAKS/gabari -> medyan + "eksikti" işareti
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=5, sparse_output=False), cat),
    ])
    return TransformedTargetRegressor(regressor=Pipeline([('prep', prep), ('model', clone(algo))]),
                                      func=np.log1p, inverse_func=np.expm1)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {'R2': float(r2_score(y, p)), 'RMSE_TL_m2': float(np.sqrt(mean_squared_error(y, p))),
            'MAE_TL_m2': float(mean_absolute_error(y, p))}


def spatial_blocks(x, y, k=10):
    """Koordinatlara göre k mekânsal blok (mahalle bilgisi olmayan veri için)."""
    k = max(2, min(k, len(x) // 5))
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(np.column_stack([x, y]))


def refit(pkg, data):
    """Paketteki ayarlarla (algoritma, özellikler) modeli verilen veriyle sıfırdan eğitir."""
    d = finalize_columns(data)
    num, cat = pkg['num_features'], pkg['cat_features']
    return make_model(num, cat, MODELS[pkg['algorithm']]).fit(d[num + cat], d[TARGET].values)


def paired_update_eval(base, new, pkg, n_splits=5, n_blocks=10):
    """Güncelleme öncesi/sonrası karşılaştırması (aynı test satırlarında):
       her mekânsal blok katında
         'önce'  = yalnızca ESKİ satırlarla eğitilen model,
         'sonra' = eski + YENİ satırlarla eğitilen model,
       aynı test satırlarında değerlendirilir. Ayrıca mevcut (eski) modelin yeni satırlardaki hatası ölçülür."""
    data = pd.concat([finalize_columns(base).assign(_yeni=False), finalize_columns(new).assign(_yeni=True)],
                     ignore_index=True)
    num, cat = pkg['num_features'], pkg['cat_features']
    algo = MODELS[pkg['algorithm']]
    X, y, is_new = data[num + cat], data[TARGET].values, data['_yeni'].values
    blocks = spatial_blocks(data['x'].values, data['y'].values, n_blocks)
    before, after = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(blocks)))).split(X, y, blocks):
        m_after = make_model(num, cat, algo).fit(X.iloc[tr], y[tr])
        tr_old = tr[~is_new[tr]]
        m_before = make_model(num, cat, algo).fit(X.iloc[tr_old], y[tr_old])
        after[te] = np.maximum(m_after.predict(X.iloc[te]), 0)
        before[te] = np.maximum(m_before.predict(X.iloc[te]), 0)
    old_on_new = np.maximum(pkg['model'].predict(X[is_new]), 0)      # eski modelin hiç görmediği satırlar
    out = {
        'tum_satirlar': {'once': metrics(y, before), 'sonra': metrics(y, after)},
        'yeni_satirlar': {'once': metrics(y[is_new], before[is_new]), 'sonra': metrics(y[is_new], after[is_new])},
        'eski_model_yeni_satirlarda': metrics(y[is_new], old_on_new),
        'n_eski': int((~is_new).sum()), 'n_yeni': int(is_new.sum()), 'n_blok': int(len(np.unique(blocks))),
    }
    return out, data.assign(pred_oof=after)
