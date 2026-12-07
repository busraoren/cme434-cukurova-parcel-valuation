"""
10_tune_models.py  -  Hyper-parameter check for HistGradientBoosting and LightGBM (feature set C)

Random Forest and XGBoost were tuned earlier with RandomizedSearchCV in notebooks/GIS_Projesi_OSM.ipynb.
This script runs the same kind of search for the other two algorithms on the final dataset and reports
  1) the best parameters and their cross-validated score (5-fold GroupKFold by neighbourhood), and
  2) a nested estimate (outer 5-fold by neighbourhood, inner 3-fold search) that is not optimistic,
compared with the fixed settings used in the deployed model (model_utils.py).
Input : data/public/regression_dataset.csv        Output: outputs/tuning_results.csv
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMRegressor

ROOT = Path(os.environ.get('PROJECT_DIR', Path(__file__).resolve().parents[1]))
SEED, TARGET = 42, 'unit_tl_m2'
d = pd.read_csv(ROOT / 'data' / 'public' / 'regression_dataset.csv', encoding='utf-8-sig')
d['landcover'] = d['landcover'].round().astype(int).astype(str)
d['yapi_var'] = d['yapi_var'].fillna('belirsiz')
cat = ['imar', 'tapu', 'yapi_var', 'landcover']                      # feature set C: no neighbourhood
drop = [TARGET, 'parcel_id', 'mahalle', 'latitude', 'longitude', 'x', 'y'] + cat
num = [c for c in d.columns if c not in drop]
X, y, groups = d[num + cat], d[TARGET].values, d['mahalle'].astype(str).values


def model(algo):
    prep = ColumnTransformer([
        ('num', SimpleImputer(strategy='median', add_indicator=True), num),
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=5, sparse_output=False), cat)])
    return TransformedTargetRegressor(regressor=Pipeline([('prep', prep), ('model', algo)]),
                                      func=np.log1p, inverse_func=np.expm1)


SPACES = {
    'HistGradientBoosting': (HistGradientBoostingRegressor(random_state=SEED), {
        'regressor__model__max_iter': [100, 200, 300, 500],
        'regressor__model__learning_rate': [0.02, 0.03, 0.05, 0.1],
        'regressor__model__max_leaf_nodes': [5, 8, 15, 31],
        'regressor__model__min_samples_leaf': [5, 10, 20],
        'regressor__model__l2_regularization': [0.0, 1.0, 5.0]}),
    'LightGBM': (LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1, subsample_freq=1), {
        'regressor__model__n_estimators': [200, 400, 600],
        'regressor__model__learning_rate': [0.02, 0.03, 0.05],
        'regressor__model__num_leaves': [4, 8, 15],
        'regressor__model__min_child_samples': [5, 8, 15],
        'regressor__model__subsample': [0.7, 0.8, 1.0],
        'regressor__model__colsample_bytree': [0.6, 0.8, 1.0]}),
}


def search(algo, space, k):
    return RandomizedSearchCV(model(algo), space, n_iter=30, cv=GroupKFold(n_splits=k),
                              scoring='neg_root_mean_squared_error', random_state=SEED, n_jobs=-1)


rows = []
for name, (algo, space) in SPACES.items():
    s = search(algo, space, 5).fit(X, y, groups=groups)           # 1) plain search (optimistic)
    pred = np.full(len(y), np.nan)                                  # 2) nested: search inside each outer fold
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        inner = search(algo, space, 3).fit(X.iloc[tr], y[tr], groups=groups[tr])
        pred[te] = np.maximum(inner.predict(X.iloc[te]), 0)
    rows.append({'model': name, 'search_cv_RMSE': -s.best_score_,
                 'nested_R2': r2_score(y, pred), 'nested_RMSE': float(np.sqrt(mean_squared_error(y, pred))),
                 'best_params': {k.split('__')[-1]: v for k, v in s.best_params_.items()}})
    print(rows[-1])
out = pd.DataFrame(rows)
(ROOT / 'outputs').mkdir(exist_ok=True)
out.to_csv(ROOT / 'outputs' / 'tuning_results.csv', index=False)
print('Deployed fixed settings (set C, spatial CV): HistGradientBoosting R2 0.589, RMSE 7214 TL/m2')
