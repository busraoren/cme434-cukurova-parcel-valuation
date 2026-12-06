"""
08_moran_lisa_shap.py  -  Mekânsal otokorelasyon (Global Moran's I + LISA) ve SHAP açıklaması

Girdi : data/public/regression_dataset.csv   (05 yazar; x, y, unit_tl_m2 ve tüm özellikler)
        outputs/model_package.joblib          (05 yazar; nihai model)
Çıktı : outputs/moran_global.csv, lisa_results.csv, lisa_cluster_map.png
        outputs/shap_importance.csv, shap_importance.png, shap_summary.png

Moran/LISA ayarları (Zeynep'in defteriyle aynı): en yakın 8 komşu (KNN, satır-standardize),
999 permütasyon, anlamlılık düzeyi 0.05, LISA için seed=42.
SHAP değerleri modelin iç ölçeğindedir: log(1 + TL/m²). Pozitif değer tahmini artırır.
"""
import json
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import features_local as fl
import model_utils as mu

OUT = fl.OUT_DIR
OUT.mkdir(parents=True, exist_ok=True)
data = pd.read_csv(fl.POINTS_CSV.parent / 'regression_dataset.csv', encoding='utf-8-sig')
data = mu.finalize_columns(data)
print('İlan sayısı:', len(data))

# ------------------------------------------------------------------ 1) Global Moran + LISA
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local

d = data.dropna(subset=['parcel_id', 'x', 'y', mu.TARGET]).copy().reset_index(drop=True)
w = KNN.from_array(d[['x', 'y']].to_numpy(), k=8)
w.transform = 'R'
y = d[mu.TARGET].to_numpy()

moran = Moran(y, w, permutations=999)
print("\nGLOBAL MORAN'S I")
print(f"  Moran's I = {moran.I:.4f}   beklenen I = {moran.EI:.4f}   z = {moran.z_sim:.2f}   p = {moran.p_sim:.4f}")
pd.DataFrame([{'n': len(d), 'komsu_sayisi_k': 8, 'permutasyon': 999, 'moran_I': moran.I, 'beklenen_I': moran.EI,
               'z_sim': moran.z_sim, 'p_sim': moran.p_sim}]).to_csv(OUT / 'moran_global.csv', index=False)

lisa = Moran_Local(y, w, permutations=999, seed=42)
d['local_moran_I'], d['lisa_p'] = lisa.Is, lisa.p_sim
d['lisa_class'] = pd.Series(lisa.q).map({1: 'High-High', 2: 'Low-High', 3: 'Low-Low', 4: 'High-Low'}).values
d.loc[d['lisa_p'] >= 0.05, 'lisa_class'] = 'Not Significant'
print('\nLISA sınıfları:')
print(d['lisa_class'].value_counts().to_string())
print('Anlamlı parsel sayısı:', int((d['lisa_p'] < 0.05).sum()))
d[['parcel_id', 'x', 'y', 'latitude', 'longitude', mu.TARGET, 'local_moran_I', 'lisa_p', 'lisa_class']] \
    .to_csv(OUT / 'lisa_results.csv', index=False, encoding='utf-8-sig')

colors = {'High-High': '#d7191c', 'Low-High': '#fdae61', 'Low-Low': '#2c7bb6',
          'High-Low': '#abd9e9', 'Not Significant': '#d9d9d9'}
fig, ax = plt.subplots(figsize=(10, 8))
for k, c in colors.items():
    s = d[d['lisa_class'] == k]
    if len(s):
        ax.scatter(s['x'], s['y'], s=28, c=c, edgecolor='#444', linewidth=0.3, label=f'{k} ({len(s)})')
ax.set_title(f"LISA cluster map of land values (n={len(d)}, k=8 nearest neighbours, p<0.05)\n"
             f"Global Moran's I = {moran.I:.3f} (p = {moran.p_sim:.3f})")
ax.set_xlabel('X, UTM 36N (m)'); ax.set_ylabel('Y, UTM 36N (m)')
ax.set_aspect('equal'); ax.legend(title='LISA class', loc='best')
fig.tight_layout(); fig.savefig(OUT / 'lisa_cluster_map.png', dpi=200); plt.close(fig)

# ------------------------------------------------------------------ 2) SHAP (nihai model)
import shap

pkg = joblib.load(OUT / 'model_package.joblib')
num, cat = pkg['num_features'], pkg['cat_features']
try:
    pipe = pkg['model'].regressor_            # TransformedTargetRegressor içindeki eğitilmiş boru hattı
except Exception:
    pkg['model'] = mu.refit(pkg, data); pipe = pkg['model'].regressor_
prep, est = pipe.named_steps['prep'], pipe.named_steps['model']
Xt = prep.transform(data[num + cat])
Xt = Xt.toarray() if hasattr(Xt, 'toarray') else np.asarray(Xt)
names = [n.split('__', 1)[1] for n in prep.get_feature_names_out()]
Xdf = pd.DataFrame(Xt, columns=names)

try:
    sv = shap.TreeExplainer(est)(Xdf).values
    how = 'TreeExplainer'
except Exception:
    bg = Xdf.sample(min(100, len(Xdf)), random_state=mu.SEED)
    expl = shap.Explainer(est.predict, bg, algorithm='permutation', seed=mu.SEED)
    sv = expl(Xdf, max_evals=2 * Xdf.shape[1] + 1).values
    how = 'PermutationExplainer'
print('\nSHAP yöntemi:', how, '| matris:', sv.shape)

def original(name):
    """One-hot / eksiklik göstergesi sütunlarını asıl özelliğe bağlar."""
    if name.startswith('missingindicator_'):
        return name.replace('missingindicator_', '') + ' (missing flag)'
    for c in sorted(cat, key=len, reverse=True):
        if name.startswith(c + '_'):
            return c
    return name

group = pd.Series([original(n) for n in names])
abs_by_col = pd.Series(np.abs(sv).mean(axis=0), index=names)
imp = abs_by_col.groupby(group.values).sum().sort_values(ascending=False)
imp_df = pd.DataFrame({'feature': imp.index, 'mean_abs_shap_log': imp.values,
                       'share_pct': 100 * imp.values / imp.values.sum()})
imp_df.to_csv(OUT / 'shap_importance.csv', index=False)
print('\nEn önemli 12 özellik (ortalama |SHAP|, log ölçeği):')
print(imp_df.head(12).round(4).to_string(index=False))

top = imp_df.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top['feature'], top['mean_abs_shap_log'], color='#2c7bb6')
ax.set_xlabel('Mean |SHAP value| (log(1 + TL/m²) scale)')
ax.set_title(f"Feature importance of the final model ({pkg['algorithm']}, n={len(data)})")
fig.tight_layout(); fig.savefig(OUT / 'shap_importance.png', dpi=200); plt.close(fig)

plt.figure(figsize=(9, 7))
shap.summary_plot(sv, Xdf, max_display=15, show=False)
plt.title('SHAP summary (final model)')
plt.tight_layout(); plt.savefig(OUT / 'shap_summary.png', dpi=200); plt.close('all')

print('\nKaydedildi (outputs/): moran_global.csv, lisa_results.csv, lisa_cluster_map.png,'
      ' shap_importance.csv, shap_importance.png, shap_summary.png')
