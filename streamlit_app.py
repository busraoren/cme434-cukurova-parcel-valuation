"""
Streamlit web GIS uygulaması - Çukurova arsa değerleme karar destek sistemi (CME434).
Tüm hesaplamalar uygulamanın kendi arka ucunda (app_data/) yapılır; Google/Earth Engine/harici API çağrılmaz.
Çevrimiçi altlık harita yalnızca isteğe bağlı arka plandır; sistem onsuz da çalışır.
"""
import os, sys, io, json, datetime
from pathlib import Path
import numpy as np, pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
APPDATA = Path(os.environ.get('APP_DATA', ROOT / 'app_data'))
os.environ['STACK_TIF'] = str(APPDATA / 'features_stack_30m.tif')
os.environ['OSM_GPKG'] = str(APPDATA / 'osm_layers.gpkg')
for p in (ROOT, ROOT / 'scripts'):
    sys.path.insert(0, str(p))

import folium
from streamlit_folium import st_folium
import app_config as cfg
import app_lib as lib
import model_utils as mu
import features_local as fl

st.set_page_config(page_title='Çukurova Arsa Değerleme', page_icon='🗺️', layout='wide')


@st.cache_resource(show_spinner='Veri katmanları yükleniyor (ilk açılışta biraz sürer)…')
def get_resources():
    return lib.load_resources(APPDATA)


R = get_resources()
S = st.session_state
TL = lambda v: f'{v:,.0f}'.replace(',', '.')          # 1.234.567 biçimi


def vkey(pkg):
    return f"{pkg['version']}|{pkg['trained_at']}"


if 'pkg' not in S:
    S.pkg = R['pkg']
    S.train = R['train'].copy()
    S.history = [{'Sürüm': R['pkg']['version'], 'Tarih': R['pkg']['trained_at'][:16].replace('T', ' '),
                  'Eğitim satırı': R['pkg']['n_train'], 'R²': R['pkg']['cv_metrics']['R2'],
                  'RMSE (TL/m²)': R['pkg']['cv_metrics']['RMSE_TL_m2'], 'MAE (TL/m²)': R['pkg']['cv_metrics']['MAE_TL_m2'],
                  'Not': 'Başlangıç modeli (mahalle bazlı çapraz doğrulama)'}]
    S.point = None
    S.last_click = None
    S.sel_listing = None
    S.sc_point = None
    S.sc_last = None
    S.report = None


# ------------------------------------------------------------------ ortak bileşenler
def link(label, url):
    return f'[{label}]({url})' if url else f'{label}: _yayın sonrası eklenecek_'


def header(title):
    st.markdown(f'#### {cfg.TITLE}')
    members = ' · '.join(f'[{n}]({u}) ({no})' for n, no, u in cfg.MEMBERS)
    st.caption(f'{cfg.COURSE}  |  {members}  |  **Supervisor: {cfg.SUPERVISOR}**')
    st.caption(' · '.join([link('GitHub', cfg.REPO_URL), link('Zenodo DOI', cfg.ZENODO_DOI_URL), link('Canlı uygulama', cfg.APP_URL)]))
    st.warning(cfg.DISCLAIMER, icon='⚠️')
    st.header(title)


def footer():
    st.divider()
    members = ', '.join(f'{n} ({no})' for n, no, _ in cfg.MEMBERS)
    st.caption(f'{cfg.TITLE} — {cfg.COURSE} — {members} — Supervisor: {cfg.SUPERVISOR}')
    st.caption(cfg.DISCLAIMER)


def legend_classes():
    html = ''.join(f'<span style="display:inline-block;margin-right:14px"><span style="display:inline-block;width:14px;height:14px;'
                   f'background:{c};border:1px solid #555;vertical-align:middle"></span> {l}</span>'
                   for c, l in zip(lib.CLASS_COLORS, lib.CLASS_LABELS))
    st.markdown(f'**Fiyat endeksi (çalışma alanı medyanı = 100):** {html}', unsafe_allow_html=True)


def legend_diverging(vmax):
    st.markdown(f'**Değişim (%):** <span style="display:inline-block;width:220px;height:12px;vertical-align:middle;'
                f'background:linear-gradient(90deg,#053061,#f7f7f7,#67001f)"></span> −{vmax:g}% … 0 … +{vmax:g}%',
                unsafe_allow_html=True)


def tapu_options():
    t = sorted(S.train['tapu'].dropna().astype(str).unique().tolist())
    return t or ['Hisseli Tapu']


def parcel_inputs(key, container=st, area=500.0, imar=None):
    opts = R['imar_options']
    imar = container.selectbox('İmar durumu', opts, index=opts.index(imar) if imar in opts else (opts.index('Konut') if 'Konut' in opts else 0), key=f'{key}_imar')
    area = container.number_input('Parsel alanı (m²)', 20.0, 5_000_000.0, float(area), step=50.0, key=f'{key}_area')
    tl = tapu_options()
    tapu = container.selectbox('Tapu durumu', tl, index=tl.index('Hisseli Tapu') if 'Hisseli Tapu' in tl else 0, key=f'{key}_tapu')
    yapi = container.selectbox('Üzerinde yapı var mı?', ['hayir', 'evet', 'belirsiz'], key=f'{key}_yapi')
    c1, c2 = container.columns(2)
    k_un = c1.checkbox('KAKS bilinmiyor', True, key=f'{key}_kun')
    kaks = np.nan if k_un else c1.number_input('KAKS (emsal)', 0.0, 20.0, 0.5, 0.05, key=f'{key}_kaks')
    g_un = c2.checkbox('Gabari bilinmiyor', True, key=f'{key}_gun')
    gabari = np.nan if g_un else c2.number_input('Gabari (m)', 0.0, 300.0, 9.5, 0.5, key=f'{key}_gab')
    return {'imar': imar, 'area_m2': area, 'tapu': tapu, 'yapi_var': yapi, 'kaks': kaks, 'gabari': gabari}


@st.cache_data(show_spinner=False)
def grid_prediction(_pkg, version, imar, area, tapu, yapi, kaks, gabari):
    params = {'imar': imar, 'area_m2': area, 'tapu': tapu, 'yapi_var': yapi, 'kaks': kaks, 'gabari': gabari}
    pred = lib.predict_frame(_pkg, R['grid'], params)
    return pred, lib.to_index(pred)


def gp(params):
    return grid_prediction(S.pkg, vkey(S.pkg), params['imar'], params['area_m2'], params['tapu'], params['yapi_var'],
                           float(params['kaks']), float(params['gabari']))


def listing_table():
    """Her ilan için: tahmin (çapraz doğrulama), oran, adil fiyat etiketi, konum endeksi ve sınıfı."""
    t = S.train.copy()
    t['tahmin_tl_m2'] = t['pred_oof']
    t['istenen_tahmin_orani'] = t['unit_tl_m2'] / t['tahmin_tl_m2']
    t['konum_endeksi'] = np.nan
    for imar, idx in t.groupby('imar').groups.items():
        params = lib.default_params(S.pkg) | {'imar': imar}
        _, ind = gp(params)
        t.loc[idx, 'konum_endeksi'] = lib.nearest_cell_values(R, ind, t.loc[idx, 'x'], t.loc[idx, 'y'])
    cls = lib.classify_index(t['konum_endeksi'].values)
    t['deger_sinifi'] = [lib.CLASS_LABELS[c] if c >= 0 else 'Bilinmiyor' for c in cls]
    return t


def base_map(zoom=11):
    m = folium.Map(location=R['center'], zoom_start=zoom, tiles=None, control_scale=True)
    if S.get('basemap', True):
        folium.TileLayer('OpenStreetMap', name='Altlık harita (çevrimiçi, isteğe bağlı)').add_to(m)
    folium.GeoJson(R['poly_geojson'], name='Çalışma alanı (Çukurova)',
                   style_function=lambda f: {'fill': False, 'color': '#111', 'weight': 2}).add_to(m)
    m.fit_bounds(R['bounds_ll'])
    return m


def add_overlay(m, uri_bounds, name, opacity=0.75):
    uri, bounds = uri_bounds
    folium.raster_layers.ImageOverlay(image=uri, bounds=bounds, opacity=opacity, name=name).add_to(m)


def add_listings(m, t, color_by='class', numbered=None):
    for i, r in t.iterrows():
        c = lib.CLASS_COLORS[lib.CLASS_LABELS.index(r['deger_sinifi'])] if r['deger_sinifi'] in lib.CLASS_LABELS else '#888'
        tip = (f"{r['parcel_id']} · {r['imar']} · {r['area_m2']:.0f} m²<br>İstenen: {TL(r['unit_tl_m2'])} TL/m² · "
               f"Tahmin: {TL(r['tahmin_tl_m2'])} TL/m²")
        folium.CircleMarker([r['latitude'], r['longitude']], radius=5, color='#222', weight=1, fill=True,
                            fill_color=c, fill_opacity=0.95, tooltip=tip).add_to(m)


def finish_map(m, key, returned=None, height=560):
    folium.LayerControl(collapsed=True).add_to(m)
    return st_folium(m, height=height, use_container_width=True, returned_objects=returned or [], key=key)


def stats_note():
    cv = S.pkg['cv_metrics']
    st.caption(f"Model {S.pkg['version']} ({S.pkg['algorithm']}), eğitim: {S.pkg['trained_at'][:10]}, {S.pkg['n_train']} ilan. "
               f"Çapraz doğrulama: R² = {cv['R2']:.2f}, MAE ≈ {TL(cv['MAE_TL_m2'])} TL/m², RMSE ≈ {TL(cv['RMSE_TL_m2'])} TL/m². "
               'Tek tek parsel tahminleri bu mertebede sapabilir.')


# ------------------------------------------------------------------ sayfalar
def page_map():
    header('1. Harita ve değer tahmini')
    st.write('Haritada herhangi bir yere tıklayın ya da bir ilan işaretçisine tıklayın; konumun tahmini değeri ve ilan ayrıntıları yanda görünür.')
    t = listing_table()
    left, right = st.columns([3, 2])
    box_in, box_out = right.container(), right.container()
    with box_in:
        st.subheader('Referans parsel')
        params = parcel_inputs('map')
        show_idx = st.checkbox('Fiyat endeksi katmanını göster', True)
        show_lst = st.checkbox('İlanları göster (renk = değer sınıfı)', True)
        opts = ['—'] + t['parcel_id'].tolist()
        sel = st.selectbox('İlan seç', opts, index=opts.index(S.sel_listing) if S.sel_listing in opts else 0)
        if sel != '—' and sel != S.sel_listing:
            S.sel_listing = sel
            r = t[t['parcel_id'] == sel].iloc[0]
            S.point = (float(r['latitude']), float(r['longitude']))
        elif sel == '—' and S.sel_listing is not None and S.last_click is None:
            S.sel_listing = None
    with left:
        m = base_map()
        _, idx = gp(params)
        if show_idx:
            add_overlay(m, lib.overlay_classes(R, idx), f"Fiyat endeksi ({params['imar']})")
        if show_lst:
            add_listings(m, t)
        if S.point:
            folium.Marker(S.point, tooltip='Seçili nokta', icon=folium.Icon(color='black', icon='info-sign')).add_to(m)
        out = finish_map(m, 'map_main', ['last_clicked'])
        legend_classes()
    clk = out.get('last_clicked') if out else None
    if clk and clk != S.last_click:
        S.last_click = clk
        S.point = (clk['lat'], clk['lng'])
        xy = lib.TO_UTM.transform(clk['lng'], clk['lat'])
        d = np.hypot(t['x'] - xy[0], t['y'] - xy[1])
        S.sel_listing = t.loc[d.idxmin(), 'parcel_id'] if show_lst and d.min() < 150 else None
        st.rerun()
    with box_out:
        st.subheader('Sonuç')
        if not S.point:
            st.info('Henüz bir nokta seçilmedi.')
        else:
            lat, lon = S.point
            pred, inside, feat = lib.predict_point(R, S.pkg, lat, lon, params)
            st.write(f'Konum: **{lat:.5f}, {lon:.5f}**')
            if pred is None:
                st.error('Bu nokta raster katmanlarının kapsamı dışında; tahmin yapılamadı.')
            else:
                if not inside:
                    st.warning('Nokta Çukurova ilçe sınırı dışında: model yalnızca bu ilçe için eğitildi.')
                _, ind = gp(params)
                index = pred / np.nanmedian(gp(params)[0]) * 100
                c1, c2 = st.columns(2)
                c1.metric('Tahmini değer', f'{TL(pred)} TL/m²')
                c2.metric('Parsel toplamı', f"{TL(pred * params['area_m2'])} TL")
                c1.metric('Fiyat endeksi', f'{index:.0f}')
                c2.metric('Değer sınıfı', lib.CLASS_LABELS[int(lib.classify_index([index])[0])].split(' (')[0])
                with st.expander('Bu nokta için hesaplanan özellikler'):
                    st.dataframe(feat.drop(columns=['x', 'y']).T.rename(columns={0: 'değer'}).round(3))
            if S.sel_listing:
                r = t[t['parcel_id'] == S.sel_listing]
                if len(r):
                    r = r.iloc[0]
                    st.markdown('**İlan ayrıntıları**')
                    st.write(f"İlan: `{r['parcel_id']}` · {r['imar']} · {r['area_m2']:.0f} m² · {r.get('tapu', '')} · "
                             f"KAKS {r['kaks'] if pd.notna(r['kaks']) else '—'} · Gabari {r['gabari'] if pd.notna(r['gabari']) else '—'} · "
                             f"Mahalle: {r.get('mahalle', '—')} · Tarih: {r.get('ilan_tarihi', '—')}")
                    st.write(f"İstenen: **{TL(r['fiyat_tl'])} TL** ({TL(r['unit_tl_m2'])} TL/m²) · "
                             f"Model tahmini (çapraz doğrulama): **{TL(r['tahmin_tl_m2'])} TL/m²** · "
                             f"Oran: {r['istenen_tahmin_orani']:.2f} → {lib.fair_label(r['istenen_tahmin_orani'])}")
        stats_note()
    footer()


def page_fair():
    header('2. Adil fiyat kontrolü (alıcılar için)')
    st.write('İlandaki fiyatı modelin tahminiyle karşılaştırır: düşük fiyatlı, makul ya da pahalı.')
    t = listing_table()
    src = st.radio('Konum kaynağı', ['Listedeki ilan', 'Haritada seçtiğim nokta', 'Koordinat gireceğim'], horizontal=True)
    tol = st.slider('Makul aralık (± %)', 5, 40, 15) / 100
    lat = lon = None
    area0, imar0, price0, pred_cv = 500.0, None, 1_000_000.0, None
    if src == 'Listedeki ilan':
        pid = st.selectbox('İlan', t['parcel_id'].tolist())
        r = t[t['parcel_id'] == pid].iloc[0]
        lat, lon, area0, imar0, price0 = r['latitude'], r['longitude'], r['area_m2'], r['imar'], float(r['fiyat_tl'])
        pred_cv = r['tahmin_tl_m2']
    elif src == 'Haritada seçtiğim nokta':
        if S.point:
            lat, lon = S.point
            st.write(f'Seçili nokta: {lat:.5f}, {lon:.5f}')
        else:
            st.info('Önce "1. Harita" sayfasında bir noktaya tıklayın.')
    else:
        c1, c2 = st.columns(2)
        lat = c1.number_input('Enlem', 36.0, 38.0, float(R['center'][0]), format='%.5f')
        lon = c2.number_input('Boylam', 34.0, 37.0, float(R['center'][1]), format='%.5f')
    params = parcel_inputs('fair', area=area0, imar=imar0)
    price = st.number_input('İstenen toplam fiyat (TL)', 10_000.0, 10_000_000_000.0, float(max(price0, 10_000.0)), step=50_000.0)
    if lat is None:
        footer(); return
    pred, inside, _ = lib.predict_point(R, S.pkg, lat, lon, params)
    if src == 'Listedeki ilan' and pred_cv is not None and pd.notna(pred_cv):
        pred_used, note = pred_cv, 'Listedeki ilan için çapraz doğrulama tahmini kullanıldı (model bu ilanı eğitimde görmemişti).'
    else:
        pred_used, note = pred, ''
    if pred_used is None:
        st.error('Bu nokta raster kapsamı dışında; tahmin yapılamadı.'); footer(); return
    if not inside:
        st.warning('Konum Çukurova ilçe sınırı dışında: tahmin güvenilir değildir.')
    asking = price / params['area_m2']
    ratio = asking / pred_used
    label = lib.fair_label(ratio, tol)
    c1, c2, c3 = st.columns(3)
    c1.metric('İstenen', f'{TL(asking)} TL/m²')
    c2.metric('Model tahmini', f'{TL(pred_used)} TL/m²', f'{(ratio - 1) * 100:+.0f}% fark (istenen − tahmin)', delta_color='off')
    c3.metric('Tahmini toplam', f"{TL(pred_used * params['area_m2'])} TL")
    msg = f'**{label}** — istenen fiyat, tahmin edilen değerin {ratio * 100:.0f}%\'i (eşik ±{tol * 100:.0f}%).'
    (st.success if label == lib.FAIR_LABELS['alt'] else st.info if label == lib.FAIR_LABELS['makul'] else st.error)(msg)
    st.bar_chart(pd.DataFrame({'TL/m²': [asking, pred_used]}, index=['İstenen', 'Model tahmini']))
    if note:
        st.caption(note)
    stats_note()
    footer()


def page_search():
    header('3. Bütçeye göre ilan arama (en iyi değer)')
    t = listing_table()
    c1, c2, c3 = st.columns(3)
    budget = c1.number_input('Azami bütçe (TL)', 0.0, 1e11, float(t['fiyat_tl'].quantile(0.75)), step=100_000.0)
    amin, amax = float(t['area_m2'].min()), float(t['area_m2'].max())
    arng = c2.slider('Alan (m²)', amin, amax, (amin, min(amax, max(amin + 1, t['area_m2'].quantile(0.9)))))
    imar = c3.multiselect('İmar durumu', R['imar_options'], default=R['imar_options'])
    topn = st.slider('Haritada gösterilecek en iyi seçenek sayısı', 3, 30, 10)
    f = t[(t['fiyat_tl'] <= budget) & t['area_m2'].between(*arng) & t['imar'].isin(imar)].copy()
    f['fark_pct'] = (f['istenen_tahmin_orani'] - 1) * 100
    f = f.sort_values('istenen_tahmin_orani').reset_index(drop=True)
    st.write(f'**{len(f)}** ilan bulundu. Sıralama: istenen fiyatın tahmine oranı en düşük olan ilan = en iyi değer.')
    m = base_map()
    for i, r in f.head(topn).iterrows():
        folium.Marker([r['latitude'], r['longitude']],
                      icon=folium.DivIcon(html=f'<div style="background:#1a9850;color:#fff;border-radius:50%;width:22px;height:22px;'
                                               f'text-align:center;line-height:22px;font-weight:bold;border:1px solid #fff">{i + 1}</div>'),
                      tooltip=f"#{i + 1} {r['parcel_id']} · {r['imar']} · {r['area_m2']:.0f} m² · {TL(r['fiyat_tl'])} TL · "
                              f"istenen/tahmin {r['istenen_tahmin_orani']:.2f}").add_to(m)
    finish_map(m, 'map_search')
    show = f[['parcel_id', 'imar', 'area_m2', 'fiyat_tl', 'unit_tl_m2', 'tahmin_tl_m2', 'fark_pct', 'mahalle']].rename(columns={
        'parcel_id': 'İlan', 'imar': 'İmar', 'area_m2': 'm²', 'fiyat_tl': 'Fiyat (TL)', 'unit_tl_m2': 'İstenen TL/m²',
        'tahmin_tl_m2': 'Tahmin TL/m²', 'fark_pct': 'Fark %', 'mahalle': 'Mahalle'})
    st.dataframe(show.round(0), width='stretch', hide_index=True)
    stats_note()
    footer()


def page_filter():
    header('4. Filtreleme ve görselleştirme (imar durumu ve değer sınıfı)')
    t = listing_table()
    c1, c2 = st.columns(2)
    imar = c1.multiselect('İmar durumu (ilanlar için)', R['imar_options'], default=R['imar_options'])
    classes = c2.multiselect('Değer sınıfı', lib.CLASS_LABELS, default=lib.CLASS_LABELS)
    gimar = st.selectbox('Tahmin katmanı için referans imar', R['imar_options'],
                         index=R['imar_options'].index('Konut') if 'Konut' in R['imar_options'] else 0)
    vis = [lib.CLASS_LABELS.index(c) for c in classes]
    params = lib.default_params(S.pkg) | {'imar': gimar}
    _, idx = gp(params)
    m = base_map()
    add_overlay(m, lib.overlay_classes(R, idx, visible=vis), f'Tahmin sınıfları ({gimar})', 0.7)
    f = t[t['imar'].isin(imar) & t['deger_sinifi'].isin(classes)]
    add_listings(m, f)
    finish_map(m, 'map_filter')
    legend_classes()
    st.write(f'Filtreye uyan ilan: **{len(f)}** / {len(t)}')
    cnt = f['deger_sinifi'].value_counts().reindex(lib.CLASS_LABELS).fillna(0)
    st.bar_chart(cnt.rename('İlan sayısı'))
    st.dataframe(f[['parcel_id', 'imar', 'area_m2', 'unit_tl_m2', 'tahmin_tl_m2', 'konum_endeksi', 'deger_sinifi', 'mahalle']].round(1),
                 width='stretch', hide_index=True)
    stats_note()
    footer()


def page_index():
    header('5. Arsa fiyat endeksi haritası')
    st.write('Referans parsel için her 60 m\'lik hücrenin tahmini TL/m² değeri, çalışma alanı medyanı = 100 olacak şekilde endekse çevrilmiştir.')
    params = parcel_inputs('idx', container=st.expander('Referans parsel ayarları', expanded=False), area=500.0)
    pred, idx = gp(params)
    m = base_map()
    add_overlay(m, lib.overlay_classes(R, idx), f"Fiyat endeksi ({params['imar']})")
    finish_map(m, 'map_idx', height=600)
    legend_classes()
    cls = lib.classify_index(idx)
    cell_km2 = (R['meta']['grid']['res'] / 1000) ** 2
    tab = pd.DataFrame({'Sınıf': lib.CLASS_LABELS,
                        'Alan (km²)': [round((cls == i).sum() * cell_km2, 1) for i in range(5)],
                        'Pay (%)': [round(100 * (cls == i).mean(), 1) for i in range(5)]})
    c1, c2 = st.columns(2)
    c1.dataframe(tab, hide_index=True, width='stretch')
    c2.write(f"Medyan: **{TL(np.nanmedian(pred))} TL/m²** (endeks 100) · %5–%95 aralığı: {TL(np.nanpercentile(pred, 5))}–{TL(np.nanpercentile(pred, 95))} TL/m²")
    df = pd.DataFrame({'enlem': R['grid']['lat'], 'boylam': R['grid']['lon'], 'x_utm36n': R['grid']['x'], 'y_utm36n': R['grid']['y'],
                       'tahmin_tl_m2': pred.round(1), 'fiyat_endeksi': idx.round(1)})
    st.download_button('Izgara sonuçlarını indir (CSV)', df.to_csv(index=False).encode('utf-8-sig'),
                       f"fiyat_endeksi_{params['imar']}_{S.pkg['version']}.csv", 'text/csv')
    st.download_button('Fiyat endeksi GeoTIFF (UTM 36N, 60 m)', lib.geotiff_bytes(R, idx),
                       f"fiyat_endeksi_{params['imar']}_{S.pkg['version']}.tif", 'image/tiff')
    st.caption('Not: 30 m çözünürlüklü statik haritalar (06_predict_grid.py çıktıları) depoda ayrıca bulunur; uygulama, senaryo ve yeniden eğitim hızlı olsun diye 60 m ızgara kullanır.')
    stats_note()
    footer()


def page_scenario():
    header('6. Senaryo analizi')
    st.write('Bir değişiklik yapıldığında modelin tahmin ettiği değerlerin nasıl değiştiğini gösterir. '
             'Bu bir nedensellik iddiası değil, modelin değişikliklere duyarlılığıdır.')
    kind = st.radio('Senaryo', ['KAKS (emsal) değişikliği', 'Yeni park ekle', 'Yeni toplu taşıma / metro durağı ekle'], horizontal=True)
    params = parcel_inputs('sc', container=st.expander('Referans parsel ayarları', expanded=False))
    vmax = 10.0
    stat_rows = []
    if kind.startswith('KAKS'):
        c1, c2 = st.columns(2)
        base_un = c1.checkbox('Başlangıç KAKS bilinmiyor', True)
        base_k = np.nan if base_un else c1.number_input('Başlangıç KAKS', 0.0, 20.0, 0.5, 0.05, key='sc_k0')
        new_k = c2.number_input('Senaryo KAKS', 0.0, 20.0, 1.5, 0.05, key='sc_k1')
        p0, p1 = params | {'kaks': base_k}, params | {'kaks': new_k}
        pred0, pred1 = (lib.predict_frame(S.pkg, R['grid'], p) for p in (p0, p1))
        d = np.zeros(len(pred0), bool) | True
        where = 'tüm ilçe'
        dist = None
    else:
        st.write('Haritada eklemek istediğiniz yere tıklayın (aşağıdaki haritada).')
        rad = st.slider('Park yarıçapı (m)', 50, 500, 100, 25) if 'park' in kind else 0
        if S.sc_point is None:
            S.sc_point = (float(R['center'][0]), float(R['center'][1]))
        lat, lon = S.sc_point
        key = 'park' if 'park' in kind else 'transit'
        G1, dist = lib.scenario_features(R, key, lat, lon, rad)
        pred0 = lib.predict_frame(S.pkg, R['grid'], params)
        pred1 = lib.predict_frame(S.pkg, G1, params)
    delta = (pred1 / np.maximum(pred0, 1e-9) - 1) * 100
    m = base_map()
    add_overlay(m, lib.overlay_diverging(R, delta, vmax), 'Tahmin değişimi (%)', 0.85)
    if not kind.startswith('KAKS'):
        folium.Marker(S.sc_point, tooltip='Eklenen nesne', icon=folium.Icon(color='green', icon='plus')).add_to(m)
        out = finish_map(m, 'map_sc', ['last_clicked'], height=560)
        clk = out.get('last_clicked') if out else None
        if clk and clk != S.sc_last:
            S.sc_last = clk
            S.sc_point = (clk['lat'], clk['lng'])
            st.rerun()
    else:
        finish_map(m, 'map_sc_k', height=560)
    legend_diverging(vmax)
    changed = np.abs(delta) > 0.5
    rows = [('Tüm ilçe (ortalama)', delta.mean(), changed.mean() * 100)]
    if dist is not None:
        for r_m in (500, 1000, 2000):
            sel = dist <= r_m
            rows.append((f'Nesneye {r_m} m içinde', delta[sel].mean() if sel.any() else np.nan, changed[sel].mean() * 100 if sel.any() else np.nan))
    tab = pd.DataFrame(rows, columns=['Bölge', 'Ort. değişim (%)', '>%0,5 değişen hücre payı (%)']).round(2)
    c1, c2 = st.columns(2)
    c1.dataframe(tab, hide_index=True, width='stretch')
    c2.metric('En büyük artış', f'{delta.max():+.1f}%')
    c2.metric('En büyük düşüş', f'{delta.min():+.1f}%')
    if not changed.any():
        st.info('Model bu senaryoya hiç duyarlı değil: eğitim verisinde bu özelliğin etkisini öğrenmemiş olabilir. Bu da bir bulgudur.')
    out_df = pd.DataFrame({'enlem': R['grid']['lat'], 'boylam': R['grid']['lon'], 'once_tl_m2': pred0.round(1),
                           'sonra_tl_m2': pred1.round(1), 'degisim_pct': delta.round(2)})
    st.download_button('Senaryo sonuçlarını indir (CSV)', out_df.to_csv(index=False).encode('utf-8-sig'), 'senaryo_sonuclari.csv', 'text/csv')
    stats_note()
    footer()


def fmt_metrics(d):
    return {'R²': round(d['R2'], 3), 'RMSE (TL/m²)': round(d['RMSE_TL_m2']), 'MAE (TL/m²)': round(d['MAE_TL_m2'])}


def page_upload():
    header('7. Veri yükle ve modeli güncelle')
    st.write('Yeni ilan (etiket) verisini CSV veya GeoJSON olarak yükleyin. Özellikler (NDVI, mesafeler vb.) uygulamanın kendi '
             'raster/vektör katmanlarından yerelde hesaplanır. Sonra modeli yeniden eğitip önce/sonra doğruluğu karşılaştırın.')
    st.download_button('Şablon CSV indir', lib.template_csv(), 'sablon_yeni_ilanlar.csv', 'text/csv')
    with st.expander('Şablon kuralları'):
        st.markdown('- **Zorunlu:** `latitude`, `longitude` (WGS84, ondalık derece), `imar`, `area_m2` ve `fiyat_tl` (ya da `unit_tl_m2`).\n'
                    '- **İsteğe bağlı:** `tapu`, `kaks`, `gabari`, `yapi_var` (evet/hayir), `ilan_tarihi`, `mahalle`, `parcel_id`.\n'
                    '- **İsteğe bağlı özellik verisi:** NDVI, `dist_park` vb. özellik sütunlarını (`docs/data_dictionary.md`) kendi değerlerinizle '
                    'doldurursanız yerelde hesaplanan değerlerin yerine geçer.\n'
                    '- Sayıları sade yazın (1500000 ya da 1500000.5). Konumlar Çukurova ilçe sınırı içinde olmalı. GeoJSON\'da nokta geometrisi kullanın.')
    up = st.file_uploader('CSV veya GeoJSON dosyası', type=['csv', 'geojson', 'json'])
    drop_bad = st.checkbox('Hatalı satırları atla, geçerli olanları kullan', True)
    clean = None
    if up is not None:
        df, errs0 = lib.read_upload(up.name, up.getvalue())
        if df is None:
            for e in errs0:
                st.error(e)
        else:
            clean, errs, warns = lib.validate_upload(df, R, drop_bad)
            for e in errs0 + warns:
                st.warning(e)
            if errs:
                with st.expander(f'{len(errs)} hata mesajı', expanded=clean is None):
                    for e in errs:
                        st.error(e)
            if clean is not None:
                st.success(f'{len(clean)} geçerli satır bulundu.')
                st.dataframe(clean.drop(columns=['_satir']).head(20), width='stretch', hide_index=True)
    if clean is not None:
        n_ok = len(clean)
        if n_ok < 10:
            st.error('Yeniden eğitim için en az 10 geçerli satır gerekir (mekânsal çapraz doğrulama için).')
        elif st.button('Modeli güncelle', type='primary'):
            with st.spinner('Özellikler hesaplanıyor, model yeniden eğitiliyor…'):
                new, n_off = lib.build_new_rows(R, clean)
                if n_off:
                    st.warning(f'{n_off} satırda raster değeri yok; eksik değerler medyanla doldurulacak.')
                before_pred, before_idx = gp(lib.default_params(S.pkg))
                class_before = lib.classify_index(before_idx)
                rep, combined = mu.paired_update_eval(S.train, new, S.pkg)
                new_model = mu.refit(S.pkg, combined.drop(columns=['pred_oof', '_yeni']))
                ver = f"v{int(S.pkg['version'].lstrip('v')) + 1}"
                pkg2 = dict(S.pkg)
                pkg2.update({'model': new_model, 'version': ver, 'n_train': int(len(combined)),
                             'trained_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).isoformat(timespec='seconds'),
                             'cv_metrics': rep['tum_satirlar']['sonra']})
                S.pkg, S.train = pkg2, combined.drop(columns=['_yeni'])
                S.history.append({'Sürüm': ver, 'Tarih': pkg2['trained_at'][:16].replace('T', ' '), 'Eğitim satırı': len(combined),
                                  'R²': rep['tum_satirlar']['sonra']['R2'], 'RMSE (TL/m²)': rep['tum_satirlar']['sonra']['RMSE_TL_m2'],
                                  'MAE (TL/m²)': rep['tum_satirlar']['sonra']['MAE_TL_m2'],
                                  'Not': f"{len(new)} yeni ilan eklendi (mekânsal blok çapraz doğrulama)"})
                S.report = {'rep': rep, 'ver': ver, 'class_before': class_before, 'median_before': float(np.nanmedian(before_pred))}
            st.rerun()
    rp = S.report
    if rp:
        rep = rp['rep']
        st.subheader(f"Güncelleme sonucu: model {rp['ver']} ({S.pkg['trained_at'][:16].replace('T', ' ')})")
        st.write(f"Eski satır: {rep['n_eski']} · yeni satır: {rep['n_yeni']} · mekânsal blok sayısı: {rep['n_blok']}. "
                 "Aynı test satırlarında, yalnızca eski veriyle eğitilen model (önce) ile eski+yeni veriyle eğitilen model (sonra) karşılaştırılır.")
        tab = pd.DataFrame({
            'Tüm satırlar — önce': fmt_metrics(rep['tum_satirlar']['once']), 'Tüm satırlar — sonra': fmt_metrics(rep['tum_satirlar']['sonra']),
            'Yeni satırlar — önce': fmt_metrics(rep['yeni_satirlar']['once']), 'Yeni satırlar — sonra': fmt_metrics(rep['yeni_satirlar']['sonra']),
            'Eski model, yeni satırlarda (hiç görmemişti)': fmt_metrics(rep['eski_model_yeni_satirlarda'])})
        st.dataframe(tab, width='stretch')
        st.caption('Yeni satır sayısı azsa bu sonuçlar çok değişkendir; yorumlarken dikkatli olun.')
        params = lib.default_params(S.pkg)
        pred, idx = gp(params)
        m = base_map()
        add_overlay(m, lib.overlay_classes(R, idx), f'Güncel fiyat endeksi ({params["imar"]})')
        finish_map(m, 'map_upload')
        legend_classes()
        cls_after = lib.classify_index(idx)
        km2 = (R['meta']['grid']['res'] / 1000) ** 2
        cmp = pd.DataFrame({'Sınıf': lib.CLASS_LABELS,
                            'Önce (km²)': [round((rp['class_before'] == i).sum() * km2, 1) for i in range(5)],
                            'Sonra (km²)': [round((cls_after == i).sum() * km2, 1) for i in range(5)]})
        st.dataframe(cmp, hide_index=True)
        st.write(f"Medyan tahmin ({params['imar']}): önce {TL(rp['median_before'])} → sonra {TL(np.nanmedian(pred))} TL/m²")
    st.subheader('Model sürümleri')
    st.dataframe(pd.DataFrame(S.history).round(3), hide_index=True, width='stretch')
    if len(S.history) > 1 and st.button('İlk modele (v1) dön'):
        for k in ['pkg', 'train', 'history', 'report']:
            S.pop(k, None)
        st.rerun()
    footer()


def page_download():
    header('8. Sonuçları indir')
    t = listing_table()
    lst = t[['parcel_id', 'latitude', 'longitude', 'imar', 'area_m2', 'fiyat_tl', 'unit_tl_m2', 'tahmin_tl_m2',
             'istenen_tahmin_orani', 'konum_endeksi', 'deger_sinifi']].copy()
    lst['adil_fiyat_etiketi'] = [lib.fair_label(r) for r in lst['istenen_tahmin_orani']]
    lst['model_surumu'] = S.pkg['version']
    st.write('**İlan değerleme sonuçları** (tahminler mahalle/blok bazlı çapraz doğrulamadan gelir; model ilanı eğitimde görmemiştir).')
    st.download_button('İlan değerleme sonuçları (CSV)', lst.round(3).to_csv(index=False).encode('utf-8-sig'),
                       f"ilan_degerleme_{S.pkg['version']}.csv", 'text/csv')
    import geopandas as gpd
    g = gpd.GeoDataFrame(lst, geometry=gpd.points_from_xy(lst['longitude'], lst['latitude']), crs='EPSG:4326')
    st.download_button('İlan değerleme sonuçları (GeoJSON)', g.to_json().encode('utf-8'), f"ilan_degerleme_{S.pkg['version']}.geojson", 'application/geo+json')
    st.write('**Izgara haritası** için "5. Fiyat endeksi haritası" sayfasındaki CSV ve GeoTIFF düğmelerini kullanın.')
    buf = io.BytesIO()
    import joblib
    joblib.dump(S.pkg, buf)
    st.download_button('Güncel model paketi (joblib)', buf.getvalue(), f"model_package_{S.pkg['version']}.joblib")
    st.download_button('Model sürüm geçmişi (CSV)', pd.DataFrame(S.history).to_csv(index=False).encode('utf-8-sig'), 'model_surumleri.csv', 'text/csv')
    footer()


def page_about():
    header('9. Hakkında: veri, yöntem ve sınırlılıklar')
    st.markdown(f"""
**Amaç.** Adana–Çukurova'da satılık arsa ilanlarından öğrenilen ilişkilerle bir parselin TL/m² değerini tahmin etmek ve
"istenen fiyat makul mü?" sorusuna destek olmak.

**Nasıl çalışır?** İlan noktaları (el ile toplanmış, scraping yok) → her nokta için raster ve OpenStreetMap özellikleri →
makine öğrenmesi modelleri (mahalle bazlı mekânsal çapraz doğrulama) → en iyi model {S.pkg['algorithm']} → ilçenin tamamı için 60 m ızgarada tahmin.
Uygulama çalışırken dış servis çağırmaz: özellikler yerel raster ve vektör katmanlarından hesaplanır.

**Özellik kaynakları**
| Özellik | Kaynak | Çözünürlük / tarih |
|---|---|---|
| NDVI, NDBI, MNDWI | Sentinel-2 SR Harmonized (Google Earth Engine) | 10 m, 01.09.2026–30.11.2026 medyan |
| VIIRS gece ışığı | NOAA VIIRS DNB aylık | ~500 m, son 12 ay ortalaması |
| Yükseklik, eğim | SRTM | 30 m |
| Yapılaşma payı, değişim (5 yıl), ağaç ve tarım payı, arazi örtüsü | Dynamic World V1 | 10 m, 2026 güz dönemi (değişim için 2021 güzü) |
| Yol, durak, okul, hastane, park, su, AVM mesafesi; bina sayısı | OpenStreetMap | vektör, indirme tarihindeki sürüm |
| İmar, KAKS, gabari, tapu, alan, fiyat | İlan siteleri (el ile) | Ocak öncesi toplama dönemi |

Raster özellikler, GEE'de 10 m çözünürlükten ortak 30 m ızgaraya indirgenir ve her noktanın çevresindeki 100 m'lik disk üzerinden ortalaması alınır.
""")
    if R['comparison'] is not None:
        st.markdown('**Model karşılaştırması (mekânsal çapraz doğrulama)**')
        st.dataframe(R['comparison'], hide_index=True, width='stretch')
    st.markdown("""
**Sınırlılıklar**
- Yaklaşık 285 ilanla eğitildi; harita bölgesel eğilimi gösterir, tek tek parselin fiyatını belirlemez. Ayrıntılı desenler model gürültüsü olabilir.
- İstenen fiyatlar (ilan fiyatları) gerçekleşen satış fiyatı değildir; müzakere payı içerir.
- Bazı özellikler 500 m çözünürlüklüdür (gece ışığı), harita üzerinde kareler görülebilir.
- Üzerinde yapı olan tarlalar ve özel ürünlü (ör. bahçe) araziler fiyatı farklılaştırabilir.
- Model yalnızca Çukurova ilçesi için geçerlidir.
""")
    st.markdown(f"**Ekip:** " + '; '.join(f'{n} ({no})' for n, no, _ in cfg.MEMBERS) + f"  \n**Supervisor:** {cfg.SUPERVISOR}")
    footer()


PAGES = {
    '1. Harita ve tahmin': page_map,
    '2. Adil fiyat kontrolü': page_fair,
    '3. İlan arama': page_search,
    '4. Filtre ve görselleştirme': page_filter,
    '5. Fiyat endeksi haritası': page_index,
    '6. Senaryo analizi': page_scenario,
    '7. Veri yükle ve modeli güncelle': page_upload,
    '8. Sonuçları indir': page_download,
    '9. Hakkında': page_about,
}
with st.sidebar:
    st.markdown('### Çukurova Arsa Değerleme')
    page = st.radio('Sayfa', list(PAGES), key='page')
    st.checkbox('Çevrimiçi altlık harita (isteğe bağlı)', True, key='basemap')
    st.divider()
    st.caption(f"Model **{S.pkg['version']}** · {S.pkg['algorithm']} · {S.pkg['trained_at'][:10]} · {S.pkg['n_train']} ilan")
    st.caption(f"R² {S.pkg['cv_metrics']['R2']:.2f} · MAE {TL(S.pkg['cv_metrics']['MAE_TL_m2'])} TL/m²")
    st.caption('Supervisor: ' + cfg.SUPERVISOR)
PAGES[page]()
