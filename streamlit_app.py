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


def _data_version():
    """app_data dosyaları değişince (örn. yeni model/veri push'u) önbellek kendiliğinden yenilensin diye anahtar."""
    out = []
    for n in ('model_package.joblib', 'listings_base.csv', 'meta.json', 'grid_features_60m.parquet'):
        f = APPDATA / n
        if f.exists():
            s = f.stat()
            out.append((n, s.st_size, int(s.st_mtime)))
    return tuple(out)


@st.cache_resource(show_spinner='Veri katmanları yükleniyor (ilk açılışta biraz sürer)…')
def get_resources(version):          # 'version' önbellek anahtarıdır (başında _ olmamalı, yoksa anahtara katılmaz)
    return lib.load_resources(APPDATA)


R = get_resources(_data_version())
S = st.session_state


def lang():
    return 'tr' if S.get('lang_choice', 'English') == 'Türkçe' else 'en'


def L(tr, en):
    """İki dilli metin: seçili dile göre döndürür."""
    return tr if lang() == 'tr' else en


def TL(v):
    return f'{v:,.0f}'.replace(',', '.') if lang() == 'tr' else f'{v:,.0f}'


def cl():
    return lib.class_labels(lang())


def vkey(pkg):
    return f"{pkg['version']}|{pkg['trained_at']}"


if 'pkg' not in S:
    S.pkg = R['pkg']
    S.train = R['train'].copy()
    S.history = [{'version': R['pkg']['version'], 'date': R['pkg']['trained_at'][:16].replace('T', ' '),
                  'n_train': R['pkg']['n_train'], 'R2': R['pkg']['cv_metrics']['R2'],
                  'RMSE': R['pkg']['cv_metrics']['RMSE_TL_m2'], 'MAE': R['pkg']['cv_metrics']['MAE_TL_m2'],
                  'note': ('initial', 0)}]
    S.point = None
    S.last_click = None
    S.sel_listing = None
    S.sc_point = None
    S.sc_last = None
    S.report = None


# ------------------------------------------------------------------ ortak bileşenler
def vkey(pkg):
    return f"{pkg['version']}|{pkg['trained_at']}"


def link(label_tr, label_en, url):
    lab = L(label_tr, label_en)
    return f'[{lab}]({url})' if url else f"{lab}: _{L('yayın sonrası eklenecek', 'to be added after deployment')}_"


def header(title):
    st.markdown(f'#### {cfg.TITLE}')
    members = ' · '.join(f'[{n}]({u}) ({no})' for n, no, u in cfg.MEMBERS)
    st.caption(f'{cfg.COURSE}  |  {members}  |  **Supervisor: {cfg.SUPERVISOR}**')
    st.caption(' · '.join([link('GitHub', 'GitHub', cfg.REPO_URL), link('Zenodo DOI', 'Zenodo DOI', cfg.ZENODO_DOI_URL),
                           link('Canlı uygulama', 'Live app', cfg.APP_URL)]))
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
                   for c, l in zip(lib.CLASS_COLORS, cl()))
    st.markdown(f"**{L('Fiyat endeksi (çalışma alanı medyanı = 100)', 'Price index (study-area median = 100)')}:** {html}", unsafe_allow_html=True)


def legend_diverging(vmax):
    st.markdown(f"**{L('Değişim (%)', 'Change (%)')}:** <span style=\"display:inline-block;width:220px;height:12px;vertical-align:middle;"
                f'background:linear-gradient(90deg,#053061,#f7f7f7,#67001f)"></span> −{vmax:g}% … 0 … +{vmax:g}%',
                unsafe_allow_html=True)


def tapu_options():
    t = sorted(S.train['tapu'].dropna().astype(str).unique().tolist())
    return t or ['Hisseli Tapu']


def parcel_inputs(key, container=st, area=500.0, imar=None):
    opts = R['imar_options']
    imar = container.selectbox(L('İmar durumu', 'Zoning status (imar)'), opts,
                               index=opts.index(imar) if imar in opts else (opts.index('Konut') if 'Konut' in opts else 0), key=f'{key}_imar')
    area = container.number_input(L('Parsel alanı (m²)', 'Parcel area (m²)'), 20.0, 5_000_000.0, float(area), step=50.0, key=f'{key}_area')
    tl = tapu_options()
    tapu = container.selectbox(L('Tapu durumu', 'Title-deed type (tapu)'), tl, index=tl.index('Hisseli Tapu') if 'Hisseli Tapu' in tl else 0, key=f'{key}_tapu')
    yapi = container.selectbox(L('Üzerinde yapı var mı?', 'Is there a building on the parcel?'), ['hayir', 'evet', 'belirsiz'],
                               format_func=lambda v: {'hayir': L('hayır', 'no'), 'evet': L('evet', 'yes'), 'belirsiz': L('belirsiz', 'unknown')}[v],
                               key=f'{key}_yapi')
    c1, c2 = container.columns(2)
    k_un = c1.checkbox(L('KAKS bilinmiyor', 'KAKS unknown'), True, key=f'{key}_kun')
    kaks = np.nan if k_un else c1.number_input(L('KAKS (emsal)', 'KAKS (FAR)'), 0.0, 20.0, 0.5, 0.05, key=f'{key}_kaks')
    g_un = c2.checkbox(L('Gabari bilinmiyor', 'Gabari unknown'), True, key=f'{key}_gun')
    gabari = np.nan if g_un else c2.number_input(L('Gabari (m)', 'Gabari (m)'), 0.0, 300.0, 9.5, 0.5, key=f'{key}_gab')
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
    """Her ilan için: tahmin (çapraz doğrulama), oran, konum endeksi, sınıf numarası ve seçili dilde sınıf adı."""
    t = S.train.copy()
    t['tahmin_tl_m2'] = t['pred_oof']
    t['istenen_tahmin_orani'] = t['unit_tl_m2'] / t['tahmin_tl_m2']
    t['konum_endeksi'] = np.nan
    for imar, idx in t.groupby('imar').groups.items():
        params = lib.default_params(S.pkg) | {'imar': imar}
        _, ind = gp(params)
        t.loc[idx, 'konum_endeksi'] = lib.nearest_cell_values(R, ind, t.loc[idx, 'x'], t.loc[idx, 'y'])
    t['class_id'] = lib.classify_index(t['konum_endeksi'].values)
    labels = cl()
    t['deger_sinifi'] = [labels[c] if c >= 0 else L('Bilinmiyor', 'Unknown') for c in t['class_id']]
    return t


def base_map(zoom=11):
    m = folium.Map(location=R['center'], zoom_start=zoom, tiles=None, control_scale=True)
    if S.get('basemap', True):
        folium.TileLayer('OpenStreetMap', name=L('Altlık harita (çevrimiçi, isteğe bağlı)', 'Basemap (online, optional)')).add_to(m)
    folium.GeoJson(R['poly_geojson'], name=L('Çalışma alanı (Çukurova)', 'Study area (Çukurova)'),
                   style_function=lambda f: {'fill': False, 'color': '#111', 'weight': 2}).add_to(m)
    m.fit_bounds(R['bounds_ll'])
    return m


def add_overlay(m, uri_bounds, name, opacity=0.75):
    uri, bounds = uri_bounds
    folium.raster_layers.ImageOverlay(image=uri, bounds=bounds, opacity=opacity, name=name).add_to(m)


def add_listings(m, t):
    for i, r in t.iterrows():
        c = lib.CLASS_COLORS[int(r['class_id'])] if r['class_id'] >= 0 else '#888'
        tip = (f"{r['parcel_id']} · {r['imar']} · {r['area_m2']:.0f} m²<br>{L('İstenen', 'Asking')}: {TL(r['unit_tl_m2'])} TL/m² · "
               f"{L('Tahmin', 'Predicted')}: {TL(r['tahmin_tl_m2'])} TL/m²")
        folium.CircleMarker([r['latitude'], r['longitude']], radius=5, color='#222', weight=1, fill=True,
                            fill_color=c, fill_opacity=0.95, tooltip=tip).add_to(m)


def finish_map(m, key, returned=None, height=560):
    folium.LayerControl(collapsed=True).add_to(m)
    return st_folium(m, height=height, use_container_width=True, returned_objects=returned or [], key=key)


def stats_note():
    cv = S.pkg['cv_metrics']
    st.caption(L(
        f"Model {S.pkg['version']} ({S.pkg['algorithm']}), eğitim: {S.pkg['trained_at'][:10]}, {S.pkg['n_train']} ilan. "
        f"Çapraz doğrulama: R² = {cv['R2']:.2f}, MAE ≈ {TL(cv['MAE_TL_m2'])} TL/m², RMSE ≈ {TL(cv['RMSE_TL_m2'])} TL/m². "
        'Tek tek parsel tahminleri bu mertebede sapabilir.',
        f"Model {S.pkg['version']} ({S.pkg['algorithm']}), trained {S.pkg['trained_at'][:10]}, {S.pkg['n_train']} listings. "
        f"Cross-validation: R² = {cv['R2']:.2f}, MAE ≈ {TL(cv['MAE_TL_m2'])} TL/m², RMSE ≈ {TL(cv['RMSE_TL_m2'])} TL/m². "
        'Individual parcel predictions may deviate by about this much.'))


def yn(v):
    return {'hayir': L('hayır', 'no'), 'evet': L('evet', 'yes')}.get(v, L('belirsiz', 'unknown'))


# ------------------------------------------------------------------ sayfalar
def page_map():
    header(L('1. Harita ve değer tahmini', '1. Map and value estimate'))
    st.write(L('Haritada herhangi bir yere tıklayın ya da bir ilan işaretçisine tıklayın; konumun tahmini değeri ve ilan ayrıntıları yanda görünür.',
               'Click anywhere on the map or on a listing marker; the estimated value of the location and the listing details appear on the right.'))
    t = listing_table()
    left, right = st.columns([3, 2])
    box_in, box_out = right.container(), right.container()
    with box_in:
        st.subheader(L('Referans parsel', 'Reference parcel'))
        params = parcel_inputs('map')
        show_idx = st.checkbox(L('Fiyat endeksi katmanını göster', 'Show price-index layer'), True)
        show_lst = st.checkbox(L('İlanları göster (renk = değer sınıfı)', 'Show listings (colour = value class)'), True)
        opts = ['—'] + t['parcel_id'].tolist()
        sel = st.selectbox(L('İlan seç', 'Select a listing'), opts, index=opts.index(S.sel_listing) if S.sel_listing in opts else 0)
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
            add_overlay(m, lib.overlay_classes(R, idx), L(f"Fiyat endeksi ({params['imar']})", f"Price index ({params['imar']})"))
        if show_lst:
            add_listings(m, t)
        if S.point:
            folium.Marker(S.point, tooltip=L('Seçili nokta', 'Selected point'), icon=folium.Icon(color='black', icon='info-sign')).add_to(m)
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
        st.subheader(L('Sonuç', 'Result'))
        if not S.point:
            st.info(L('Henüz bir nokta seçilmedi.', 'No point selected yet.'))
        else:
            lat, lon = S.point
            pred, inside, feat = lib.predict_point(R, S.pkg, lat, lon, params)
            st.write(f"{L('Konum', 'Location')}: **{lat:.5f}, {lon:.5f}**")
            if pred is None:
                st.error(L('Bu nokta raster katmanlarının kapsamı dışında; tahmin yapılamadı.',
                           'This point is outside the raster coverage; no estimate could be made.'))
            else:
                if not inside:
                    st.warning(L('Nokta Çukurova ilçe sınırı dışında: model yalnızca bu ilçe için eğitildi.',
                                 'The point is outside Çukurova district: the model was trained for this district only.'))
                index = pred / np.nanmedian(gp(params)[0]) * 100
                c1, c2 = st.columns(2)
                c1.metric(L('Tahmini değer', 'Estimated value'), f'{TL(pred)} TL/m²')
                c2.metric(L('Parsel toplamı', 'Parcel total'), f"{TL(pred * params['area_m2'])} TL")
                c1.metric(L('Fiyat endeksi', 'Price index'), f'{index:.0f}')
                c2.metric(L('Değer sınıfı', 'Value class'), cl()[int(lib.classify_index([index])[0])].split(' (')[0])
                with st.expander(L('Bu nokta için hesaplanan özellikler', 'Features computed for this point')):
                    st.dataframe(feat.drop(columns=['x', 'y']).T.rename(columns={0: L('değer', 'value')}).round(3))
            if S.sel_listing:
                r = t[t['parcel_id'] == S.sel_listing]
                if len(r):
                    r = r.iloc[0]
                    st.markdown(f"**{L('İlan ayrıntıları', 'Listing details')}**")
                    st.write(f"{L('İlan', 'Listing')}: `{r['parcel_id']}` · {r['imar']} · {r['area_m2']:.0f} m² · {r.get('tapu', '')} · "
                             f"KAKS {r['kaks'] if pd.notna(r['kaks']) else '—'} · Gabari {r['gabari'] if pd.notna(r['gabari']) else '—'} · "
                             f"{L('Mahalle', 'Neighbourhood')}: {r.get('mahalle', '—')} · {L('Tarih', 'Date')}: {r.get('ilan_tarihi', '—')}")
                    st.write(f"{L('İstenen', 'Asking')}: **{TL(r['fiyat_tl'])} TL** ({TL(r['unit_tl_m2'])} TL/m²) · "
                             f"{L('Model tahmini (çapraz doğrulama)', 'Model estimate (cross-validation)')}: **{TL(r['tahmin_tl_m2'])} TL/m²** · "
                             f"{L('Oran', 'Ratio')}: {r['istenen_tahmin_orani']:.2f} → {lib.fair_label(r['istenen_tahmin_orani'], lang=lang())}")
        stats_note()
    footer()


def page_fair():
    header(L('2. Adil fiyat kontrolü (alıcılar için)', '2. Fair-price check (for buyers)'))
    st.write(L('İlandaki fiyatı modelin tahminiyle karşılaştırır: düşük fiyatlı, makul ya da pahalı.',
               "Compares the asking price with the model's estimate: underpriced, fair or overpriced."))
    t = listing_table()
    srcs = {'listing': L('Listedeki ilan', 'A listing from the dataset'), 'map': L('Haritada seçtiğim nokta', 'The point I selected on the map'),
            'coords': L('Koordinat gireceğim', 'I will enter coordinates')}
    src = st.radio(L('Konum kaynağı', 'Location source'), list(srcs), format_func=lambda k: srcs[k], horizontal=True)
    tol = st.slider(L('Makul aralık (± %)', 'Fair range (± %)'), 5, 40, 15) / 100
    lat = lon = None
    area0, imar0, price0, pred_cv = 500.0, None, 1_000_000.0, None
    if src == 'listing':
        pid = st.selectbox(L('İlan', 'Listing'), t['parcel_id'].tolist())
        r = t[t['parcel_id'] == pid].iloc[0]
        lat, lon, area0, imar0, price0 = r['latitude'], r['longitude'], r['area_m2'], r['imar'], float(r['fiyat_tl'])
        pred_cv = r['tahmin_tl_m2']
    elif src == 'map':
        if S.point:
            lat, lon = S.point
            st.write(f"{L('Seçili nokta', 'Selected point')}: {lat:.5f}, {lon:.5f}")
        else:
            st.info(L('Önce "1. Harita" sayfasında bir noktaya tıklayın.', 'First click a point on the "1. Map" page.'))
    else:
        c1, c2 = st.columns(2)
        lat = c1.number_input(L('Enlem', 'Latitude'), 36.0, 38.0, float(R['center'][0]), format='%.5f')
        lon = c2.number_input(L('Boylam', 'Longitude'), 34.0, 37.0, float(R['center'][1]), format='%.5f')
    params = parcel_inputs('fair', area=area0, imar=imar0)
    price = st.number_input(L('İstenen toplam fiyat (TL)', 'Asking total price (TL)'), 10_000.0, 10_000_000_000.0,
                            float(max(price0, 10_000.0)), step=50_000.0)
    if lat is None:
        footer(); return
    pred, inside, _ = lib.predict_point(R, S.pkg, lat, lon, params)
    if src == 'listing' and pred_cv is not None and pd.notna(pred_cv):
        pred_used = pred_cv
        note = L('Listedeki ilan için çapraz doğrulama tahmini kullanıldı (model bu ilanı eğitimde görmemişti).',
                 'For a dataset listing the cross-validation estimate is used (the model did not see this listing in training).')
    else:
        pred_used, note = pred, ''
    if pred_used is None:
        st.error(L('Bu nokta raster kapsamı dışında; tahmin yapılamadı.', 'This point is outside the raster coverage; no estimate could be made.'))
        footer(); return
    if not inside:
        st.warning(L('Konum Çukurova ilçe sınırı dışında: tahmin güvenilir değildir.', 'The location is outside Çukurova district: the estimate is unreliable.'))
    asking = price / params['area_m2']
    ratio = asking / pred_used
    key = lib.fair_key(ratio, tol)
    label = lib.FAIR_L[lang()][key]
    c1, c2, c3 = st.columns(3)
    c1.metric(L('İstenen', 'Asking'), f'{TL(asking)} TL/m²')
    c2.metric(L('Model tahmini', 'Model estimate'), f'{TL(pred_used)} TL/m²',
              L(f'{(ratio - 1) * 100:+.0f}% fark (istenen − tahmin)', f'{(ratio - 1) * 100:+.0f}% difference (asking − estimate)'), delta_color='off')
    c3.metric(L('Tahmini toplam', 'Estimated total'), f"{TL(pred_used * params['area_m2'])} TL")
    msg = L(f"**{label}** — istenen fiyat, tahmin edilen değerin {ratio * 100:.0f}%'i (eşik ±{tol * 100:.0f}%).",
            f"**{label}**: the asking price is {ratio * 100:.0f}% of the estimated value (threshold ±{tol * 100:.0f}%).")
    (st.success if key == 'alt' else st.info if key == 'makul' else st.error)(msg)
    st.bar_chart(pd.DataFrame({'TL/m²': [asking, pred_used]}, index=[L('İstenen', 'Asking'), L('Model tahmini', 'Model estimate')]))
    if note:
        st.caption(note)
    stats_note()
    footer()


def page_search():
    header(L('3. Bütçeye göre ilan arama (en iyi değer)', '3. Listing search by budget (best value)'))
    t = listing_table()
    c1, c2, c3 = st.columns(3)
    budget = c1.number_input(L('Azami bütçe (TL)', 'Maximum budget (TL)'), 0.0, 1e11, float(t['fiyat_tl'].quantile(0.75)), step=100_000.0)
    amin, amax = float(t['area_m2'].min()), float(t['area_m2'].max())
    arng = c2.slider(L('Alan (m²)', 'Area (m²)'), amin, amax, (amin, min(amax, max(amin + 1, t['area_m2'].quantile(0.9)))))
    imar = c3.multiselect(L('İmar durumu', 'Zoning status'), R['imar_options'], default=R['imar_options'])
    topn = st.slider(L('Haritada gösterilecek en iyi seçenek sayısı', 'Number of best options to show on the map'), 3, 30, 10)
    f = t[(t['fiyat_tl'] <= budget) & t['area_m2'].between(*arng) & t['imar'].isin(imar)].copy()
    f['fark_pct'] = (f['istenen_tahmin_orani'] - 1) * 100
    f = f.sort_values('istenen_tahmin_orani').reset_index(drop=True)
    st.write(L(f'**{len(f)}** ilan bulundu. Sıralama: istenen fiyatın tahmine oranı en düşük olan ilan = en iyi değer.',
               f'**{len(f)}** listings found. Ranking: the lower the ratio of asking price to estimate, the better the value.'))
    m = base_map()
    for i, r in f.head(topn).iterrows():
        folium.Marker([r['latitude'], r['longitude']],
                      icon=folium.DivIcon(html=f'<div style="background:#1a9850;color:#fff;border-radius:50%;width:22px;height:22px;'
                                               f'text-align:center;line-height:22px;font-weight:bold;border:1px solid #fff">{i + 1}</div>'),
                      tooltip=f"#{i + 1} {r['parcel_id']} · {r['imar']} · {r['area_m2']:.0f} m² · {TL(r['fiyat_tl'])} TL · "
                              f"{L('istenen/tahmin', 'asking/estimate')} {r['istenen_tahmin_orani']:.2f}").add_to(m)
    finish_map(m, 'map_search')
    show = f[['parcel_id', 'imar', 'area_m2', 'fiyat_tl', 'unit_tl_m2', 'tahmin_tl_m2', 'fark_pct', 'mahalle']].copy()
    show.columns = [L('İlan', 'Listing'), L('İmar', 'Zoning'), 'm²', L('Fiyat (TL)', 'Price (TL)'), L('İstenen TL/m²', 'Asking TL/m²'),
                    L('Tahmin TL/m²', 'Estimate TL/m²'), L('Fark %', 'Diff %'), L('Mahalle', 'Neighbourhood')]
    st.dataframe(show.round(0), width='stretch', hide_index=True)
    stats_note()
    footer()


def page_filter():
    header(L('4. Filtreleme ve görselleştirme (imar durumu ve değer sınıfı)', '4. Filtering and visualisation (zoning and value class)'))
    t = listing_table()
    c1, c2 = st.columns(2)
    imar = c1.multiselect(L('İmar durumu (ilanlar için)', 'Zoning status (for listings)'), R['imar_options'], default=R['imar_options'])
    classes = c2.multiselect(L('Değer sınıfı', 'Value class'), cl(), default=cl())
    gimar = st.selectbox(L('Tahmin katmanı için referans imar', 'Reference zoning for the prediction layer'), R['imar_options'],
                         index=R['imar_options'].index('Konut') if 'Konut' in R['imar_options'] else 0)
    vis = [cl().index(c) for c in classes]
    params = lib.default_params(S.pkg) | {'imar': gimar}
    _, idx = gp(params)
    m = base_map()
    add_overlay(m, lib.overlay_classes(R, idx, visible=vis), L(f'Tahmin sınıfları ({gimar})', f'Prediction classes ({gimar})'), 0.7)
    f = t[t['imar'].isin(imar) & t['deger_sinifi'].isin(classes)]
    add_listings(m, f)
    finish_map(m, 'map_filter')
    legend_classes()
    st.write(L(f'Filtreye uyan ilan: **{len(f)}** / {len(t)}', f'Listings matching the filter: **{len(f)}** / {len(t)}'))
    cnt = f['deger_sinifi'].value_counts().reindex(cl()).fillna(0)
    st.bar_chart(cnt.rename(L('İlan sayısı', 'Number of listings')))
    show = f[['parcel_id', 'imar', 'area_m2', 'unit_tl_m2', 'tahmin_tl_m2', 'konum_endeksi', 'deger_sinifi', 'mahalle']].round(1).copy()
    show.columns = [L('İlan', 'Listing'), L('İmar', 'Zoning'), 'm²', L('İstenen TL/m²', 'Asking TL/m²'), L('Tahmin TL/m²', 'Estimate TL/m²'),
                    L('Konum endeksi', 'Location index'), L('Değer sınıfı', 'Value class'), L('Mahalle', 'Neighbourhood')]
    st.dataframe(show, width='stretch', hide_index=True)
    stats_note()
    footer()


def page_index():
    header(L('5. Arsa fiyat endeksi haritası', '5. Land price index map'))
    st.write(L("Referans parsel için her 60 m'lik hücrenin tahmini TL/m² değeri, çalışma alanı medyanı = 100 olacak şekilde endekse çevrilmiştir.",
               'The estimated TL/m² value of every 60 m cell for the reference parcel, converted to an index where the study-area median = 100.'))
    params = parcel_inputs('idx', container=st.expander(L('Referans parsel ayarları', 'Reference parcel settings'), expanded=False), area=500.0)
    pred, idx = gp(params)
    m = base_map()
    add_overlay(m, lib.overlay_classes(R, idx), L(f"Fiyat endeksi ({params['imar']})", f"Price index ({params['imar']})"))
    finish_map(m, 'map_idx', height=600)
    legend_classes()
    cls = lib.classify_index(idx)
    cell_km2 = (R['meta']['grid']['res'] / 1000) ** 2
    tab = pd.DataFrame({L('Sınıf', 'Class'): cl(),
                        L('Alan (km²)', 'Area (km²)'): [round((cls == i).sum() * cell_km2, 1) for i in range(5)],
                        L('Pay (%)', 'Share (%)'): [round(100 * (cls == i).mean(), 1) for i in range(5)]})
    c1, c2 = st.columns(2)
    c1.dataframe(tab, hide_index=True, width='stretch')
    c2.write(L(f"Medyan: **{TL(np.nanmedian(pred))} TL/m²** (endeks 100) · %5–%95 aralığı: {TL(np.nanpercentile(pred, 5))}–{TL(np.nanpercentile(pred, 95))} TL/m²",
               f"Median: **{TL(np.nanmedian(pred))} TL/m²** (index 100) · 5th–95th percentile: {TL(np.nanpercentile(pred, 5))}–{TL(np.nanpercentile(pred, 95))} TL/m²"))
    df = pd.DataFrame({'latitude': R['grid']['lat'], 'longitude': R['grid']['lon'], 'x_utm36n': R['grid']['x'], 'y_utm36n': R['grid']['y'],
                       'predicted_tl_m2': pred.round(1), 'price_index': idx.round(1)})
    st.download_button(L('Izgara sonuçlarını indir (CSV)', 'Download grid results (CSV)'), df.to_csv(index=False).encode('utf-8-sig'),
                       f"price_index_{params['imar']}_{S.pkg['version']}.csv", 'text/csv')
    st.download_button(L('Fiyat endeksi GeoTIFF (UTM 36N, 60 m)', 'Price index GeoTIFF (UTM 36N, 60 m)'), lib.geotiff_bytes(R, idx),
                       f"price_index_{params['imar']}_{S.pkg['version']}.tif", 'image/tiff')
    st.caption(L('Not: 30 m çözünürlüklü statik haritalar (06_predict_grid.py çıktıları) depoda ayrıca bulunur; uygulama, senaryo ve yeniden eğitim hızlı olsun diye 60 m ızgara kullanır.',
                 'Note: static 30 m maps (outputs of 06_predict_grid.py) are provided separately in the repository; the app uses a 60 m grid so that scenarios and retraining stay fast.'))
    stats_note()
    footer()


def page_scenario():
    header(L('6. Senaryo analizi', '6. Scenario analysis'))
    st.write(L('Bir değişiklik yapıldığında modelin tahmin ettiği değerlerin nasıl değiştiğini gösterir. Bu bir nedensellik iddiası değil, modelin değişikliklere duyarlılığıdır.',
               "Shows how the model's estimated values change when something changes. This is not a causal claim; it is the model's sensitivity to the change."))
    kinds = {'kaks': L('KAKS (emsal) değişikliği', 'KAKS (FAR) change'), 'park': L('Yeni park ekle', 'Add a new park'),
             'transit': L('Yeni toplu taşıma / metro durağı ekle', 'Add a new public-transport / metro stop')}
    kind = st.radio(L('Senaryo', 'Scenario'), list(kinds), format_func=lambda k: kinds[k], horizontal=True)
    params = parcel_inputs('sc', container=st.expander(L('Referans parsel ayarları', 'Reference parcel settings'), expanded=False))
    vmax = 10.0
    dist = None
    if kind == 'kaks':
        c1, c2 = st.columns(2)
        base_un = c1.checkbox(L('Başlangıç KAKS bilinmiyor', 'Initial KAKS unknown'), True)
        base_k = np.nan if base_un else c1.number_input(L('Başlangıç KAKS', 'Initial KAKS'), 0.0, 20.0, 0.5, 0.05, key='sc_k0')
        new_k = c2.number_input(L('Senaryo KAKS', 'Scenario KAKS'), 0.0, 20.0, 1.5, 0.05, key='sc_k1')
        pred0, pred1 = (lib.predict_frame(S.pkg, R['grid'], params | {'kaks': k}) for k in (base_k, new_k))
    else:
        st.write(L('Haritada eklemek istediğiniz yere tıklayın (aşağıdaki haritada).', 'Click on the map below where you want to add the object.'))
        rad = st.slider(L('Park yarıçapı (m)', 'Park radius (m)'), 50, 500, 100, 25) if kind == 'park' else 0
        if S.sc_point is None:
            S.sc_point = (float(R['center'][0]), float(R['center'][1]))
        lat, lon = S.sc_point
        G1, dist = lib.scenario_features(R, kind, lat, lon, rad)
        pred0 = lib.predict_frame(S.pkg, R['grid'], params)
        pred1 = lib.predict_frame(S.pkg, G1, params)
    delta = (pred1 / np.maximum(pred0, 1e-9) - 1) * 100
    m = base_map()
    add_overlay(m, lib.overlay_diverging(R, delta, vmax), L('Tahmin değişimi (%)', 'Change in estimate (%)'), 0.85)
    if kind != 'kaks':
        folium.Marker(S.sc_point, tooltip=L('Eklenen nesne', 'Added object'), icon=folium.Icon(color='green', icon='plus')).add_to(m)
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
    rows = [(L('Tüm ilçe (ortalama)', 'Whole district (mean)'), delta.mean(), changed.mean() * 100)]
    if dist is not None:
        for r_m in (500, 1000, 2000):
            sel = dist <= r_m
            rows.append((L(f'Nesneye {r_m} m içinde', f'Within {r_m} m of the object'),
                         delta[sel].mean() if sel.any() else np.nan, changed[sel].mean() * 100 if sel.any() else np.nan))
    tab = pd.DataFrame(rows, columns=[L('Bölge', 'Area'), L('Ort. değişim (%)', 'Mean change (%)'),
                                      L('>%0,5 değişen hücre payı (%)', 'Share of cells changing >0.5% (%)')]).round(2)
    c1, c2 = st.columns(2)
    c1.dataframe(tab, hide_index=True, width='stretch')
    c2.metric(L('En büyük artış', 'Largest increase'), f'{delta.max():+.1f}%')
    c2.metric(L('En büyük düşüş', 'Largest decrease'), f'{delta.min():+.1f}%')
    if not changed.any():
        st.info(L('Model bu senaryoya hiç duyarlı değil: eğitim verisinde bu özelliğin etkisini öğrenmemiş olabilir. Bu da bir bulgudur.',
                  'The model is not sensitive to this scenario at all: it may not have learned this feature\'s effect from the training data. That is a finding too.'))
    out_df = pd.DataFrame({'latitude': R['grid']['lat'], 'longitude': R['grid']['lon'], 'before_tl_m2': pred0.round(1),
                           'after_tl_m2': pred1.round(1), 'change_pct': delta.round(2)})
    st.download_button(L('Senaryo sonuçlarını indir (CSV)', 'Download scenario results (CSV)'), out_df.to_csv(index=False).encode('utf-8-sig'),
                       'scenario_results.csv', 'text/csv')
    stats_note()
    footer()


def fmt_metrics(d):
    return {'R²': round(d['R2'], 3), 'RMSE (TL/m²)': round(d['RMSE_TL_m2']), 'MAE (TL/m²)': round(d['MAE_TL_m2'])}


def history_df():
    h = pd.DataFrame(S.history)
    notes = []
    for n in h['note']:
        notes.append(L('Başlangıç modeli (mahalle bazlı çapraz doğrulama)', 'Initial model (neighbourhood-blocked cross-validation)') if n[0] == 'initial'
                     else L(f'{n[1]} yeni ilan eklendi (mekânsal blok çapraz doğrulama)', f'{n[1]} new listings added (spatial-block cross-validation)'))
    out = pd.DataFrame({L('Sürüm', 'Version'): h['version'], L('Tarih', 'Date'): h['date'], L('Eğitim satırı', 'Training rows'): h['n_train'],
                        'R²': h['R2'], 'RMSE (TL/m²)': h['RMSE'], 'MAE (TL/m²)': h['MAE'], L('Not', 'Note'): notes})
    return out.round(3)


def page_upload():
    header(L('7. Veri yükle ve modeli güncelle', '7. Upload data and update the model'))
    st.write(L('Yeni ilan (etiket) verisini CSV veya GeoJSON olarak yükleyin. Özellikler (NDVI, mesafeler vb.) uygulamanın kendi raster/vektör katmanlarından yerelde hesaplanır. Sonra modeli yeniden eğitip önce/sonra doğruluğu karşılaştırın.',
               "Upload new listing (label) data as CSV or GeoJSON. Features (NDVI, distances, etc.) are computed locally from the app's own raster/vector layers. Then retrain the model and compare accuracy before and after."))
    st.download_button(L('Şablon CSV indir', 'Download template CSV'), lib.template_csv(), 'template_new_listings.csv', 'text/csv')
    with st.expander(L('Şablon kuralları', 'Template rules')):
        st.markdown(L(
            '- **Zorunlu:** `latitude`, `longitude` (WGS84, ondalık derece), `imar`, `area_m2` ve `fiyat_tl` (ya da `unit_tl_m2`).\n'
            '- **İsteğe bağlı:** `tapu`, `kaks`, `gabari`, `yapi_var` (evet/hayir), `ilan_tarihi`, `mahalle`, `parcel_id`.\n'
            '- **İsteğe bağlı özellik verisi:** NDVI, `dist_park` vb. özellik sütunlarını (`docs/data_dictionary.md`) kendi değerlerinizle doldurursanız yerelde hesaplanan değerlerin yerine geçer.\n'
            "- Sayıları sade yazın (1500000 ya da 1500000.5). Konumlar Çukurova ilçe sınırı içinde olmalı. GeoJSON'da nokta geometrisi kullanın.",
            '- **Required:** `latitude`, `longitude` (WGS84, decimal degrees), `imar` (zoning), `area_m2` and `fiyat_tl` (total price) or `unit_tl_m2`.\n'
            '- **Optional:** `tapu`, `kaks`, `gabari`, `yapi_var` (evet/hayir), `ilan_tarihi`, `mahalle`, `parcel_id`.\n'
            '- **Optional feature data:** if you fill feature columns such as `ndvi` or `dist_park` (see `docs/data_dictionary.md`), they replace the locally computed values.\n'
            '- Write numbers plainly (1500000 or 1500000.5). Locations must be inside Çukurova district. Use point geometries in GeoJSON.'))
    up = st.file_uploader(L('CSV veya GeoJSON dosyası', 'CSV or GeoJSON file'), type=['csv', 'geojson', 'json'])
    drop_bad = st.checkbox(L('Hatalı satırları atla, geçerli olanları kullan', 'Skip invalid rows and use the valid ones'), True)
    clean = None
    if up is not None:
        df, errs0 = lib.read_upload(up.name, up.getvalue(), lang())
        if df is None:
            for e in errs0:
                st.error(e)
        else:
            clean, errs, warns = lib.validate_upload(df, R, drop_bad, lang())
            for e in errs0 + warns:
                st.warning(e)
            if errs:
                with st.expander(L(f'{len(errs)} hata mesajı', f'{len(errs)} error messages'), expanded=clean is None):
                    for e in errs:
                        st.error(e)
            if clean is not None:
                st.success(L(f'{len(clean)} geçerli satır bulundu.', f'{len(clean)} valid rows found.'))
                st.dataframe(clean.drop(columns=['_satir']).head(20), width='stretch', hide_index=True)
    if clean is not None:
        n_ok = len(clean)
        if n_ok < 10:
            st.error(L('Yeniden eğitim için en az 10 geçerli satır gerekir (mekânsal çapraz doğrulama için).',
                       'At least 10 valid rows are required for retraining (needed for spatial cross-validation).'))
        elif st.button(L('Modeli güncelle', 'Update the model'), type='primary'):
            with st.spinner(L('Özellikler hesaplanıyor, model yeniden eğitiliyor…', 'Computing features and retraining the model…')):
                new, n_off = lib.build_new_rows(R, clean)
                if n_off:
                    st.warning(L(f'{n_off} satırda raster değeri yok; eksik değerler medyanla doldurulacak.',
                                 f'{n_off} rows have no raster value; missing values will be filled with the median.'))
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
                S.history.append({'version': ver, 'date': pkg2['trained_at'][:16].replace('T', ' '), 'n_train': len(combined),
                                  'R2': rep['tum_satirlar']['sonra']['R2'], 'RMSE': rep['tum_satirlar']['sonra']['RMSE_TL_m2'],
                                  'MAE': rep['tum_satirlar']['sonra']['MAE_TL_m2'], 'note': ('update', len(new))})
                S.report = {'rep': rep, 'ver': ver, 'class_before': class_before, 'median_before': float(np.nanmedian(before_pred))}
            st.rerun()
    rp = S.report
    if rp:
        rep = rp['rep']
        st.subheader(L(f"Güncelleme sonucu: model {rp['ver']} ({S.pkg['trained_at'][:16].replace('T', ' ')})",
                       f"Update result: model {rp['ver']} ({S.pkg['trained_at'][:16].replace('T', ' ')})"))
        st.write(L(f"Eski satır: {rep['n_eski']} · yeni satır: {rep['n_yeni']} · mekânsal blok sayısı: {rep['n_blok']}. "
                   'Aynı test satırlarında, yalnızca eski veriyle eğitilen model (önce) ile eski+yeni veriyle eğitilen model (sonra) karşılaştırılır.',
                   f"Old rows: {rep['n_eski']} · new rows: {rep['n_yeni']} · spatial blocks: {rep['n_blok']}. "
                   'On the same test rows, the model trained on old data only (before) is compared with the model trained on old + new data (after).'))
        tab = pd.DataFrame({
            L('Tüm satırlar — önce', 'All rows — before'): fmt_metrics(rep['tum_satirlar']['once']),
            L('Tüm satırlar — sonra', 'All rows — after'): fmt_metrics(rep['tum_satirlar']['sonra']),
            L('Yeni satırlar — önce', 'New rows — before'): fmt_metrics(rep['yeni_satirlar']['once']),
            L('Yeni satırlar — sonra', 'New rows — after'): fmt_metrics(rep['yeni_satirlar']['sonra']),
            L('Eski model, yeni satırlarda (hiç görmemişti)', 'Old model on new rows (never seen)'): fmt_metrics(rep['eski_model_yeni_satirlarda'])})
        st.dataframe(tab, width='stretch')
        st.caption(L('Yeni satır sayısı azsa bu sonuçlar çok değişkendir; yorumlarken dikkatli olun.',
                     'With few new rows these results are highly variable; interpret with care.'))
        params = lib.default_params(S.pkg)
        pred, idx = gp(params)
        m = base_map()
        add_overlay(m, lib.overlay_classes(R, idx), L(f'Güncel fiyat endeksi ({params["imar"]})', f'Updated price index ({params["imar"]})'))
        finish_map(m, 'map_upload')
        legend_classes()
        cls_after = lib.classify_index(idx)
        km2 = (R['meta']['grid']['res'] / 1000) ** 2
        cmp = pd.DataFrame({L('Sınıf', 'Class'): cl(),
                            L('Önce (km²)', 'Before (km²)'): [round((rp['class_before'] == i).sum() * km2, 1) for i in range(5)],
                            L('Sonra (km²)', 'After (km²)'): [round((cls_after == i).sum() * km2, 1) for i in range(5)]})
        st.dataframe(cmp, hide_index=True)
        st.write(L(f"Medyan tahmin ({params['imar']}): önce {TL(rp['median_before'])} → sonra {TL(np.nanmedian(pred))} TL/m²",
                   f"Median estimate ({params['imar']}): before {TL(rp['median_before'])} → after {TL(np.nanmedian(pred))} TL/m²"))
    st.subheader(L('Model sürümleri', 'Model versions'))
    st.dataframe(history_df(), hide_index=True, width='stretch')
    if len(S.history) > 1 and st.button(L('İlk modele (v1) dön', 'Revert to the first model (v1)')):
        for k in ['pkg', 'train', 'history', 'report']:
            S.pop(k, None)
        st.rerun()
    footer()


def page_download():
    header(L('8. Sonuçları indir', '8. Download results'))
    t = listing_table()
    lst = t[['parcel_id', 'latitude', 'longitude', 'imar', 'area_m2', 'fiyat_tl', 'unit_tl_m2', 'tahmin_tl_m2',
             'istenen_tahmin_orani', 'konum_endeksi']].copy()
    lst.columns = ['parcel_id', 'latitude', 'longitude', 'zoning', 'area_m2', 'asking_price_tl', 'asking_unit_tl_m2',
                   'predicted_unit_tl_m2', 'asking_to_predicted_ratio', 'location_index']
    lst['value_class'] = [lib.class_labels('en')[c] if c >= 0 else 'Unknown' for c in t['class_id']]
    lst['fairness_label'] = [lib.fair_label(r, lang='en') for r in lst['asking_to_predicted_ratio']]
    lst['model_version'] = S.pkg['version']
    st.write(L('**İlan değerleme sonuçları** (tahminler mahalle/blok bazlı çapraz doğrulamadan gelir; model ilanı eğitimde görmemiştir).',
               '**Listing valuation results** (estimates come from neighbourhood/block cross-validation; the model has not seen the listing in training).'))
    st.download_button(L('İlan değerleme sonuçları (CSV)', 'Listing valuation results (CSV)'), lst.round(3).to_csv(index=False).encode('utf-8-sig'),
                       f"listing_valuation_{S.pkg['version']}.csv", 'text/csv')
    import geopandas as gpd
    g = gpd.GeoDataFrame(lst, geometry=gpd.points_from_xy(lst['longitude'], lst['latitude']), crs='EPSG:4326')
    st.download_button(L('İlan değerleme sonuçları (GeoJSON)', 'Listing valuation results (GeoJSON)'), g.to_json().encode('utf-8'),
                       f"listing_valuation_{S.pkg['version']}.geojson", 'application/geo+json')
    st.write(L('**Izgara haritası** için "5. Fiyat endeksi haritası" sayfasındaki CSV ve GeoTIFF düğmelerini kullanın.',
               'For the **grid map**, use the CSV and GeoTIFF buttons on the "5. Land price index map" page.'))
    buf = io.BytesIO()
    import joblib
    joblib.dump(S.pkg, buf)
    st.download_button(L('Güncel model paketi (joblib)', 'Current model package (joblib)'), buf.getvalue(), f"model_package_{S.pkg['version']}.joblib")
    st.download_button(L('Model sürüm geçmişi (CSV)', 'Model version history (CSV)'), history_df().to_csv(index=False).encode('utf-8-sig'),
                       'model_versions.csv', 'text/csv')
    footer()


ABOUT_TR = """
**Amaç.** Adana–Çukurova'da satılık arsa ilanlarından öğrenilen ilişkilerle bir parselin TL/m² değerini tahmin etmek ve
"istenen fiyat makul mü?" sorusuna destek olmak.

**Nasıl çalışır?** İlan noktaları (el ile toplanmış, scraping yok) → her nokta için raster ve OpenStreetMap özellikleri →
makine öğrenmesi modelleri (mahalle bazlı mekânsal çapraz doğrulama) → en iyi model {algo} → ilçenin tamamı için 60 m ızgarada tahmin.
Uygulama çalışırken dış servis çağırmaz: özellikler yerel raster ve vektör katmanlarından hesaplanır.

**Özellik kaynakları**
| Özellik | Kaynak | Çözünürlük / tarih |
|---|---|---|
| NDVI, NDBI, MNDWI | Sentinel-2 SR Harmonized (Google Earth Engine) | 10 m, 01.09.2026–30.11.2026 medyan |
| VIIRS gece ışığı | NOAA VIIRS DNB aylık | ~500 m, son 12 ay ortalaması |
| Yükseklik, eğim | SRTM | 30 m |
| Yapılaşma payı, değişim (5 yıl), ağaç ve tarım payı, arazi örtüsü | Dynamic World V1 | 10 m, 2026 güz dönemi (değişim için 2021 güzü) |
| Yol, durak, okul, hastane, park, su, AVM mesafesi; bina sayısı | OpenStreetMap | vektör, indirme tarihindeki sürüm |
| İmar, KAKS, gabari, tapu, alan, fiyat | İlan siteleri (el ile) | 2026 sonbahar toplama dönemi |

Raster özellikler, GEE'de 10 m çözünürlükten ortak 30 m ızgaraya indirgenir ve her noktanın çevresindeki 100 m'lik disk üzerinden ortalaması alınır.
"""
ABOUT_EN = """
**Purpose.** To estimate the TL/m² value of a parcel in Çukurova, Adana, from relationships learned from land listings,
and to support the question "is the asking price fair?".

**How it works.** Listing points (collected manually, no scraping) → raster and OpenStreetMap features for each point →
machine-learning models (neighbourhood-blocked spatial cross-validation) → best model {algo} → estimates for the whole district on a 60 m grid.
The running app calls no external service: features are computed from local raster and vector layers.

**Feature sources**
| Feature | Source | Resolution / date |
|---|---|---|
| NDVI, NDBI, MNDWI | Sentinel-2 SR Harmonized (Google Earth Engine) | 10 m, median of 2026-09-01 to 2026-11-30 |
| VIIRS night-time light | NOAA VIIRS DNB monthly | ~500 m, mean of the last 12 months |
| Elevation, slope | SRTM | 30 m |
| Built share, 5-year change, tree and crop share, land cover | Dynamic World V1 | 10 m, autumn 2026 (autumn 2021 for the change) |
| Distance to roads, bus stops, schools, hospitals, parks, water, malls; building counts | OpenStreetMap | vector, version at download time |
| Zoning, KAKS, gabari, title deed, area, price | Listing websites (manual) | autumn 2026 collection period |

Raster features are aggregated in GEE from 10 m to a common 30 m grid and averaged over a 100 m disk around each point.
"""
LIMITS_TR = """
**Sınırlılıklar**
- Yaklaşık 300 ilanla eğitildi; harita bölgesel eğilimi gösterir, tek tek parselin fiyatını belirlemez. Ayrıntılı desenler model gürültüsü olabilir.
- İstenen fiyatlar (ilan fiyatları) gerçekleşen satış fiyatı değildir; müzakere payı içerir.
- Bazı özellikler 500 m çözünürlüklüdür (gece ışığı), harita üzerinde kareler görülebilir.
- Üzerinde yapı olan tarlalar ve özel ürünlü (ör. bahçe) araziler fiyatı farklılaştırabilir.
- Model yalnızca Çukurova ilçesi için geçerlidir.
"""
LIMITS_EN = """
**Limitations**
- Trained on about 300 listings; the map shows regional trends and does not determine the price of an individual parcel. Fine patterns may be model noise.
- Asking prices (listing prices) are not transaction prices; they include a negotiation margin.
- Some features have a 500 m resolution (night-time light), so blocks may be visible on the map.
- Fields with buildings on them and parcels with special crops (e.g. orchards) can have different prices.
- The model is valid for Çukurova district only.
"""


def page_about():
    header(L('9. Hakkında: veri, yöntem ve sınırlılıklar', '9. About: data, method and limitations'))
    st.markdown(L(ABOUT_TR, ABOUT_EN).replace('{algo}', S.pkg['algorithm']))
    if R['comparison'] is not None:
        st.markdown(f"**{L('Model karşılaştırması (mekânsal çapraz doğrulama)', 'Model comparison (spatial cross-validation)')}**")
        st.dataframe(R['comparison'], hide_index=True, width='stretch')
    st.markdown(L(LIMITS_TR, LIMITS_EN))
    st.markdown(f"**{L('Ekip', 'Team')}:** " + '; '.join(f'{n} ({no})' for n, no, _ in cfg.MEMBERS) + f"  \n**Supervisor:** {cfg.SUPERVISOR}")
    footer()


PAGES = {
    'map': (page_map, '1. Harita ve tahmin', '1. Map and estimate'),
    'fair': (page_fair, '2. Adil fiyat kontrolü', '2. Fair-price check'),
    'search': (page_search, '3. İlan arama', '3. Listing search'),
    'filter': (page_filter, '4. Filtre ve görselleştirme', '4. Filter and visualisation'),
    'index': (page_index, '5. Fiyat endeksi haritası', '5. Price index map'),
    'scenario': (page_scenario, '6. Senaryo analizi', '6. Scenario analysis'),
    'upload': (page_upload, '7. Veri yükle ve modeli güncelle', '7. Upload data and update model'),
    'download': (page_download, '8. Sonuçları indir', '8. Download results'),
    'about': (page_about, '9. Hakkında', '9. About'),
}
with st.sidebar:
    st.radio('Language / Dil', ['English', 'Türkçe'], key='lang_choice', horizontal=True)
    st.markdown(f"### {L('Çukurova Arsa Değerleme', 'Çukurova Land Valuation')}")
    page = st.radio(L('Sayfa', 'Page'), list(PAGES), key='page', format_func=lambda k: L(PAGES[k][1], PAGES[k][2]))
    st.checkbox(L('Çevrimiçi altlık harita (isteğe bağlı)', 'Online basemap (optional)'), True, key='basemap')
    st.divider()
    st.caption(f"Model **{S.pkg['version']}** · {S.pkg['algorithm']} · {S.pkg['trained_at'][:10]} · {S.pkg['n_train']} {L('ilan', 'listings')}")
    st.caption(f"R² {S.pkg['cv_metrics']['R2']:.2f} · MAE {TL(S.pkg['cv_metrics']['MAE_TL_m2'])} TL/m²")
    st.caption('Supervisor: ' + cfg.SUPERVISOR)
PAGES[page][0]()
