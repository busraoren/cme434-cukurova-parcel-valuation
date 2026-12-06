# A GIS and ML-Based Land Parcel Valuation System for Decision Support

**Adana – Çukurova arsa (land parcel) değerleme sistemi**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)  <!-- Zenodo DOI alındıktan sonra XXXXXXX yerine gerçek numarayı yazın -->

| | |
|---|---|
| **Course** | CME434 Geographic Information Systems, Karabük University |
| **Group members** | Büşra Ören (2310213050) · Zeynep Büşra Yıldız (2310213255) |
| **Supervisor** | Dr. Öğr. Üyesi Sohaib K. M. Abujayyab |
| **Hosted system** | _(yayın sonrası eklenecek: Streamlit Community Cloud bağlantısı)_ |
| **Zenodo archive** | _(yayın sonrası eklenecek: DOI)_ |

> **Uyarı / Disclaimer:** Sonuçlar yalnızca yol göstericidir; lisanslı bir değerleme uzmanının resmî değerlemesi değildir.
> Results are guidance only and not an official appraisal by a licensed valuation expert.

## Proje özeti
Adana'nın Çukurova ilçesinde el ile toplanan **285 konumlu satılık arsa ilanından** birim fiyat (TL/m²) tahmin eden bir sistem.
Her ilan noktasına uzaktan algılama (Sentinel-2, VIIRS, SRTM, Dynamic World) ve erişilebilirlik (OpenStreetMap) özellikleri eklenmiş,
Global Moran's I / LISA ile mekânsal özilişki test edilmiş, Random Forest, XGBoost, LightGBM ve HistGradientBoosting modelleri
mahalle bazlı mekânsal çapraz doğrulamayla karşılaştırılmış ve en iyi modelle ilçenin tamamı için 30 m değer haritası üretilmiştir.
Web uygulaması (Streamlit) alıcılar, değerleme uzmanları, belediyeler ve planlamacılar için karar desteği sağlar.

## Depo yapısı
```
streamlit_app.py        web uygulaması (giriş noktası)
app_lib.py, app_config.py   uygulama yardımcıları ve proje bilgileri
app_data/               uygulamanın yerel veri katmanları (raster yığını, OSM, model, ızgara özellikleri)
scripts/                veri hazırlama, eğitim ve haritalama betikleri (02 … 07), ortak modüller
notebooks/              Colab defterleri (GEE özellik çıkarma, Moran/LISA, model geliştirme, SHAP)
data/public/            value_points.{csv,gpkg,shp}, regression_dataset.csv (ham ilan verisi YOK)
docs/                   data_dictionary.md, veri kaynakları
outputs/                model karşılaştırma tabloları, haritalar, SHAP grafikleri
requirements.txt        uygulama bağımlılıkları (requirements-colab.txt: eğitim/veri hazırlama)
```

## Yeniden üretme (reproduce)
1. **İlanlar:** el ile toplandı (otomatik kazıma yok), `value_points.csv` olarak `data/public/` içinde.
2. **GEE özellikleri:** `scripts/02_gee_features.py` (Google Earth Engine hesabı gerekir) → 11 raster.
3. **OSM katmanları:** `scripts/03_osm_features.py`.
4. **Raster yığını:** `scripts/04_build_stack.py` (11 raster → 30 m ızgara, 100 m tampon ortalaması).
5. **Model karşılaştırma:** `scripts/05_train_compare.py` → `regression_dataset.csv`, model tabloları, `model_package.joblib`.
6. **Değer haritası (30 m):** `scripts/06_predict_grid.py`.
7. **Uygulama verisi:** `scripts/07_prepare_app_data.py` → `app_data/`.
8. **Uygulamayı çalıştır:** `pip install -r requirements.txt` sonra `streamlit run streamlit_app.py`.

Eğitimde, harita üretiminde ve web uygulamasında **aynı özellik kodu** (`scripts/features_local.py`) kullanılır; uygulama çalışırken
Google Earth Engine veya başka dış servis çağrılmaz.

## Veri ve gizlilik
- Ham ilan verisi (İlan No, URL, satıcı bilgisi) **bu depoda ve Zenodo'da yoktur**; yalnızca modelin ihtiyaç duyduğu değişkenler
  (koordinat, fiyat, m², imar, tarih, tapu, KAKS, gabari) rumuz (`parcel_id`) ile yayımlanır. İlan No ve URL eşleşmesi raporun özel ekindedir.
- İlanlar herkese açık sitelerden, sitelerin kullanım koşullarına uyularak **el ile** toplanmıştır.
- Harita altlığı ve vektör katmanları © OpenStreetMap katkıda bulunanlar (ODbL).

## Sınırlılıklar
Küçük örneklem (285 ilan), istenen fiyatlar gerçekleşen satış fiyatı değildir, bazı özellikler 500 m çözünürlüklüdür ve model yalnızca
Çukurova ilçesi için geçerlidir. Ayrıntılar uygulamadaki "Hakkında" sayfasında ve raporda.

## Lisans
Kod: MIT. Veri: yalnızca bu proje kapsamında, kaynak belirtilerek kullanılabilir.
