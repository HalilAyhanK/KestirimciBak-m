# Kestirimci Bakım Panosu

> Etiketsiz (unsupervised) anomali tespitiyle çalışan, **tek dosyalık** ve **çevrimdışı** fabrika izleme panosu.
> Makinelerin *normal davranışını* öğrenir, sapmaları yakalar ve arızaya yaklaşanları önceden işaretler — **geçmiş arıza kaydı gerektirmez.**

*A single-file, offline predictive-maintenance dashboard based on unsupervised anomaly detection. It learns each machine's normal behaviour, flags deviations and estimates Remaining Useful Life (RUL) — without requiring any historical failure labels.*

---

## İçindekiler

- [Genel Bakış](#genel-bakış)
- [Hızlı Başlangıç](#hızlı-başlangıç)
- [Yöntem](#yöntem-özet)
- [Sayfalar](#sayfalar)
- [Ekran Görüntüleri](#ekran-görüntüleri)
- [Doğrulama Sonuçları](#doğrulama-sonuçları)
- [Kendi Verinizle Çalıştırma](#kendi-verinizle-çalıştırma)
- [Proje Yapısı](#proje-yapısı)
- [Gereksinimler](#gereksinimler)
- [Sınırlar](#sınırlar-ve-notlar)

---

## Genel Bakış

Uygulama, fabrikadaki makinelerin sensör telemetrisini (voltaj, devir, basınç, titreşim) izleyerek her makineye **0–100 arası bir Sağlık Skoru** verir, makineleri dört duruma ayırır ve arıza riski taşıyanları önceliklendirir. Ayrıca her makine için **Kalan Faydalı Ömür (RUL)** tahmini üretir.

Klasik (denetimli) arıza tahmin modellerinden farkı, **arıza etiketine ihtiyaç duymamasıdır.** Çoğu fabrikada geçmiş arızaların düzenli kaydı tutulmaz; bu yöntem tam da bu durum için tasarlanmıştır. Mantık, kalite kontroldeki **istatistiksel süreç kontrolü (SPC) kontrol grafiğinin** çok değişkenli hâlidir: normal aralığın dışına çıkan ölçüm anomalidir.

Demo verisi olarak **Microsoft Azure Predictive Maintenance** seti (100 makine, 1 yıl, saatlik — 876.100 ölçüm) kullanılır. Gerçek kullanımda bu veri kendi fabrika verinizle değiştirilir.

---

## Hızlı Başlangıç

**Sadece izlemek için:** `index.html` dosyasına **çift tıklayın.** Tarayıcıda açılır. Kurulum, sunucu veya internet gerekmez — Chart.js ve tüm veriler dosyanın içine gömülüdür. E-posta veya USB ile paylaşabilirsiniz; karşı taraf da çift tıklayıp açar.

---

## Yöntem (özet)

Anomali skoru, iki tamamlayıcı sapma sinyalinin birleşimidir:

1. **Global robust Mahalanobis (MCD)** — *"Bu makine tüm filoya göre anormal mi?"* Aykırı değerlere dayanıklı kovaryansla, sensörlerin birlikte değişimini hesaba katar.
2. **Makine-bazlı sapma (z-RMS, medyan/MAD)** — *"Bu makine kendi normaline göre anormal mi?"* Filoda sıra dışı görünmeyen ama kendi içinde kaymış makineleri yakalar.

İki sinyal ortak ölçeğe getirilip **en kötüsü** alınır (`skor = max(z(A), z(B))`, mantıksal "VEYA"). Skor, yüzdelik çıpalarla **0–100 Sağlık Skoruna** ve dört seviyeye dönüştürülür:

| Seviye | Sağlık | Anlamı |
|--------|--------|--------|
| 🟢 Sağlıklı | ≥ 70 | Rutin izleme yeterli |
| 🟡 İzle | 50 – 70 | Erken işaret; trendi izle |
| 🟠 Uyarı | 30 – 50 | Bakım planla |
| 🔴 Kritik | < 30 | Acil müdahale |

Bağımsız bir **Isolation Forest** (ML) çapraz kontrol olarak çalışır. **RUL**, günlük sağlık trendine **Theil-Sen** robust eğimi uydurularak Kritik(30) eşiğine kalan gün olarak tahmin edilir.

Tüm robust seçimler (MCD, medyan/MAD, Theil-Sen) bilinçlidir: "normal" tanımının birkaç bozuk ölçümle kirlenmesini önler.

---

## Sayfalar

| Sayfa | Ne gösterir |
|-------|-------------|
| **Filo Görünümü** | 100 makinenin renkli haritası, KPI'lar ve "en kötüden" sıralı acil aksiyon listesi |
| **Makine Detayı** | Tek makinenin sağlık skoru, sensör sapmaları (σ), komponent durumu, öneri, RUL ve yıllık trend |
| **Gösterge Paneli** | Sağlık dağılımı, anomaliyi süren sensörler, model ve yaş bazında sağlık |
| **Anomali & Doğrulama** | Yöntemin açıklaması ve gerçek arızalarla doğrulama sonuçları |
| **Simülasyon** | Sensör değerlerini elle deneyip anlık sağlık tahmini (tarayıcıda canlı hesaplanır) |

---

## Ekran Görüntüleri

| Filo Görünümü | Makine Detayı |
|---|---|
| ![Filo Görünümü](Ekran/01_filo.png) | ![Makine Detayı](Ekran/02_makine.png) |

| Gösterge Paneli | Simülasyon |
|---|---|
| ![Gösterge Paneli](Ekran/03_gosterge.png) | ![Simülasyon](Ekran/04_simulasyon.png) |

| Veri Hazırlama | Doğrulama |
|---|---|
| ![Veri Hazırlama](Ekran/05_hazirlama.png) | ![Doğrulama](Ekran/06_dogrulama.png) |

---

## Doğrulama Sonuçları

Gerçek arıza kayıtları **modelin eğitiminde kullanılmaz**; yalnızca yöntemin işe yaradığını ölçmek için kullanılır (sızıntı korumalı). Azure demo verisinde:

| Eşik | Yakalama | Medyan erken uyarı | Yanlış alarm |
|------|----------|--------------------|--------------|
| İzle (hassas) | **%67** | **29 saat** | %3,72 |
| Uyarı (katı) | %38,8 | 26 saat | **%1,44** |

- **Isolation Forest uyumu:** %85 (bağımsız ML doğrulaması).
- **Anomaliyi süren sensörler:** Basınç %60,2 · Titreşim %18,8 · Devir %12,3 · Voltaj %8,7.
- **RUL:** Azure'daki ani arızalarda trend-RUL zayıftır (Spearman ≈ −0,19); kontrollü kademeli bozulmada güçlüdür (Spearman ≈ +0,47, monoton tahmin). Bkz. `rul_dogrulama.png`.

> Gerçek sahanızda arıza kaydı yoksa bu doğrulama adımı atlanır; izleme aynen çalışır.

---

## Kendi Verinizle Çalıştırma

### Yol A — Uygulama içinde yükle (Python'suz, en kolay)
Sağ üstteki **📁 CSV / JSON Yükle** düğmesiyle telemetri CSV'nizi seçin. Kolon adları farklıysa açılan **Veri Hazırlama** paneli eşleştirmeyi otomatik tahmin eder. Analiz **tarayıcıda anında** yapılır.

### Yol B — Python ile yeniden eğit (birebir, robust sürüm)

> **Önce telemetri verisini indirin.** Büyük telemetri dosyası (76 MB) repoya dâhil
> *değildir* (herkese açık veri tekrarlanmasın diye). [Microsoft Azure Predictive
> Maintenance veri setini Kaggle'dan indirin](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)
> ve `PdM_telemetry.csv` dosyasını `veri/` klasörüne koyun. Diğer küçük CSV'ler
> (`PdM_machines/maint/errors/failures`) repoda zaten mevcuttur.

```bash
cd KestirimciBakim
pip install -r requirements.txt
python3 egit.py          # skorlar -> pano_veri.json VE index.html üretir
```

**Beklenen CSV biçimi** (Azure PdM ile aynı):

| Dosya | Kolonlar | Zorunlu mu? |
|-------|----------|-------------|
| `PdM_telemetry.csv` | `datetime, machineID, volt, rotate, pressure, vibration` | ✅ (Kaggle'dan indirilir) |
| `PdM_machines.csv`  | `machineID, model, age` | ✅ |
| `PdM_maint.csv`     | `datetime, machineID, comp` | ○ |
| `PdM_errors.csv`    | `datetime, machineID, errorID` | ○ |
| `PdM_failures.csv`  | `datetime, machineID, failure` | ○ (yalnızca doğrulama) |

> Sensörleriniz farklı isimdeyse, `egit.py` içindeki `CONFIG.SENSORLER` listesini düzenlemeniz yeterli.

---

## Proje Yapısı

```
KestirimciBakim/
├── index.html            ← AÇILACAK DOSYA (tek dosya, çevrimdışı, kendi kendine yeterli)
├── egit.py               ← Eğitim + skorlama motoru (anomali tespiti, etiketsiz)
├── panel_olustur.py      ← index.html'i üretir (sablon + veri + Chart.js)
├── sablon.html           ← Arayüz şablonu + tarayıcı-içi skorlayıcı (JS yöntem paritesi)
├── yontem_ozet.py        ← Yöntemin sade çekirdeği (sunum/okuma için)
├── testler.py            ← Birim testler (RUL, sağlık aralığı)
├── sentetik_dogrula.py   ← Kontrollü kademeli-bozulma ile RUL doğrulaması
├── pano_veri.json        ← egit.py çıktısı (panele gömülür)
├── chart.umd.min.js      ← Grafik kütüphanesi (panele gömülür)
├── requirements.txt
├── veri/                 ← Küçük kaynak CSV'ler (telemetri hariç; o Kaggle'dan)
├── Ekran/                ← Arayüz ekran görüntüleri
├── rul_dogrulama.png     ← RUL doğrulama figürü
└── LICENSE               ← MIT
```

Tek komut akışı: `python3 egit.py` → hem `pano_veri.json` hem `index.html` üretilir.

---

## Gereksinimler

Paneli **açmak** için hiçbir şey gerekmez. **Yeniden eğitmek** için Python 3 ve:

```bash
pip install pandas numpy scikit-learn matplotlib
```

---

## Sınırlar ve Notlar

- **Demo veri sizin fabrikanız değildir.** Gerçek bakım kararları için skorlar kendi verinizle yeniden üretilmelidir.
- **Trend tabanlı RUL** yalnızca kademeli bozulmalarda anlamlıdır; ani arızalarda zayıftır (yöntem bunu açıkça raporlar).
- **Komponent "riskli" işareti**, son bakımdan geçen süreye dayalı bir buluşsaldır; kesin arıza tahmini değildir.
- **Simülasyon** sayfasındaki tahmin yaklaşıktır; filo skorları 24 saatlik trend üzerinden hesaplandığı için daha sağlamdır.

---

## Lisans

[MIT](LICENSE) © 2026 Halil Ayhan Kılıçoğlu — serbestçe kullanabilir, değiştirebilir ve dağıtabilirsiniz.

Demo verisi **Microsoft Azure Predictive Maintenance** veri setine aittir ve kendi lisans koşullarına tabidir.

---

*Bu proje İstinye Üniversitesi İngilizce Yönetim Bilişim Sistemleri bölümü BA Degree Project kapsamında geliştirilmiştir.*
