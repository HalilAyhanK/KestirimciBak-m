# -*- coding: utf-8 -*-
"""
KestirimciBakim — Eğitim ve skorlama (UNSUPERVISED / anomali tespiti)
====================================================================
Azure PdM telemetrisi (veya aynı şemadaki kendi verin) üzerinde, ARIZA ETİKETİ
KULLANMADAN çalışır. Gerçek sahada (etiketsiz fabrika) aynen bu mantık kullanılır.

Yöntem
------
1) Telemetriden makine başına 24 saatlik hareketli ortalama + std özellikleri.
2) Anomali skoru = İKİ sapmanın birleşimi (en kötüsü):
     A) Global robust Mahalanobis  -> "tüm filoya göre anormal mi?"
     B) Makine-bazlı z-RMS          -> "kendi normaline göre anormal mi?"
   Bu, çok değişkenli bir kontrol grafiği gibidir (SPC mantığının sensöre taşınmışı).
3) Skor -> SAĞLIK SKORU (0-100) ve seviye (Sağlıklı/İzle/Uyarı/Kritik).
4) Isolation Forest (ML) ile bağımsız çapraz kontrol.
5) DOĞRULAMA (opsiyonel): gerçek arıza kayıtları YALNIZCA burada kullanılır —
   skorun arızadan ne kadar önce yükseldiğini ölçmek için. Arıza kaydı yoksa
   bu adım otomatik atlanır; izleme aynen çalışır.

Çıktı: pano_veri.json  (tek dosya HTML panel bunu içine gömer)

Kod yapısı
----------
- CONFIG            : tüm ayarlanabilir parametreler tek yerde.
- load_data         : CSV'leri yükler, doğrular, opsiyonel dosyaları işaretler.
- engineer_features : 24s hareketli özellikler.
- score_*           : A (global), B (makine-bazlı), füzyon, sağlık, Isolation Forest.
- validate          : sızıntı-korumalı erken-yakalama doğrulaması (etiketle).
- build_*           : makine kartları, dağılımlar, örnek vaka, simülatör parametreleri.
- main              : hepsini birleştirir, pano_veri.json yazar.
"""
from __future__ import annotations
import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.covariance import MinCovDet, EmpiricalCovariance

# ============================================================ CONFIG
BURASI = Path(__file__).resolve().parent
VERI   = BURASI / "veri"
CIKTI  = BURASI / "pano_veri.json"

class CONFIG:
    # Sensörler (kendi sensör adların farklıysa burayı düzenle)
    SENSORLER    = ["volt", "rotate", "pressure", "vibration"]
    SENSOR_TR    = {"volt": "Voltaj", "rotate": "Devir", "pressure": "Basınç", "vibration": "Titreşim"}
    SENSOR_BIRIM = {"volt": "V", "rotate": "rpm", "pressure": "bar", "vibration": "mm/s"}
    KOMP_AD      = {"comp1": "Komponent 1", "comp2": "Komponent 2", "comp3": "Komponent 3", "comp4": "Komponent 4"}

    ROLL_WIN     = 24      # hareketli pencere (saat)
    VAL_WIN      = 72      # arıza öncesi doğrulama penceresi (saat) = 3 gün
    POST_FAIL    = 24      # arıza sonrası 'normal' havuzdan çıkarılan saat
    RND          = 42      # tekrarlanabilirlik için sabit tohum
    ORNEK_MAKS   = 60000   # MCD/IF için örneklem üst sınırı (bellek/süre)
    MCD_SUPPORT  = 0.85    # MinCovDet support fraction

    IF_TREES     = 200
    IF_CONTAM    = 0.02

    # Skor -> sağlık eşleme çıpaları (yüzdelik -> sağlık) ve seviye sınırları
    CAPA_Q       = [50, 85, 95, 98, 99.5, 100]
    CAPA_SAGLIK  = [96, 82, 70, 50, 30,   4]
    SEV_SAGLIKLI = 70
    SEV_IZLE     = 50
    SEV_UYARI    = 30
    ESIK_IZLE_Q  = 95      # sağlık 70 sınırı — erken işaret
    ESIK_UYARI_Q = 98      # sağlık 50 sınırı — aksiyon alınacak alarm
    EGRI_Q       = [80, 85, 90, 93, 95, 97, 98, 99, 99.5]

    BAKIM_ARALIK_GUN = 180  # bu süre aşılırsa komponent 'riskli' (buluşsal)
    HATA_PENCERE_GUN = 30
    HATA_ESIK        = 3

    # RUL (kalan faydalı ömür) — sağlık trendi ekstrapolasyonu
    RUL_PENCERE_GUN  = 14    # eğim için son kaç günlük sağlık kullanılsın
    RUL_MIN_GUN      = 6     # bu sayıdan az günlük nokta varsa 'yetersiz veri'
    RUL_EGIM_ESIK    = 0.25  # eğim bu eşikten daha dik düşmüyorsa 'stabil' (sağlık/gün)
    RUL_MAKS_GUN     = 180   # bu ufkun ötesi pratikte 'stabil' sayılır (gösterim ufku)


def jf(x, n=3):
    return round(float(x), n)


# ============================================================ veri yükleme
def load_data():
    """CSV'leri yükler, zorunlu olanları doğrular, opsiyonelleri işaretler."""
    if not (VERI / "PdM_telemetry.csv").exists():
        sys.exit(f"HATA: {VERI/'PdM_telemetry.csv'} bulunamadı.")
    tel = pd.read_csv(VERI / "PdM_telemetry.csv", parse_dates=["datetime"])

    zorunlu = ["datetime", "machineID"] + CONFIG.SENSORLER
    eksik = [c for c in zorunlu if c not in tel.columns]
    if eksik:
        sys.exit(f"HATA: telemetride eksik kolon(lar): {eksik}. Beklenen: {zorunlu}")

    # NaN temizliği: sensör boşluklarını makine içinde ileri/geri doldur, kalanı düş
    tel = tel.sort_values(["machineID", "datetime"]).reset_index(drop=True)
    for s in CONFIG.SENSORLER:
        tel[s] = pd.to_numeric(tel[s], errors="coerce")
    g0 = tel.groupby("machineID")
    tel[CONFIG.SENSORLER] = g0[CONFIG.SENSORLER].transform(lambda x: x.ffill().bfill())
    onceki = len(tel)
    tel = tel.dropna(subset=CONFIG.SENSORLER).reset_index(drop=True)
    if len(tel) < onceki:
        print(f"  Uyarı: {onceki-len(tel)} satır eksik sensör değeri nedeniyle düşürüldü.")

    def opt(ad, tarih=True):
        p = VERI / ad
        if not p.exists():
            return None
        try:
            df = pd.read_csv(p, parse_dates=["datetime"] if tarih else None)
            return df if len(df) else None
        except Exception as e:
            print(f"  Uyarı: {ad} okunamadı ({e}); atlanıyor.")
            return None

    mac  = opt("PdM_machines.csv", tarih=False)
    if mac is None or "machineID" not in mac.columns:
        # model/age yoksa varsayılan üret
        mac = pd.DataFrame({"machineID": sorted(tel.machineID.unique())})
    if "model" not in mac.columns: mac["model"] = "model?"
    if "age" not in mac.columns:   mac["age"] = 0

    fail = opt("PdM_failures.csv")
    err  = opt("PdM_errors.csv")
    mnt  = opt("PdM_maint.csv")

    REF = tel["datetime"].max()
    print(f"  {len(tel):,} satır, {tel.machineID.nunique()} makine, referans an: {REF}")
    print(f"  Opsiyonel: failures={'var' if fail is not None else 'yok'}, "
          f"errors={'var' if err is not None else 'yok'}, maint={'var' if mnt is not None else 'yok'}")
    return tel, mac, fail, err, mnt, REF


# ============================================================ özellikler
def engineer_features(tel):
    """Makine başına 24s hareketli ortalama + std -> özellik matrisi X."""
    g = tel.groupby("machineID")
    ozellikler = []
    for s in CONFIG.SENSORLER:
        tel[f"{s}_ort"] = g[s].transform(lambda x: x.rolling(CONFIG.ROLL_WIN, min_periods=1).mean())
        tel[f"{s}_std"] = g[s].transform(lambda x: x.rolling(CONFIG.ROLL_WIN, min_periods=1).std()).fillna(0.0)
        ozellikler += [f"{s}_ort", f"{s}_std"]
    X = tel[ozellikler].to_numpy()
    return X, ozellikler


# ============================================================ skorlama
def score_global_A(X):
    """A) Global robust Mahalanobis (MCD; düşerse EmpiricalCovariance)."""
    rng = np.random.default_rng(CONFIG.RND)
    ornek = rng.choice(len(X), size=min(CONFIG.ORNEK_MAKS, len(X)), replace=False)
    try:
        rob = MinCovDet(random_state=CONFIG.RND, support_fraction=CONFIG.MCD_SUPPORT).fit(X[ornek])
        mu, cov = rob.location_, rob.covariance_
    except Exception as e:
        print("  MinCovDet düştü, EmpiricalCovariance:", e)
        ec = EmpiricalCovariance().fit(X[ornek]); mu, cov = ec.location_, ec.covariance_
    # Mahalanobis uzaklığı: ortalamadan, sensörlerin birlikte değişimini (kovaryans)
    # hesaba katarak ölçülen uzaklık. Büyük değer = filoya göre anormal.
    cov_inv = np.linalg.pinv(cov)      # kovaryans matrisinin tersi
    fark = X - mu                      # her ölçümün filo ortalamasından farkı
    # Her satır (ölçüm) için:  A = karekök( fark · Σ⁻¹ · fark )
    A = np.sqrt(np.maximum(np.sum((fark @ cov_inv) * fark, axis=1), 0.0))
    return A, ornek


def score_machine_B(tel):
    """B) Makine-bazlı sapma: her makine KENDİ normaline göre kıyaslanır.

    Her sensör için makinenin kendi medyanı (= robust ortalama) ve MAD'ı
    (= robust standart sapma) alınır; değer kaç 'sapma' uzaktaysa o kadar anormaldir.
    Tüm sensörlerin bu sapmalarının karekök-ortalaması (z-RMS) = B.
    """
    B = np.zeros(len(tel))
    for mid, df in tel.groupby("machineID"):          # her makineyi ayrı ele al
        kareler_toplami = np.zeros(len(df))
        for s in CONFIG.SENSORLER:
            col = tel.loc[df.index, f"{s}_ort"]
            med = col.median()                         # makinenin kendi normali
            mad = (col - med).abs().median() * 1.4826 + 1e-9   # robust std
            z = (col - med) / mad                      # kaç sapma uzakta
            kareler_toplami += (z ** 2).to_numpy()
        B[df.index] = np.sqrt(kareler_toplami / len(CONFIG.SENSORLER))   # z-RMS
    return B


def zn(x):
    """Robust z-normalizasyon (medyan merkezli, IQR/1.349 ölçekli)."""
    return (x - np.median(x)) / ((np.percentile(x, 75) - np.percentile(x, 25)) / 1.349 + 1e-9)


def saglik_haritasi(skor):
    """Skor -> 0-100 sağlık (yüzdelik çıpalarla parçalı-doğrusal)."""
    P = {q: float(np.percentile(skor, q)) for q in CONFIG.CAPA_Q}
    skor_capa = [P[q] for q in CONFIG.CAPA_Q]
    def saglik(v):
        return np.clip(np.interp(v, skor_capa, CONFIG.CAPA_SAGLIK), 0, 100)
    return P, saglik


def seviye(h):
    if h >= CONFIG.SEV_SAGLIKLI: return "Sağlıklı"
    if h >= CONFIG.SEV_IZLE:     return "İzle"
    if h >= CONFIG.SEV_UYARI:    return "Uyarı"
    return "Kritik"


# ============================================================ RUL (kalan faydalı ömür)
def _theil_sen(y):
    """Robust eğim: gün-indeksine göre ikili eğimlerin medyanı (Theil-Sen). Birim: sağlık/gün."""
    y = np.asarray(y, float); n = len(y); sl = []
    for i in range(n):
        for j in range(i + 1, n):
            sl.append((y[j] - y[i]) / (j - i))
    sl = np.asarray(sl)
    return float(np.median(sl)), sl


def rul_hesapla(saglik_gunluk):
    """
    Günlük sağlık trendinden RUL. Felsefeye sadık: etiketsiz, sadece trend ekstrapolasyonu.
    -> resmi RUL = Kritik(30)'a kalan gün; ayrıca Uyarı(50)'ye kalan gün ve belirsizlik bandı.
    durum: 'yetersiz veri' | 'stabil' | 'azalıyor' | 'kritik'
    """
    h = [v for v in saglik_gunluk if v is not None and np.isfinite(v)]
    bos = {"durum": "yetersiz veri", "rul": None, "rul_uyari": None, "band": None, "egim": None}
    if len(h) < CONFIG.RUL_MIN_GUN:
        return bos
    K = min(len(h), CONFIG.RUL_PENCERE_GUN)
    h = np.asarray(h[-K:], float)
    h0 = float(np.median(h[-3:]))            # robust güncel sağlık seviyesi
    egim, sl = _theil_sen(h)                 # sağlık/gün
    KRIT, UYARI = CONFIG.SEV_UYARI, CONFIG.SEV_IZLE  # 30 ve 50

    stabil = {"durum": "stabil", "rul": None, "rul_uyari": None, "band": None, "egim": jf(egim, 3)}
    if h0 <= KRIT:                           # zaten kritik
        return {"durum": "kritik", "rul": 0.0, "rul_uyari": 0.0, "band": [0.0, 0.0], "egim": jf(egim, 3)}
    if egim >= -CONFIG.RUL_EGIM_ESIK:        # anlamlı düşüş yok
        return stabil

    def gun(L):
        if h0 <= L: return 0.0
        return (h0 - L) / (-egim)
    rul_k = gun(KRIT)
    if rul_k >= CONFIG.RUL_MAKS_GUN:         # ufkun ötesi → pratikte stabil
        return stabil
    rul_u = gun(UYARI)
    # oransal belirsizlik bandı: eğim dağınıklığına göre [kısa, uzun]
    q1 = float(np.percentile(sl, 25)); q3 = float(np.percentile(sl, 75))
    disp = min(max((q3 - q1) / (abs(egim) + 1e-9), 0.15), 1.5)
    lo = max(rul_k / (1 + disp), 0.0)
    hi = min(rul_k * (1 + disp), CONFIG.RUL_MAKS_GUN)
    return {"durum": "azalıyor", "rul": jf(rul_k, 1), "rul_uyari": jf(rul_u, 1),
            "band": [jf(lo, 1), jf(hi, 1)], "egim": jf(egim, 3)}


def _rank(x):
    x = np.asarray(x, float); order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(len(x)); return r


def _kor(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0: return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def rul_degerlendir(tel, fail):
    """
    RUL doğrulaması (etiketle, yalnız ölçüm): arızaya farklı 'kalan gün' (lead) noktalarında
    trendden RUL tahmin et; tahmin gerçek kalan süreyle azalıyor mu? Spearman korelasyonu raporla.
    """
    if fail is None or not {"machineID", "datetime"}.issubset(fail.columns):
        return None
    mac_tel = {mid: df for mid, df in tel.groupby("machineID")}
    ornek = fail.sample(min(150, len(fail)), random_state=CONFIG.RND)
    tahmin, gercek, scatter = [], [], []
    for _, r in ornek.iterrows():
        df = mac_tel.get(r.machineID)
        if df is None: continue
        win = df[(df.datetime <= r.datetime) & (df.datetime >= r.datetime - pd.Timedelta(days=12))]
        if len(win) < 48: continue
        g = win.set_index("datetime")["saglik"].resample("1D").mean().dropna()
        if len(g) < 6: continue
        for L in [7, 5, 3, 2, 1]:
            kesim = r.datetime - pd.Timedelta(days=L)
            gg = g[g.index <= kesim]
            if len(gg) < CONFIG.RUL_MIN_GUN: continue
            res = rul_hesapla(gg.tolist())
            if res["durum"] in ("azalıyor", "kritik") and res["rul"] is not None:
                tahmin.append(res["rul"]); gercek.append(float(L))
                scatter.append({"gercek_gun": float(L), "tahmin_gun": res["rul"]})
    if len(tahmin) < 10:
        return {"n": len(tahmin), "not": "Yeterli azalan trend bulunamadı (ani arızalı veride sınırlı)."}
    sp = _kor(_rank(tahmin), _rank(gercek))
    egilim = []
    for L in [7, 5, 3, 2, 1]:
        vs = [t for t, g in zip(tahmin, gercek) if g == L]
        if vs: egilim.append({"gercek_gun": L, "tahmin_medyan": jf(float(np.median(vs)), 1), "n": len(vs)})
    return {"n": len(tahmin), "spearman": jf(sp, 3), "egilim": egilim, "scatter": scatter[:250]}


# ============================================================ doğrulama
def validate(tel, fail, P):
    """Sızıntı-korumalı erken-yakalama doğrulaması. fail yoksa None döner."""
    if fail is None or "machineID" not in fail.columns or "datetime" not in fail.columns:
        print("  Doğrulama atlandı (arıza kaydı yok) — izleme normal çalışır.")
        return None

    mac_tel = {mid: df for mid, df in tel.groupby("machineID")}
    ESIK_IZLE  = P[CONFIG.ESIK_IZLE_Q]
    ESIK_UYARI = P[CONFIG.ESIK_UYARI_Q]

    # arıza komşuluğundaki saatleri 'normal' havuzdan çıkar (yanlış alarm için)
    fail_idx = set()
    for _, r in fail.iterrows():
        df = mac_tel.get(r.machineID)
        if df is None: continue
        yakin = df[(df.datetime >= r.datetime - pd.Timedelta(hours=CONFIG.VAL_WIN)) &
                   (df.datetime <= r.datetime + pd.Timedelta(hours=CONFIG.POST_FAIL))]
        fail_idx.update(yakin.index.tolist())
    normal_mask = ~tel.index.isin(fail_idx)

    def dogrula(esik):
        yak, leads = 0, []
        for _, r in fail.iterrows():
            df = mac_tel.get(r.machineID)
            if df is None: continue
            pen = df[(df.datetime < r.datetime) &
                     (df.datetime >= r.datetime - pd.Timedelta(hours=CONFIG.VAL_WIN))]
            ust = pen[pen.skor >= esik]
            if len(ust):
                yak += 1
                leads.append((r.datetime - ust.datetime.min()).total_seconds() / 3600)
        fa = float((tel.loc[normal_mask, "skor"] >= esik).mean())
        return yak / len(fail), (float(np.median(leads)) if leads else 0.0), fa

    yak_izle,  lead_izle,  fa_izle  = dogrula(ESIK_IZLE)
    yak_uyari, lead_uyari, fa_uyari = dogrula(ESIK_UYARI)
    print(f"  İzle eşiği : %{yak_izle*100:.0f} yakalama, medyan lead {lead_izle:.0f} saat, yanlış alarm %{fa_izle*100:.1f}")
    print(f"  Uyarı eşiği: %{yak_uyari*100:.0f} yakalama, medyan lead {lead_uyari:.0f} saat, yanlış alarm %{fa_uyari*100:.1f}")

    # Isolation Forest çapraz kontrol (İzle ile eş işaret oranı)
    iso_esik = float(np.percentile(tel["iso"], 95))
    iso_yak = 0
    for _, r in fail.iterrows():
        df = mac_tel.get(r.machineID)
        if df is None: continue
        pen = df[(df.datetime < r.datetime) &
                 (df.datetime >= r.datetime - pd.Timedelta(hours=CONFIG.VAL_WIN))]
        if (pen.iso >= iso_esik).any(): iso_yak += 1
    iso_orani = iso_yak / len(fail)

    # eşik-tarama eğrisi
    egri = []
    for q in CONFIG.EGRI_Q:
        t = float(np.percentile(tel["skor"], q))
        yak = 0
        for _, r in fail.iterrows():
            df = mac_tel.get(r.machineID)
            if df is None: continue
            pen = df[(df.datetime < r.datetime) &
                     (df.datetime >= r.datetime - pd.Timedelta(hours=CONFIG.VAL_WIN))]
            if (pen.skor >= t).any(): yak += 1
        fa = float((tel.loc[normal_mask, "skor"] >= t).mean())
        egri.append({"yanlis_alarm": jf(fa * 100, 2), "yakalama": jf(yak / len(fail) * 100, 1)})

    # örnek vaka (en belirgin yakalama)
    ornek_vaka, en_iyi = None, -1
    for _, r in fail.sample(min(150, len(fail)), random_state=CONFIG.RND).iterrows():
        df = mac_tel.get(r.machineID)
        if df is None: continue
        pen = df[(df.datetime < r.datetime) & (df.datetime >= r.datetime - pd.Timedelta(hours=CONFIG.VAL_WIN))]
        if len(pen) and pen.skor.max() > en_iyi:
            en_iyi = pen.skor.max()
            cv = df[(df.datetime >= r.datetime - pd.Timedelta(days=8)) &
                    (df.datetime <= r.datetime + pd.Timedelta(days=2))]
            komp = CONFIG.KOMP_AD.get(getattr(r, "failure", None), str(getattr(r, "failure", "?")))
            ornek_vaka = {"makine": int(r.machineID), "komponent": komp,
                          "ariza_an": r.datetime.strftime("%Y-%m-%d %H:%M"),
                          "tarih": cv.datetime.dt.strftime("%m-%d %H:%M").tolist()[::3],
                          "saglik": cv.saglik.round(1).tolist()[::3],
                          "vibration": cv.vibration.round(1).tolist()[::3]}

    return {
        "ariza_sayisi": int(len(fail)), "pencere_saat": CONFIG.VAL_WIN,
        "izle":  {"yakalama": jf(yak_izle*100, 1),  "lead": jf(lead_izle, 0),  "yanlis_alarm": jf(fa_izle*100, 2)},
        "uyari": {"yakalama": jf(yak_uyari*100, 1), "lead": jf(lead_uyari, 0), "yanlis_alarm": jf(fa_uyari*100, 2)},
        "iso_orani": jf(iso_orani*100, 1),
        "egri": egri, "ornek": ornek_vaka,
    }


# ============================================================ özellik önemi
def sensor_importance(tel, P):
    anom = tel[tel.skor >= P[98]]
    z_norm = {}
    for s in CONFIG.SENSORLER:
        med = tel[s].median()
        mad = (tel[s] - med).abs().median() * 1.4826 + 1e-9
        z_norm[s] = float((anom[f"{s}_ort"] - med).abs().div(mad).mean()) if len(anom) else 0.0
    toplam_z = sum(z_norm.values()) or 1.0
    return sorted(
        [{"sensor": CONFIG.SENSOR_TR[s], "pay": jf(z_norm[s] / toplam_z * 100, 1)} for s in CONFIG.SENSORLER],
        key=lambda x: -x["pay"])


# ============================================================ makine kartları
def build_machines(tel, mac, err, mnt, REF):
    mac_tel = {mid: df for mid, df in tel.groupby("machineID")}
    mac_map = mac.set_index("machineID")[["model", "age"]].to_dict("index")

    # bakım/hata buluşsalları (opsiyonel dosyalar)
    if mnt is not None and {"datetime", "machineID", "comp"}.issubset(mnt.columns):
        son_maint = (mnt[mnt.datetime <= REF].sort_values("datetime")
                     .groupby(["machineID", "comp"]).datetime.last().reset_index())
    else:
        son_maint = pd.DataFrame(columns=["machineID", "comp", "datetime"])
    def komp_gunler(mid):
        d = {}
        for c in ["comp1", "comp2", "comp3", "comp4"]:
            row = son_maint[(son_maint.machineID == mid) & (son_maint.comp == c)]
            d[c] = int((REF - row.datetime.iloc[0]).days) if len(row) else 999
        return d
    if err is not None and {"datetime", "machineID"}.issubset(err.columns):
        e30 = err[(err.datetime <= REF) & (err.datetime > REF - pd.Timedelta(days=CONFIG.HATA_PENCERE_GUN))]
        err_say = e30.groupby("machineID").size().to_dict()
    else:
        err_say = {}

    sensor_med = {s: tel[s].median() for s in CONFIG.SENSORLER}
    sensor_mad = {s: (tel[s] - sensor_med[s]).abs().median() * 1.4826 + 1e-9 for s in CONFIG.SENSORLER}

    makineler = []
    for mid, df in mac_tel.items():
        son = df.iloc[-1]
        h = float(son.saglik)
        sensor_now = {s: jf(son[s], 1) for s in CONFIG.SENSORLER}
        z = {s: jf((son[s] - sensor_med[s]) / sensor_mad[s], 2) for s in CONFIG.SENSORLER}
        zmax_s = max(CONFIG.SENSORLER, key=lambda s: abs(z[s]))
        kg = komp_gunler(mid)
        riskli = max(kg, key=kg.get)
        hata = int(err_say.get(mid, 0))
        gun = (df.set_index("datetime")[["saglik"] + CONFIG.SENSORLER]
               .resample("1D").mean().dropna().round(2))
        rul = rul_hesapla(gun["saglik"].tolist())
        mm = mac_map.get(mid, {"model": "model?", "age": 0})
        makineler.append({
            "id": int(mid), "model": mm["model"], "yas": int(mm["age"]),
            "saglik": jf(h, 1), "seviye": seviye(h),
            "sensorler": sensor_now, "z": z,
            "riskli_komponent": CONFIG.KOMP_AD[riskli], "komp_gun": kg, "son_hatalar": hata,
            "oneri": oneri_uret(h, zmax_s, abs(z[zmax_s]), riskli, kg, hata),
            "rul": rul,
            "trend": {"tarih": gun.index.strftime("%Y-%m-%d").tolist(),
                      "saglik": gun["saglik"].tolist(),
                      **{s: gun[s].tolist() for s in CONFIG.SENSORLER}},
            "arizalar": [],
        })
    return makineler, mac_tel


def oneri_uret(h, zmax_s, zmax_v, riskli_komp, kg, hata):
    if h >= CONFIG.SEV_SAGLIKLI:
        return "Rutin izleme yeterli. Değerler normal aralıkta."
    p = []
    if zmax_v >= 2:
        ek = {"vibration": "yatak/balans ve bağlantı kontrolü",
              "pressure": "hidrolik/conta ve sızdırmazlık kontrolü",
              "volt": "elektriksel bağlantı ve motor sargısı kontrolü",
              "rotate": "tahrik/kayış ve rulman kontrolü"}.get(zmax_s, "sensör trend kontrolü")
        p.append(f"{CONFIG.SENSOR_TR[zmax_s]} normalin belirgin üzerinde — {ek}")
    if kg.get(riskli_komp, 999) > CONFIG.BAKIM_ARALIK_GUN:
        p.append(f"{CONFIG.KOMP_AD[riskli_komp]} bakım aralığı aşıldı ({kg[riskli_komp]} gün)")
    if hata >= CONFIG.HATA_ESIK:
        p.append(f"Son {CONFIG.HATA_PENCERE_GUN} günde {hata} hata sinyali — yakından izleyin")
    if not p:
        p.append("Anomali tespit edildi — sensör trendlerini inceleyin")
    bas = "ACİL: " if h < CONFIG.SEV_UYARI else "Planla: " if h < CONFIG.SEV_IZLE else "Dikkat: "
    return bas + "; ".join(p) + "."


# ============================================================ dağılımlar + simülatör
def build_distributions(makineler, mac):
    sev_say = {"Sağlıklı": 0, "İzle": 0, "Uyarı": 0, "Kritik": 0}
    for m in makineler:
        sev_say[m["seviye"]] += 1
    ort_saglik = float(np.mean([m["saglik"] for m in makineler])) if makineler else 0.0
    hist_kenar = list(range(0, 101, 10))
    hist = np.histogram([m["saglik"] for m in makineler], bins=hist_kenar)[0].tolist()
    model_saglik = {mdl: jf(np.mean([m["saglik"] for m in makineler if m["model"] == mdl]), 1)
                    for mdl in sorted(mac.model.unique())}
    yas_band = {"0-5": [], "6-10": [], "11-15": [], "16-20": []}
    for m in makineler:
        b = "0-5" if m["yas"] <= 5 else "6-10" if m["yas"] <= 10 else "11-15" if m["yas"] <= 15 else "16-20"
        yas_band[b].append(m["saglik"])
    yas_saglik = {k: (jf(np.mean(v), 1) if v else 0) for k, v in yas_band.items()}
    return sev_say, ort_saglik, hist, hist_kenar, model_saglik, yas_saglik


def simulator_params(tel):
    sim_ref = {}
    for s in CONFIG.SENSORLER:
        med = float(tel[s].median()); mad = float((tel[s] - med).abs().median() * 1.4826 + 1e-9)
        sim_ref[s] = {"med": jf(med, 2), "mad": jf(mad, 3),
                      "min": jf(tel[s].quantile(0.002), 1), "max": jf(tel[s].quantile(0.998), 1)}
    zc = np.sqrt(np.mean([((tel[s] - sim_ref[s]["med"]) / sim_ref[s]["mad"]) ** 2 for s in CONFIG.SENSORLER], axis=0))
    sim_capa = {"z": [jf(np.percentile(zc, q), 3) for q in CONFIG.CAPA_Q],
                "saglik": CONFIG.CAPA_SAGLIK}
    return {"ref": sim_ref, "capa": sim_capa}


# ============================================================ main
def main():
    print("• Veriler yükleniyor...")
    tel, mac, fail, err, mnt, REF = load_data()

    print("• Özellikler hesaplanıyor (24s hareketli ortalama + std)...")
    X, _ = engineer_features(tel)

    print("• A) Global robust Mahalanobis...")
    A, ornek = score_global_A(X)

    print("• B) Makine-bazlı sapma (z-RMS)...")
    B = score_machine_B(tel)

    # İki sinyali ortak (robust) ölçeğe getirip EN KÖTÜSÜNÜ al = mantıksal "VEYA".
    # Makine ister filoya (A) ister kendi normaline (B) göre anormal olsun, skor yükselir.
    tel["skor"] = np.maximum(zn(A), zn(B))

    print("• Isolation Forest (ML çapraz kontrol)...")
    iso = IsolationForest(n_estimators=CONFIG.IF_TREES, contamination=CONFIG.IF_CONTAM,
                          random_state=CONFIG.RND, n_jobs=-1)
    iso.fit(X[ornek])
    tel["iso"] = -iso.score_samples(X)

    P, saglik = saglik_haritasi(tel["skor"].to_numpy())
    tel["saglik"] = saglik(tel["skor"].to_numpy())

    print("• Doğrulama: gerçek arızalarla erken yakalama...")
    dogrulama = validate(tel, fail, P)

    sensor_onem = sensor_importance(tel, P)

    print("• Makineler skorlanıyor ve günlük trendler çıkarılıyor...")
    makineler, mac_tel = build_machines(tel, mac, err, mnt, REF)
    # arıza tarihlerini kartlara işle (varsa)
    if fail is not None and {"machineID", "datetime"}.issubset(fail.columns):
        far = fail.groupby("machineID").datetime.apply(lambda s: s.dt.strftime("%Y-%m-%d").tolist()).to_dict()
        for m in makineler:
            m["arizalar"] = far.get(m["id"], [])

    sev_say, ort_saglik, hist, hist_kenar, model_saglik, yas_saglik = build_distributions(makineler, mac)
    sim = simulator_params(tel)

    print("• RUL (kalan faydalı ömür) hesaplanıyor ve değerlendiriliyor...")
    rul_deg = rul_degerlendir(tel, fail)
    azalan = sorted([m for m in makineler if m["rul"] and m["rul"].get("durum") in ("azalıyor", "kritik")
                     and m["rul"].get("rul") is not None],
                    key=lambda m: m["rul"]["rul"])
    rul_liste = [{"id": m["id"], "saglik": m["saglik"], "seviye": m["seviye"],
                  "rul": m["rul"]["rul"], "band": m["rul"]["band"], "durum": m["rul"]["durum"]}
                 for m in azalan[:12]]
    rul_say = {"azalan": sum(1 for m in makineler if m["rul"] and m["rul"]["durum"] == "azalıyor"),
               "kritik": sum(1 for m in makineler if m["rul"] and m["rul"]["durum"] == "kritik"),
               "stabil": sum(1 for m in makineler if m["rul"] and m["rul"]["durum"] == "stabil")}

    veri = {
        "meta": {
            "uretim": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            "referans_an": REF.strftime("%Y-%m-%d %H:%M"),
            "kaynak": "Microsoft Azure Predictive Maintenance veri seti.",
            "yontem": "Unsupervised — global+makine-bazlı sapma sağlık skoru + Isolation Forest (etiketsiz).",
            "sensorler": CONFIG.SENSORLER, "sensor_tr": CONFIG.SENSOR_TR, "sensor_birim": CONFIG.SENSOR_BIRIM,
            "toplam_olcum": int(len(tel)),
        },
        "filo": {"toplam": len(makineler), "ort_saglik": jf(ort_saglik, 1),
                 "saglikli": sev_say["Sağlıklı"], "izle": sev_say["İzle"],
                 "uyari": sev_say["Uyarı"], "kritik": sev_say["Kritik"]},
        "dagilim": {"hist": hist, "hist_kenar": hist_kenar,
                    "model_saglik": model_saglik, "yas_saglik": yas_saglik, "sensor_onem": sensor_onem},
        "dogrulama": dogrulama,
        "rul": {"liste": rul_liste, "sayim": rul_say, "esik_kritik": CONFIG.SEV_UYARI,
                "esik_uyari": CONFIG.SEV_IZLE, "degerlendirme": rul_deg},
        "simulator": sim,
        "makineler": makineler,
    }
    CIKTI.write_text(json.dumps(veri, ensure_ascii=False), encoding="utf-8")
    print(f"\n✓ Bitti -> {CIKTI.name}  ({CIKTI.stat().st_size/1024:.0f} KB)")
    print(f"  Filo: {sev_say} | ort. sağlık {ort_saglik:.1f}")
    if dogrulama:
        print(f"  Doğrulama (İzle): arızaların %{dogrulama['izle']['yakalama']:.0f}'ı "
              f"medyan {dogrulama['izle']['lead']:.0f} saat önceden işaretlendi.")
    print(f"  RUL: {rul_say['azalan']} azalan, {rul_say['kritik']} kritik, {rul_say['stabil']} stabil makine.")
    if rul_deg and rul_deg.get("spearman") is not None:
        print(f"  RUL değerlendirme: n={rul_deg['n']}, Spearman korelasyon={rul_deg['spearman']} "
              f"(tahmin gerçek kalan süreyle birlikte azalıyor).")

    # Kolaylık: paneli (index.html) de otomatik üret. Başarısız olursa eğitim/çıktı ETKİLENMEZ.
    try:
        import subprocess
        subprocess.run([sys.executable, str(BURASI / "panel_olustur.py")], check=True)
    except Exception as e:
        print(f"  (Not: index.html otomatik üretilemedi: {e}. Elle: python3 panel_olustur.py)")


if __name__ == "__main__":
    main()
