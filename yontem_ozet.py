# -*- coding: utf-8 -*-
"""
YÖNTEM ÖZETİ (sunum için sade sürüm)
====================================
Bu dosya, etiketsiz kestirimci bakım yönteminin ÇEKİRDEĞİNİ baştan sona, tek
parça ve bol yorumla gösterir. (Panel/JSON üretimi, öneri metinleri, RUL ve
ayrıntılı doğrulama grafikleri burada YOK — onlar egit.py'de.)

Adımlar:  veri -> 24s özellik -> A (Mahalanobis) -> B (makine z-RMS)
          -> füzyon -> 0-100 sağlık -> Isolation Forest -> kısa doğrulama
Çalıştır:  python3 yontem_ozet.py
"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest

VERI = Path(__file__).resolve().parent / "veri"
SENSORLER = ["volt", "rotate", "pressure", "vibration"]
SEED = 42

# 1) VERİYİ YÜKLE -----------------------------------------------------------
tel  = pd.read_csv(VERI / "PdM_telemetry.csv", parse_dates=["datetime"])
fail = pd.read_csv(VERI / "PdM_failures.csv",  parse_dates=["datetime"])   # SADECE doğrulama için
tel  = tel.sort_values(["machineID", "datetime"]).reset_index(drop=True)
print(f"{len(tel):,} ölçüm, {tel.machineID.nunique()} makine")

# 2) ÖZELLİK: her sensör için 24 SAATLİK hareketli ortalama + std -----------
#    (Anlık gürültü yerine son 24 saatin eğilimine bakarız; arıza yavaş kaymadır.)
ozellikler = []
for s in SENSORLER:
    grup = tel.groupby("machineID")[s]
    tel[s + "_ort"] = grup.transform(lambda x: x.rolling(24, min_periods=1).mean())
    tel[s + "_std"] = grup.transform(lambda x: x.rolling(24, min_periods=1).std()).fillna(0)
    ozellikler += [s + "_ort", s + "_std"]
X = tel[ozellikler].to_numpy()

# 3) SİNYAL A — Global robust Mahalanobis -----------------------------------
#    "Bu makine TÜM filoya göre anormal mi?"  MCD = aykırılara dayanıklı ortalama/kovaryans.
rng = np.random.default_rng(SEED)
ornek = rng.choice(len(X), size=min(60000, len(X)), replace=False)   # hız için örneklem
model = MinCovDet(support_fraction=0.85, random_state=SEED).fit(X[ornek])
mu, cov_inv = model.location_, np.linalg.pinv(model.covariance_)
fark = X - mu
A = np.sqrt(np.maximum(np.sum((fark @ cov_inv) * fark, axis=1), 0))   # Mahalanobis uzaklığı

# 4) SİNYAL B — Makine kendi normaline göre (z-RMS, medyan/MAD) --------------
#    "Bu makine KENDİ geçmişine göre anormal mi?"  (filoda normal ama kaymış olanları yakalar)
B = np.zeros(len(tel))
for mid, df in tel.groupby("machineID"):
    kare = np.zeros(len(df))
    for s in SENSORLER:
        kolon = tel.loc[df.index, s + "_ort"]
        med = kolon.median()
        mad = (kolon - med).abs().median() * 1.4826 + 1e-9   # robust standart sapma
        kare += (((kolon - med) / mad) ** 2).to_numpy()
    B[df.index] = np.sqrt(kare / len(SENSORLER))

# 5) FÜZYON — iki sinyali ortak ölçeğe getir, EN KÖTÜSÜNÜ al (mantıksal VEYA)-
def z(x):  # robust z: medyan merkezli, IQR ile ölçekli
    return (x - np.median(x)) / ((np.percentile(x, 75) - np.percentile(x, 25)) / 1.349 + 1e-9)
tel["skor"] = np.maximum(z(A), z(B))

# 6) 0–100 SAĞLIK SKORU — skorun yüzdeliklerini sağlığa eşle ----------------
capa_skor = [np.percentile(tel["skor"], q) for q in (50, 85, 95, 98, 99.5, 100)]
capa_sgl  = [96, 82, 70, 50, 30, 4]
tel["saglik"] = np.clip(np.interp(tel["skor"], capa_skor, capa_sgl), 0, 100)
seviye = lambda h: "Sağlıklı" if h >= 70 else "İzle" if h >= 50 else "Uyarı" if h >= 30 else "Kritik"

# 7) ISOLATION FOREST — bağımsız ML çapraz kontrol --------------------------
iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=SEED).fit(X[ornek])
tel["iso"] = -iso.score_samples(X)

# 8) KISA DOĞRULAMA — gerçek arızalarla (yalnız ölçüm, eğitime girmez) -------
ESIK = np.percentile(tel["skor"], 95)        # 'İzle' eşiği
mac = {m: d for m, d in tel.groupby("machineID")}
yak, leads = 0, []
for _, r in fail.iterrows():
    d = mac[r.machineID]
    pen = d[(d.datetime < r.datetime) & (d.datetime >= r.datetime - pd.Timedelta(hours=72))]
    vur = pen[pen.skor >= ESIK]
    if len(vur):
        yak += 1
        leads.append((r.datetime - vur.datetime.min()).total_seconds() / 3600)
print(f"\nDOĞRULAMA: arızaların %{yak/len(fail)*100:.0f}'ı, ortalama (medyan) "
      f"{np.median(leads):.0f} saat önceden işaretlendi.")

# Filo özeti
son = tel.groupby("machineID").last()
say = son["saglik"].apply(seviye).value_counts().to_dict()
print(f"Filo: ortalama sağlık {son['saglik'].mean():.1f} | {say}")
