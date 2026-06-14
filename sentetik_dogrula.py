# -*- coding: utf-8 -*-
"""
RUL doğrulaması — kontrollü KADEMELİ bozulmalı sentetik fabrika.
Her bozulan makinenin gerçek arıza anı bilinir (ground-truth). Aynı egit.py model
hattı uygulanır; arızadan farklı 'kalan gün' noktalarında tahmini RUL ile gerçek
kalan süre karşılaştırılır (MAE + Spearman + kalibrasyon grafiği).
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import egit
C = egit.CONFIG; SENS = C.SENSORLER
rng = np.random.default_rng(7)
BASE  = {"volt":170,"rotate":450,"pressure":100,"vibration":40}
NOISE = {"volt":4,"rotate":10,"pressure":3,"vibration":1.5}
N_MAK, GUN = 40, 60

rows, gercek_fail = [], {}
for mid in range(1, N_MAK+1):
    bozulan = mid <= 28
    t0 = pd.Timestamp("2021-01-01")
    if bozulan:
        fail_h = int(rng.integers(30*24, GUN*24))
        start  = int(fail_h - rng.integers(12*24, 22*24))
        sb     = rng.choice(SENS[1:])
    for h in range(GUN*24):
        if bozulan and h > fail_h: break          # run-to-failure: arızada kayıt biter
        r = {"datetime": t0 + pd.Timedelta(hours=h), "machineID": mid}
        for s in SENS:
            v = BASE[s] + rng.normal(0, NOISE[s])
            if bozulan and h >= start and s == sb:
                frac = (h - start) / max(fail_h - start, 1)
                v += frac * 11 * NOISE[s]          # kademeli kayma → arızada belirgin
            r[s] = v
        rows.append(r)
    if bozulan: gercek_fail[mid] = t0 + pd.Timedelta(hours=fail_h)

tel = pd.DataFrame(rows).sort_values(["machineID","datetime"]).reset_index(drop=True)
print(f"sentetik: {len(tel):,} satır, {tel.machineID.nunique()} makine, {len(gercek_fail)} bozulan")

# --- aynı model hattı ---
X, _ = egit.engineer_features(tel)
A, _ = egit.score_global_A(X)
B = egit.score_machine_B(tel)
tel["skor"] = np.maximum(egit.zn(A), egit.zn(B))
P, saglik = egit.saglik_haritasi(tel["skor"].to_numpy())
tel["saglik"] = saglik(tel["skor"].to_numpy())

# --- RUL tahmin vs gerçek kalan süre ---
mac = {m: df for m, df in tel.groupby("machineID")}
pred, gercek = [], []
for mid, ft in gercek_fail.items():
    df = mac[mid]
    for L in [10,7,5,3,2,1]:
        kesim = ft - pd.Timedelta(days=L)
        g = df[df.datetime <= kesim].set_index("datetime")["saglik"].resample("1D").mean().dropna()
        if len(g) < C.RUL_MIN_GUN: continue
        res = egit.rul_hesapla(g.tolist())
        if res["durum"] in ("azalıyor","kritik") and res["rul"] is not None:
            pred.append(res["rul"]); gercek.append(L)
pred, gercek = np.array(pred), np.array(gercek)
mae = float(np.mean(np.abs(pred - gercek)))
sp  = egit._kor(egit._rank(pred), egit._rank(gercek))
print(f"\nSONUÇ: n={len(pred)} | MAE={mae:.1f} gün | Spearman={sp:.3f}")
for L in [10,7,5,3,2,1]:
    v = pred[gercek == L]
    if len(v): print(f"  gerçek {L:>2}g → tahmini RUL medyan {np.median(v):.1f}g (n={len(v)})")

plt.figure(figsize=(5.6,5))
plt.scatter(gercek, pred, alpha=0.5, color="#2E5496", label="prediction points")
plt.plot([0,11],[0,11], "--", color="#A21F2D", label="ideal (y=x)")
plt.xlabel("Actual remaining time to failure (days)"); plt.ylabel("Predicted RUL to Critical(30) (days)")
plt.title(f"Synthetic gradual degradation — RUL validation\nMAE={mae:.1f} days · Spearman={sp:.2f} · n={len(pred)}")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig("rul_dogrulama.png", dpi=150)
print("✓ rul_dogrulama.png yazıldı")
