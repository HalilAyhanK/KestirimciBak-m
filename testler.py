# -*- coding: utf-8 -*-
"""Hızlı akıl/birim testleri:  python3 testler.py"""
import numpy as np, egit

def test_rul_durumlari():
    assert egit.rul_hesapla([90,85,79,72,64,56,48,40,33,29])["durum"] in ("azalıyor","kritik")
    assert egit.rul_hesapla([88,87,88,89,88,87,88,89])["durum"] == "stabil"
    assert egit.rul_hesapla([88,80])["durum"] == "yetersiz veri"
    assert egit.rul_hesapla([25,24,23,22,21,20])["durum"] == "kritik"   # zaten kritik
    print("✓ RUL durumları")

def test_rul_monoton():
    dik = egit.rul_hesapla([90,82,74,66,58,50,42,34])["rul"]
    yavas = egit.rul_hesapla([90,88,86,84,82,80,78,76])["rul"]
    assert dik is not None and yavas is not None and dik < yavas   # dik düşüş → daha kısa RUL
    print("✓ RUL monotonluk (dik düşüş → kısa RUL)")

def test_saglik_araligi():
    P, s = egit.saglik_haritasi(np.linspace(0, 10, 200))
    v = s(np.array([-5.0, 0.0, 5.0, 100.0]))
    assert (v >= 0).all() and (v <= 100).all()
    print("✓ Sağlık skoru 0–100 aralığında")

if __name__ == "__main__":
    test_rul_durumlari(); test_rul_monoton(); test_saglik_araligi()
    print("\nTÜM TESTLER GEÇTİ")
