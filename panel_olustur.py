# -*- coding: utf-8 -*-
"""
panel_olustur.py — Tek dosya HTML panel üretir.
sablon.html + chart.umd.min.js + pano_veri.json  ->  index.html
(Chart.js ve veri doğrudan içine gömülür; index.html çift tıkla, internetsiz açılır.)
"""
from pathlib import Path

B = Path(__file__).resolve().parent
sablon = (B / "sablon.html").read_text(encoding="utf-8")
chartjs = (B / "chart.umd.min.js").read_text(encoding="utf-8")
veri = (B / "pano_veri.json").read_text(encoding="utf-8")

for isaret, icerik, ad in [("/*__CHARTJS__*/", chartjs, "Chart.js"), ("/*__VERI__*/", veri, "veri")]:
    if isaret not in sablon:
        raise SystemExit(f"HATA: şablonda '{isaret}' bulunamadı ({ad} gömülemiyor).")
    sablon = sablon.replace(isaret, icerik)

cikti = B / "index.html"
cikti.write_text(sablon, encoding="utf-8")
print(f"✓ index.html üretildi — {cikti.stat().st_size/1024:.0f} KB (tek dosya, gömülü Chart.js + veri)")
