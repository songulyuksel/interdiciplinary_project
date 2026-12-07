"""
Sentetik parametre üretimi (20 seçilmiş ürün x 3 senaryo)
==========================================================
Girdi : cikti/secilen_urunler.csv   (abc_urun_secimi.py çıktısı)
Çıktı : cikti/parametreler.csv        -> ürün x senaryo tablosu (sonraki adımların girdisi)
        cikti/senaryo_tanimlari.csv   -> senaryo parametreleri (tedarik süresi dağılımı dahil)
        cikti/varsayim_tablosu.csv    -> rapora koyulabilecek "hangi parametre nasıl üretildi" tablosu

Parametrelerin kaynağı:
  GERÇEK VERİ (M5)   : yıllık talep, ort. günlük talep, günlük std, satış fiyatı
  TÜRETİLMİŞ         : birim maliyet (abc_urun_secimi.py'de fiyat x oran),
                       stoksuzluk maliyeti (birim kâr marjı x çarpan),
                       başlangıç stoğu (ort. günlük talep x kapsama günü)
  VARSAYIM           : sipariş maliyeti, elde tutma oranı, tedarik süresi dağılımı,
                       stoksuzluk çarpanı  -> kaynakla doğrulanmalı!

Bu dosyada rastgelelik YOK; aynı girdiyle her seferinde aynı çıktı üretilir.

Gereken kütüphaneler: pandas, numpy
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# =====================================================================
# CONFIG  -  değiştirilecek her şey burada
# =====================================================================
CONFIG = {
    "input_path": BASE_DIR / "cikti" / "secilen_urunler.csv",
    "output_dir": BASE_DIR / "cikti",

    # Başlangıç stoğu kuralı: ort. günlük talep x bu gün sayısı (yukarı yuvarlanır)
    "initial_cover_days": 7,

    # Senaryolar (düşük / orta / yüksek).  Hepsi VARSAYIMDIR; kaynakla doğrulayın.
    #  ordering_cost    : sipariş başına sabit maliyet (USD, M5 fiyatlarıyla aynı birim)
    #  holding_rate     : yıllık elde tutma oranı (birim maliyetin yüzdesi)
    #  stockout_mult    : stoksuzluk maliyeti = birim kâr marjı x çarpan
    #  lt_values/probs  : tedarik süresi (gün) için kesikli olasılık dağılımı
    "scenarios": {
        "dusuk": {
            "ordering_cost": 2.0,
            "holding_rate": 0.15,
            "stockout_mult": 1.0,
            "lt_values": [1, 2, 3],
            "lt_probs": [0.3, 0.5, 0.2],
        },
        "orta": {
            "ordering_cost": 5.0,
            "holding_rate": 0.20,
            "stockout_mult": 1.5,
            "lt_values": [2, 3, 4, 5],
            "lt_probs": [0.2, 0.4, 0.3, 0.1],
        },
        "yuksek": {
            "ordering_cost": 10.0,
            "holding_rate": 0.30,
            "stockout_mult": 2.0,
            "lt_values": [3, 5, 7, 10],
            "lt_probs": [0.2, 0.4, 0.3, 0.1],
        },
    },
}

REQUIRED_COLS = ["item_id", "abc_class", "annual_demand", "avg_daily_demand",
                 "std_daily_demand", "last_price", "unit_cost"]


# =====================================================================
# 1) GİRDİ OKUMA
# =====================================================================
def load_selected(path):
    """Seçilmiş ürün listesini okur ve gerekli sütunların varlığını kontrol eder."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} dosyasında eksik sütun(lar): {missing}. "
                         f"Önce abc_urun_secimi.py'yi çalıştırdığınızdan emin olun.")
    return df[REQUIRED_COLS].copy()


# =====================================================================
# 2) SENARYO TANIMLARI
# =====================================================================
def validate_scenarios(scenarios):
    """Olasılıkların toplamının 1 olduğunu ve uzunlukların eşleştiğini kontrol eder."""
    for name, p in scenarios.items():
        if len(p["lt_values"]) != len(p["lt_probs"]):
            raise ValueError(f"{name}: lt_values ve lt_probs uzunlukları farklı")
        if not np.isclose(sum(p["lt_probs"]), 1.0):
            raise ValueError(f"{name}: lt_probs toplamı 1 olmalı (şu an {sum(p['lt_probs'])})")


def scenario_table(scenarios):
    """Senaryo parametrelerini tablo olarak döndürür (tedarik süresi ortalaması ve std dahil)."""
    rows = []
    for name, p in scenarios.items():
        v = np.array(p["lt_values"], dtype=float)
        pr = np.array(p["lt_probs"], dtype=float)
        mean = float((v * pr).sum())
        std = float(np.sqrt(((v - mean) ** 2 * pr).sum()))
        rows.append({
            "scenario": name,
            "ordering_cost": p["ordering_cost"],
            "holding_rate": p["holding_rate"],
            "stockout_mult": p["stockout_mult"],
            "lt_values": ",".join(str(x) for x in p["lt_values"]),
            "lt_probs": ",".join(str(x) for x in p["lt_probs"]),
            "lt_mean": round(mean, 3),
            "lt_std": round(std, 3),
        })
    return pd.DataFrame(rows)


# =====================================================================
# 3) ÜRÜN x SENARYO PARAMETRELERİ
# =====================================================================
def build_parameters(products, scen_df, initial_cover_days):
    """Her ürün ve senaryo için tüm parametreleri üretir."""
    base = products.copy()
    base["unit_margin"] = (base["last_price"] - base["unit_cost"]).round(4)

    out = []
    for _, s in scen_df.iterrows():
        d = base.copy()
        d["scenario"] = s["scenario"]
        d["ordering_cost"] = s["ordering_cost"]
        d["holding_rate"] = s["holding_rate"]
        d["holding_cost_per_unit_year"] = (d["unit_cost"] * s["holding_rate"]).round(4)
        d["stockout_cost_per_unit"] = (d["unit_margin"] * s["stockout_mult"]).round(4)
        d["lt_mean"] = s["lt_mean"]
        d["initial_inventory"] = np.ceil(d["avg_daily_demand"] * initial_cover_days).astype(int)
        out.append(d)

    cols = ["item_id", "abc_class", "scenario",
            "annual_demand", "avg_daily_demand", "std_daily_demand",
            "last_price", "unit_cost", "unit_margin",
            "ordering_cost", "holding_rate", "holding_cost_per_unit_year",
            "stockout_cost_per_unit", "lt_mean", "initial_inventory"]
    return pd.concat(out, ignore_index=True)[cols]


# =====================================================================
# 4) KONTROL: parametreler mantıklı mı?
# =====================================================================
def sanity_check(params):
    """
    Sipariş maliyeti değerlerinin makul olup olmadığına bakmak için kaba bir kontrol:
    EOQ = sqrt(2*D*S/h)  ve  EOQ'nun kaç günlük talebe denk geldiği.
    (Asıl EOQ hesabı sonraki adımda yapılacak; bu sadece parametre kalibrasyonu içindir.)
    """
    p = params.copy()
    p["eoq_kaba"] = np.sqrt(2 * p["annual_demand"] * p["ordering_cost"]
                            / p["holding_cost_per_unit_year"])
    p["eoq_gun"] = p["eoq_kaba"] / (p["annual_demand"] / 365)
    summary = p.groupby("scenario")["eoq_gun"].agg(["min", "median", "max"]).round(1)
    print("\nKontrol: EOQ kaç günlük talebe denk geliyor? (gün)")
    print(summary)
    print("Çok uzun süreler (ör. aylar) çıkıyorsa sipariş maliyetini düşürmeyi düşünün.")
    return summary


# =====================================================================
# 5) VARSAYIM TABLOSU (rapor için)
# =====================================================================
def assumption_table(cfg):
    rows = [
        ("Yıllık talep, ort. günlük talep, günlük std", "M5 son 365 gün", "Gerçek veri"),
        ("Satış fiyatı", "sell_prices.csv, mağazadaki son fiyat", "Gerçek veri"),
        ("Birim maliyet", "Son fiyat x U(0,60-0,80), seed sabit (abc_urun_secimi.py)", "Türetilmiş (oran varsayım)"),
        ("Stoksuzluk maliyeti", "Birim kâr marjı x senaryo çarpanı", "Türetilmiş (çarpan varsayım)"),
        ("Başlangıç stoğu", f"Ort. günlük talep x {cfg['initial_cover_days']} gün, yukarı yuvarlama", "Türetilmiş (kural varsayım)"),
        ("Elde tutma maliyeti", "Birim maliyet x yıllık oran (senaryo)", "Varsayım"),
        ("Sipariş maliyeti", "Senaryo başına sabit değer (USD)", "Varsayım"),
        ("Tedarik süresi", "Senaryo başına kesikli olasılık dağılımı", "Varsayım"),
    ]
    return pd.DataFrame(rows, columns=["parametre", "nasil_uretildi", "kaynak_turu"])


# =====================================================================
# 6) ANA AKIŞ
# =====================================================================
def main(cfg=CONFIG):
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    products = load_selected(cfg["input_path"])
    print(f"{len(products)} ürün okundu: "
          f"{products['abc_class'].value_counts().sort_index().to_dict()}")

    validate_scenarios(cfg["scenarios"])
    scen_df = scenario_table(cfg["scenarios"])
    print("\nSenaryolar:")
    print(scen_df.to_string(index=False))

    params = build_parameters(products, scen_df, cfg["initial_cover_days"])
    sanity_check(params)

    params.to_csv(out / "parametreler.csv", index=False)
    scen_df.to_csv(out / "senaryo_tanimlari.csv", index=False)
    assumption_table(cfg).to_csv(out / "varsayim_tablosu.csv", index=False)
    print(f"\n{len(params)} satır (ürün x senaryo) '{out}' klasörüne kaydedildi.")
    return params, scen_df


if __name__ == "__main__":
    main()