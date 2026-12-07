"""
EOQ, güvenlik stoğu ve yeniden sipariş noktası (ROP) hesabı
============================================================
Girdi : cikti/parametreler.csv        (sentetik_parametreler.py çıktısı)
        cikti/senaryo_tanimlari.csv   (tedarik süresi std'si için)
Çıktı : cikti/eoq_rop.csv             -> ürün x senaryo için EOQ, güvenlik stoğu, ROP, maliyetler
        cikti/maliyet_egrisi_<urun>_<senaryo>.png  -> seçilen ürün için maliyet eğrisi

Formüller:
  EOQ            = sqrt(2 * D * S / h)         (D: yıllık talep, S: sipariş maliyeti,
                                                h: birim başına yıllık elde tutma maliyeti)
  Operasyonel TC = (D/Q)*S + (Q/2)*h           (sipariş + elde tutma)
  TIC            = TC + D * birim maliyet      (malzeme maliyeti dahil toplam envanter maliyeti)
  Güvenlik stoğu = z * sqrt(L*sigma_d^2 + d^2*sigma_L^2)
                   (d: ort. günlük talep, sigma_d: günlük talep std'si,
                    L: ort. tedarik süresi, sigma_L: tedarik süresi std'si)
  ROP            = d * L + güvenlik stoğu

Önemli notlar:
  - Güvenlik stoğu formülü talebin yaklaşık normal dağıldığını varsayar. Günlük talebi
    aralıklı/dalgalı ürünlerde (std ~ ort. veya daha büyük) bu varsayım zayıftır; sonuçlar
    Monte Carlo'da (adım B) gerçek talep verisiyle sınanmalıdır.
  - "s_S_ust_seviye" = ROP + EOQ, (s,S) politikası için BAŞLANGIÇ yaklaşımıdır.

Gereken kütüphaneler: pandas, numpy, matplotlib
"""

from math import ceil
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# =====================================================================
# CONFIG  -  değiştirilecek her şey burada
# =====================================================================
CONFIG = {
    "params_path": BASE_DIR / "cikti" / "parametreler.csv",
    "scenarios_path": BASE_DIR / "cikti" / "senaryo_tanimlari.csv",
    "output_dir": BASE_DIR / "cikti",

    "service_level": 0.95,        # hedef hizmet seviyesi (güvenlik stoğu için)
    "plot_item": None,            # None -> listedeki ilk ürün; ya da örn. "FOODS_3_561"
    "plot_scenario": "orta",
}

REQUIRED_PARAM_COLS = ["item_id", "abc_class", "scenario", "annual_demand",
                       "avg_daily_demand", "std_daily_demand", "unit_cost",
                       "ordering_cost", "holding_cost_per_unit_year", "lt_mean"]


# =====================================================================
# 1) GİRDİ OKUMA
# =====================================================================
def load_inputs(params_path, scenarios_path):
    params = pd.read_csv(params_path)
    missing = [c for c in REQUIRED_PARAM_COLS if c not in params.columns]
    if missing:
        raise ValueError(f"{params_path} dosyasında eksik sütun(lar): {missing}. "
                         f"Önce sentetik_parametreler.py'yi çalıştırın.")
    scen = pd.read_csv(scenarios_path)[["scenario", "lt_std"]]
    return params.merge(scen, on="scenario", how="left")


# =====================================================================
# 2) EOQ VE MALİYETLER
# =====================================================================
def eoq_value(D, S, h):
    """Sürekli EOQ değeri."""
    return np.sqrt(2.0 * D * S / h)


def cost_terms(Q, D, S, h):
    """Verilen sipariş miktarı için yıllık sipariş ve elde tutma maliyeti."""
    return (D / Q) * S, (Q / 2.0) * h


def add_eoq(df, working_days=365):
    """EOQ'yu tam sayıya yuvarlayıp maliyetleri ve sipariş sıklığını hesaplar."""
    df = df.copy()
    df["eoq_raw"] = eoq_value(df["annual_demand"], df["ordering_cost"],
                              df["holding_cost_per_unit_year"])
    df["eoq"] = np.maximum(1, df["eoq_raw"].round()).astype(int)

    ordering, holding = cost_terms(df["eoq"], df["annual_demand"],
                                   df["ordering_cost"], df["holding_cost_per_unit_year"])
    df["annual_ordering_cost"] = ordering.round(2)
    df["annual_holding_cost"] = holding.round(2)
    df["operational_tc"] = (ordering + holding).round(2)
    df["material_cost"] = (df["annual_demand"] * df["unit_cost"]).round(2)
    df["tic"] = (df["operational_tc"] + df["material_cost"]).round(2)

    df["orders_per_year"] = (df["annual_demand"] / df["eoq"]).round(1)
    df["cycle_days"] = (df["eoq"] / df["avg_daily_demand"]).round(1)   # bir siparişin kaç günlük talebi karşıladığı
    return df


# =====================================================================
# 3) GÜVENLİK STOĞU VE ROP
# =====================================================================
def add_safety_stock_rop(df, service_level):
    """Talep ve tedarik süresi değişkenliğini birlikte içeren güvenlik stoğu ve ROP."""
    df = df.copy()
    z = NormalDist().inv_cdf(service_level)

    var_term = (df["lt_mean"] * df["std_daily_demand"] ** 2
                + df["avg_daily_demand"] ** 2 * df["lt_std"] ** 2)
    df["z"] = round(z, 4)
    df["safety_stock"] = np.ceil(z * np.sqrt(var_term)).astype(int)
    df["demand_during_lt"] = (df["avg_daily_demand"] * df["lt_mean"]).round(2)
    df["rop"] = np.ceil(df["demand_during_lt"] + df["safety_stock"]).astype(int)

    # (s,S) için başlangıç yaklaşımı: s = ROP, S = ROP + EOQ
    df["s_S_ust_seviye"] = df["rop"] + df["eoq"]
    return df


# =====================================================================
# 4) MALİYET EĞRİSİ GRAFİĞİ
# =====================================================================
def plot_cost_curve(row, save_path):
    """Seçilen ürün ve senaryo için sipariş / elde tutma / toplam operasyonel maliyet eğrisi."""
    D, S, h = row["annual_demand"], row["ordering_cost"], row["holding_cost_per_unit_year"]
    q_max = max(int(row["eoq"] * 3), 20)
    q = np.arange(1, q_max + 1)
    ordering, holding = cost_terms(q, D, S, h)
    total = ordering + holding

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(q, total, label="Operasyonel toplam maliyet (TC)", color="#1A73E8", linewidth=2.5)
    ax.plot(q, holding, label="Elde tutma maliyeti", color="#34A853", linestyle="--")
    ax.plot(q, ordering, label="Sipariş maliyeti", color="#EA4335", linestyle="--")

    eoq = int(row["eoq"])
    ax.axvline(eoq, color="gray", linestyle=":", label=f"EOQ = {eoq}")
    ax.plot(eoq, row["operational_tc"], marker="o", markersize=8, color="#FBBC05")

    ax.set_ylim(0, float(np.percentile(total, 95)) * 1.3)
    ax.set_title(f"Maliyet eğrisi: {row['item_id']} ({row['scenario']} senaryo)")
    ax.set_xlabel("Sipariş miktarı (adet)")
    ax.set_ylabel("Yıllık maliyet (USD)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


# =====================================================================
# 5) ÖZET
# =====================================================================
def print_summary(df):
    print("\nSenaryo bazında özet (ortanca değerler):")
    g = df.groupby("scenario")[["eoq", "cycle_days", "safety_stock", "rop"]].median().round(1)
    print(g.reindex(["dusuk", "orta", "yuksek"]))

    mid = df[df["scenario"] == "orta"]
    if len(mid):
        print("\n'orta' senaryo, ürün bazında:")
        cols = ["item_id", "abc_class", "eoq", "cycle_days", "safety_stock", "rop",
                "operational_tc"]
        print(mid[cols].to_string(index=False))

    weak = df[(df["std_daily_demand"] >= df["avg_daily_demand"])]["item_id"].unique()
    if len(weak):
        print("\nUYARI: Günlük talep std'si ortalamasından büyük olan ürünlerde normal "
              "dağılım varsayımı zayıf (Monte Carlo'da sınanmalı):")
        print(", ".join(sorted(weak)))


# =====================================================================
# 6) ANA AKIŞ
# =====================================================================
def main(cfg=CONFIG):
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    df = load_inputs(cfg["params_path"], cfg["scenarios_path"])
    print(f"{df['item_id'].nunique()} ürün x {df['scenario'].nunique()} senaryo = {len(df)} satır")

    df = add_eoq(df)
    df = add_safety_stock_rop(df, cfg["service_level"])
    print_summary(df)

    # Grafik
    item = cfg["plot_item"] or df["item_id"].iloc[0]
    sel = df[(df["item_id"] == item) & (df["scenario"] == cfg["plot_scenario"])]
    if len(sel):
        plot_cost_curve(sel.iloc[0], out / f"maliyet_egrisi_{item}_{cfg['plot_scenario']}.png")
        print(f"\nMaliyet eğrisi kaydedildi: {item} / {cfg['plot_scenario']}")
    else:
        print(f"\nUYARI: {item} / {cfg['plot_scenario']} bulunamadı, grafik çizilmedi.")

    keep = ["item_id", "abc_class", "scenario", "annual_demand", "avg_daily_demand",
            "std_daily_demand", "unit_cost", "ordering_cost", "holding_cost_per_unit_year",
            "lt_mean", "lt_std", "eoq", "orders_per_year", "cycle_days",
            "annual_ordering_cost", "annual_holding_cost", "operational_tc",
            "material_cost", "tic", "z", "safety_stock", "demand_during_lt", "rop",
            "s_S_ust_seviye"]
    df[keep].to_csv(out / "eoq_rop.csv", index=False)
    print(f"Sonuçlar '{out / 'eoq_rop.csv'}' dosyasına kaydedildi.")
    return df


if __name__ == "__main__":
    main()