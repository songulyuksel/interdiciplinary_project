"""
Monte Carlo envanter politikası karşılaştırması (Adım B)
=========================================================
Üç politika, 20 ürün x 3 senaryo için aynı talep ve tedarik süresi yollarıyla karşılaştırılır:

  1) esik_3birim : Raf düzeyi eşik kuralı. Envanter pozisyonu eşiğin ALTINA düşünce
                   (varsayılan: 3 birimden az) EOQ kadar sipariş verilir.
  2) ROP         : (s,Q) politikası. Envanter pozisyonu <= ROP ise EOQ kadar sipariş.
  3) s_S         : (s,S) politikası. Envanter pozisyonu <= s (=ROP) ise S'ye (=ROP+EOQ)
                   tamamlayacak kadar sipariş.

Simülasyon (günlük adım, kayıp satış varsayımı):
  - Talep: M5'teki son 365 günlük GERÇEK günlük satış serisinden "blok bootstrap" ile örneklenir
    (7 günlük bloklar haftalık deseni korur). Aynı talep yolları üç politikada da kullanılır.
  - Tedarik süresi: her sipariş için senaryonun kesikli dağılımından çekilir.
  - Siparişler gün sonunda verilir, tedarik süresi kadar gün sonra rafa gelir.
  - Karşılanamayan talep kaybolur (bekleyen sipariş yok); kayıp satış başına stoksuzluk maliyeti işlenir.
  - Envanter pozisyonu = eldeki stok + yoldaki sipariş.
  - İlk 'warmup_days' gün maliyetlere ve göstergelere dahil edilmez (başlangıç etkisini azaltmak için).

Göstergeler: toplam maliyet (sipariş + elde tutma + stoksuzluk), hizmet düzeyi (fill rate),
stoksuzluk günü oranı, ortalama stok, yıllık sipariş sayısı.

Önemli notlar:
  - "esik_3birim" burada, projedeki raf uyarı kuralının bir sipariş tetikleyicisi olarak ve EOQ
    sipariş miktarıyla birlikte kullanılmış hâlidir. Bu bir TASARIM VARSAYIMIDIR; raporda belirtin.
  - Bootstrap, talebin geçmişteki dağılımının gelecekte de geçerli olduğunu varsayar.
  - Maliyet parametreleri (sipariş maliyeti, stoksuzluk çarpanı vb.) sentetiktir; sonuçlar
    düşük/orta/yüksek senaryolarla birlikte yorumlanmalıdır.

Girdi : data/sales_train_evaluation.csv, cikti/eoq_rop.csv, cikti/parametreler.csv,
        cikti/senaryo_tanimlari.csv
Çıktı : cikti/talep_serileri.csv, cikti/mc_sonuclar_detay.csv, cikti/mc_ozet.csv,
        cikti/mc_karsilastirma.png

Gereken kütüphaneler: pandas, numpy, matplotlib
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# =====================================================================
# CONFIG  -  değiştirilecek her şey burada
# =====================================================================
CONFIG = {
    "sales_path": BASE_DIR / "data" / "sales_train_evaluation.csv",
    "eoq_path": BASE_DIR / "cikti" / "eoq_rop.csv",
    "params_path": BASE_DIR / "cikti" / "parametreler.csv",
    "scenarios_path": BASE_DIR / "cikti" / "senaryo_tanimlari.csv",
    "output_dir": BASE_DIR / "cikti",

    "store_id": "CA_1",
    "window_days": 365,        # talep serisi için son kaç gün (ABC ile aynı)

    "n_reps": 500,             # tekrar sayısı (replikasyon)
    "horizon_days": 365,       # ölçülen simülasyon süresi
    "warmup_days": 30,         # ölçüme dahil edilmeyen ısınma süresi
    "block_length": 7,         # blok bootstrap uzunluğu (gün); 1 -> bağımsız örnekleme
    "shelf_threshold": 3,      # raf eşik kuralı: pozisyon < 3 ise sipariş
    "seed": 42,
}

POLICIES = ["esik_3birim", "ROP", "s_S"]


# =====================================================================
# 1) VERİ: talep serileri ve parametreler
# =====================================================================
def load_demand_series(sales_path, store_id, item_ids, window_days):
    """Seçilen ürünlerin son 'window_days' günlük satışlarını M5 dosyasından çıkarır."""
    header = pd.read_csv(sales_path, nrows=0).columns
    day_cols = sorted([c for c in header if c.startswith("d_")],
                      key=lambda c: int(c.split("_")[1]))[-window_days:]
    df = pd.read_csv(sales_path, usecols=["item_id", "store_id"] + day_cols)
    df = df[(df["store_id"] == store_id) & (df["item_id"].isin(item_ids))]

    missing = set(item_ids) - set(df["item_id"])
    if missing:
        raise ValueError(f"Satış dosyasında bulunamayan ürün(ler): {sorted(missing)}")
    df = df.set_index("item_id").drop(columns="store_id")
    return df.loc[list(item_ids)]


def load_parameters(cfg):
    """eoq_rop, parametreler ve senaryo tanımlarını tek tabloda birleştirir."""
    eoq = pd.read_csv(cfg["eoq_path"])[["item_id", "scenario", "eoq", "rop", "s_S_ust_seviye"]]
    par = pd.read_csv(cfg["params_path"])[[
        "item_id", "scenario", "abc_class", "annual_demand", "ordering_cost",
        "holding_cost_per_unit_year", "stockout_cost_per_unit", "initial_inventory"]]
    scen = pd.read_csv(cfg["scenarios_path"])[["scenario", "lt_values", "lt_probs"]]
    return par.merge(eoq, on=["item_id", "scenario"]).merge(scen, on="scenario")


def parse_list(text, cast):
    return [cast(x) for x in str(text).split(",")]


# =====================================================================
# 2) RASTGELE YOLLAR (talep ve tedarik süresi)
# =====================================================================
def make_demand_paths(series, n_reps, total_days, block_len, rng):
    """Gerçek günlük talep serisinden dairesel blok bootstrap ile talep yolları üretir."""
    n = len(series)
    n_blocks = int(np.ceil(total_days / block_len))
    starts = rng.integers(0, n, size=(n_reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]) % n
    idx = idx.reshape(n_reps, n_blocks * block_len)[:, :total_days]
    return series[idx].astype(float)


def make_lead_time_paths(lt_values, lt_probs, n_reps, total_days, rng):
    """Her gün verilecek olası bir sipariş için tedarik süresi çeker."""
    return rng.choice(lt_values, size=(n_reps, total_days), p=lt_probs)


# =====================================================================
# 3) SİMÜLASYON ÇEKİRDEĞİ
# =====================================================================
def simulate_policy(demand, lead_times, policy, init_stock, order_cost,
                    hold_cost_day, stockout_cost, warmup):
    """
    Tek politikayı tüm replikasyonlar için (vektörel) simüle eder.
    policy: {"kind": "fixed_Q", "s":..., "Q":...}  veya  {"kind": "order_up_to", "s":..., "S":...}
    """
    n_reps, total_days = demand.shape
    rows = np.arange(n_reps)

    on_hand = np.full(n_reps, float(init_stock))
    on_order = np.zeros(n_reps)
    pipeline = np.zeros((n_reps, total_days + int(lead_times.max()) + 2))

    demand_sum = np.zeros(n_reps)
    sold_sum = np.zeros(n_reps)
    lost_sum = np.zeros(n_reps)
    stock_sum = np.zeros(n_reps)
    n_orders = np.zeros(n_reps)
    stockout_days = np.zeros(n_reps)

    for t in range(total_days):
        # 1) Gelen siparişler
        arrived = pipeline[:, t]
        on_hand += arrived
        on_order -= arrived

        # 2) Talep ve satış (kayıp satış)
        d = demand[:, t]
        sold = np.minimum(d, on_hand)
        lost = d - sold
        on_hand -= sold

        # 3) Gün sonu sipariş kararı (envanter pozisyonu = eldeki + yoldaki)
        position = on_hand + on_order
        trigger = position <= policy["s"]
        if policy["kind"] == "fixed_Q":
            qty = np.where(trigger, policy["Q"], 0.0)
        else:
            qty = np.where(trigger, policy["S"] - position, 0.0)
        qty = np.maximum(qty, 0.0)

        pipeline[rows, t + lead_times[:, t]] += qty
        on_order += qty

        # 4) Ölçüm (ısınma sonrası)
        if t >= warmup:
            demand_sum += d
            sold_sum += sold
            lost_sum += lost
            stock_sum += on_hand
            n_orders += (qty > 0)
            stockout_days += (lost > 0)

    horizon = total_days - warmup
    ordering = n_orders * order_cost
    holding = stock_sum * hold_cost_day
    stockout = lost_sum * stockout_cost
    return {
        "ordering_cost": ordering,
        "holding_cost": holding,
        "stockout_cost": stockout,
        "total_cost": ordering + holding + stockout,
        "fill_rate": np.divide(sold_sum, demand_sum, out=np.ones(n_reps), where=demand_sum > 0),
        "stockout_day_share": stockout_days / horizon,
        "avg_inventory": stock_sum / horizon,
        "orders_per_year": n_orders * 365.0 / horizon,
    }


def policy_definitions(row, shelf_threshold):
    """Üç politikanın parametrelerini ürün/senaryo satırından üretir."""
    return {
        "esik_3birim": {"kind": "fixed_Q", "s": shelf_threshold - 1, "Q": float(row["eoq"])},
        "ROP": {"kind": "fixed_Q", "s": float(row["rop"]), "Q": float(row["eoq"])},
        "s_S": {"kind": "order_up_to", "s": float(row["rop"]), "S": float(row["s_S_ust_seviye"])},
    }


# =====================================================================
# 4) TÜM ÜRÜN x SENARYO DÖNGÜSÜ
# =====================================================================
def run_all(params, demand_df, cfg):
    total_days = cfg["warmup_days"] + cfg["horizon_days"]
    n_reps = cfg["n_reps"]
    items = list(demand_df.index)
    scen_names = list(params["scenario"].unique())

    results = []
    for _, row in params.iterrows():
        i = items.index(row["item_id"])
        j = scen_names.index(row["scenario"])
        # Aynı (ürün, senaryo) için tüm politikalar aynı rastgele yolları kullanır
        rng = np.random.default_rng([cfg["seed"], i, j])

        series = demand_df.loc[row["item_id"]].to_numpy()
        demand = make_demand_paths(series, n_reps, total_days, cfg["block_length"], rng)
        lt_vals = parse_list(row["lt_values"], int)
        lt_probs = parse_list(row["lt_probs"], float)
        lead_times = make_lead_time_paths(lt_vals, lt_probs, n_reps, total_days, rng)

        sims = {}
        for name, pol in policy_definitions(row, cfg["shelf_threshold"]).items():
            sims[name] = simulate_policy(
                demand, lead_times, pol, row["initial_inventory"], row["ordering_cost"],
                row["holding_cost_per_unit_year"] / 365.0, row["stockout_cost_per_unit"],
                cfg["warmup_days"])

        base_total = sims["ROP"]["total_cost"]
        for name, s in sims.items():
            tc = s["total_cost"]
            diff = tc - base_total                       # ROP'a göre eşleştirilmiş fark
            ci = 1.96 * diff.std(ddof=1) / np.sqrt(n_reps)
            results.append({
                "item_id": row["item_id"], "abc_class": row["abc_class"],
                "scenario": row["scenario"], "policy": name,
                "total_cost": tc.mean(),
                "total_cost_ci95": 1.96 * tc.std(ddof=1) / np.sqrt(n_reps),
                "ordering_cost": s["ordering_cost"].mean(),
                "holding_cost": s["holding_cost"].mean(),
                "stockout_cost": s["stockout_cost"].mean(),
                "fill_rate": s["fill_rate"].mean(),
                "stockout_day_share": s["stockout_day_share"].mean(),
                "avg_inventory": s["avg_inventory"].mean(),
                "orders_per_year": s["orders_per_year"].mean(),
                "demand_weight": row["annual_demand"],
                "diff_vs_ROP": diff.mean(),
                "diff_vs_ROP_ci95": ci,
                "diff_significant": bool(name != "ROP" and abs(diff.mean()) > ci),
            })
    return pd.DataFrame(results)


# =====================================================================
# 5) ÖZET VE GRAFİK
# =====================================================================
def summarize(detail):
    """Senaryo x politika bazında 20 ürünün toplamı / ortalaması."""
    d = detail.copy()
    d["fill_x_w"] = d["fill_rate"] * d["demand_weight"]
    g = d.groupby(["scenario", "policy"]).agg(
        toplam_maliyet=("total_cost", "sum"),
        siparis_maliyeti=("ordering_cost", "sum"),
        elde_tutma_maliyeti=("holding_cost", "sum"),
        stoksuzluk_maliyeti=("stockout_cost", "sum"),
        fill_x_w=("fill_x_w", "sum"),
        w=("demand_weight", "sum"),
        ort_stoksuzluk_gun_orani=("stockout_day_share", "mean"),
        ort_stok=("avg_inventory", "sum"),
        yillik_siparis=("orders_per_year", "mean"),
    )
    g["hizmet_duzeyi_agirlikli"] = g["fill_x_w"] / g["w"]
    g = g.drop(columns=["fill_x_w", "w"]).reset_index()

    # En düşük maliyetli politikayı bulan ürün sayısı
    best = (detail.loc[detail.groupby(["item_id", "scenario"])["total_cost"].idxmin()]
            .groupby(["scenario", "policy"]).size().rename("en_dusuk_maliyet_urun_sayisi"))
    g = g.merge(best.reset_index(), on=["scenario", "policy"], how="left")
    g["en_dusuk_maliyet_urun_sayisi"] = g["en_dusuk_maliyet_urun_sayisi"].fillna(0).astype(int)

    order = {"dusuk": 0, "orta": 1, "yuksek": 2}
    pol_order = {p: k for k, p in enumerate(POLICIES)}
    g = g.sort_values(by=["scenario", "policy"],
                      key=lambda s: s.map(order) if s.name == "scenario" else s.map(pol_order))
    return g.round(3)


def plot_comparison(summary, save_path):
    scen = [s for s in ["dusuk", "orta", "yuksek"] if s in summary["scenario"].unique()]
    colors = {"esik_3birim": "#EA4335", "ROP": "#1A73E8", "s_S": "#34A853"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    width = 0.25
    x = np.arange(len(scen))
    for k, pol in enumerate(POLICIES):
        sub = summary[summary["policy"] == pol].set_index("scenario").reindex(scen)
        axes[0].bar(x + (k - 1) * width, sub["toplam_maliyet"], width, label=pol, color=colors[pol])
        axes[1].bar(x + (k - 1) * width, sub["hizmet_duzeyi_agirlikli"] * 100, width,
                    label=pol, color=colors[pol])
    for ax, title, ylab in [(axes[0], "Toplam maliyet (20 ürün toplamı)", "USD / yıl"),
                            (axes[1], "Hizmet düzeyi (talep ağırlıklı)", "%")]:
        ax.set_xticks(x)
        ax.set_xticklabels(scen)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.set_xlabel("Senaryo")
        ax.grid(True, axis="y", alpha=0.3)
    axes[1].set_ylim(0, 105)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


# =====================================================================
# 6) ANA AKIŞ
# =====================================================================
def main(cfg=CONFIG):
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    params = load_parameters(cfg)
    items = list(params["item_id"].unique())
    print(f"{len(items)} ürün, {params['scenario'].nunique()} senaryo, "
          f"{cfg['n_reps']} tekrar, {cfg['horizon_days']} gün (+{cfg['warmup_days']} ısınma)")

    demand_df = load_demand_series(cfg["sales_path"], cfg["store_id"], items, cfg["window_days"])
    demand_df.to_csv(out / "talep_serileri.csv")
    print(f"Talep serileri çıkarıldı: {demand_df.shape[0]} ürün x {demand_df.shape[1]} gün")

    print("Simülasyon çalışıyor...")
    detail = run_all(params, demand_df, cfg)
    summary = summarize(detail)

    detail.round(4).to_csv(out / "mc_sonuclar_detay.csv", index=False)
    summary.to_csv(out / "mc_ozet.csv", index=False)
    plot_comparison(summary, out / "mc_karsilastirma.png")

    pd.set_option("display.width", 200)
    print("\nÖZET (senaryo x politika, 20 ürün):")
    print(summary.to_string(index=False))

    sig = detail[(detail["policy"] == "s_S")]
    n_sig = int(sig["diff_significant"].sum())
    print(f"\ns_S ile ROP arasında istatistiksel olarak anlamlı toplam maliyet farkı olan "
          f"ürün x senaryo sayısı: {n_sig} / {len(sig)}")
    print(f"\nÇıktılar '{out}' klasörüne kaydedildi.")
    return detail, summary


if __name__ == "__main__":
    main()