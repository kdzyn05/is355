import os
import json
import subprocess
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

DATA_PATH = "data/lending_panel_clean.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def fetch_json(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception:
        res = subprocess.run(
            ["curl.exe", "-sL", "--max-time", "30", url],
            capture_output=True, text=True, encoding="utf-8"
        )
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout)
        raise RuntimeError("Không kết nối được yields.llama.fi. Bật 1.1.1.1 hoặc tải qua Colab.")


if os.path.exists(DATA_PATH):
    print(f"Đang đọc dữ liệu từ {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
else:
    print("Đang lọc các Lending Pools có hoạt động vay thật (totalBorrowUsd > 500k)...")
    pools = fetch_json("https://yields.llama.fi/poolsBorrow")["data"]
    df_p = pd.DataFrame(pools)

    for c in ["totalSupplyUsd", "totalBorrowUsd", "apyBaseBorrow"]:
        df_p[c] = pd.to_numeric(df_p.get(c, 0), errors="coerce").fillna(0.0)

    mask_proj = df_p["project"].str.contains("aave-v3|compound-v3|morpho", case=False, na=False)
    mask_sym = df_p["symbol"].isin(["USDC", "WETH"])
    # Lọc cứng các pool thực sự có cho vay (tránh lấy nhầm pool chỉ thế chấp)
    filtered = df_p[
        (df_p["chain"] == "Ethereum") &
        mask_proj &
        mask_sym &
        (df_p["totalBorrowUsd"] > 500_000) &
        (df_p["apyBaseBorrow"] > 0)
    ].copy()

    def norm_proto(p):
        p = str(p).lower()
        if "aave" in p:
            return "Aave V3"
        if "compound" in p:
            return "Compound V3"
        return "Morpho"

    filtered["protocol_clean"] = filtered["project"].apply(norm_proto)
    filtered = filtered.sort_values("totalBorrowUsd", ascending=False)

    panel = []
    # Với mỗi cặp (protocol, asset), kiểm tra top 6 pool có nợ vay lớn nhất và chọn pool có lịch sử DÀI NHẤT
    for (proto, asset), group in filtered.groupby(["protocol_clean", "symbol"]):
        best_df = None
        best_len = 0
        for _, r in group.head(6).iterrows():
            url = f"https://yields.llama.fi/chartLendBorrow/{r['pool']}"
            try:
                res = fetch_json(url)
                if res.get("status") == "success" and res.get("data"):
                    cand = pd.DataFrame(res["data"])
                    if len(cand) > best_len:
                        best_len = len(cand)
                        cand["protocol"] = proto
                        cand["chain"] = r["chain"]
                        cand["asset"] = asset
                        cand["pool_id"] = r["pool"]
                        best_df = cand
            except Exception:
                continue
        if best_df is not None:
            print(f"  -> Đã chọn {proto} - {asset}: {best_len} ngày lịch sử")
            panel.append(best_df)

    df = pd.concat(panel, ignore_index=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Đã lưu {len(df)} dòng dữ liệu sạch vào {DATA_PATH}")

# Làm sạch và chuẩn hóa theo từng ngày (tránh trùng timestamp)
df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.floor("D")
for col in ["totalSupplyUsd", "totalBorrowUsd", "apyBase", "apyReward", "apyBaseBorrow", "apyRewardBorrow"]:
    if col not in df.columns:
        df[col] = 0.0
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

df = df.groupby(["protocol", "chain", "asset", "timestamp"], as_index=False).mean(numeric_only=True)
df = df[df["totalSupplyUsd"] > 0].copy()
df["utilization"] = (df["totalBorrowUsd"] / df["totalSupplyUsd"]).clip(0, 1.0)
df["available_liquidity"] = (df["totalSupplyUsd"] - df["totalBorrowUsd"]).clip(lower=0)

# Morpho Blue có phí giao thức 0%, nếu DeFiLlama bỏ trống apyBase thì tính đúng bằng Borrow APY * Utilization
morpho_zero = (df["protocol"] == "Morpho") & (df["apyBase"] == 0) & (df["apyBaseBorrow"] > 0)
df.loc[morpho_zero, "apyBase"] = df.loc[morpho_zero, "apyBaseBorrow"] * df.loc[morpho_zero, "utilization"]

df = df.sort_values(["protocol", "asset", "timestamp"]).reset_index(drop=True)
df.to_csv("data/lending_panel_processed.csv", index=False)

# Xuất bảng Câu hỏi 1
u_star = 0.80
rows = []
for (proto, asset), g in df.groupby(["protocol", "asset"]):
    u = g["utilization"]
    br = g["apyBaseBorrow"]
    sr = g["apyBase"]
    rows.append({
        "Protocol": proto,
        "Asset": asset,
        "So_Quan_Sat": len(g),
        "Util_Mean (%)": round(u.mean() * 100, 2),
        "MAE_vs_U80 (%)": round((u - u_star).abs().mean() * 100, 2),
        "RMSE_vs_U80 (%)": round(np.sqrt(((u - u_star) ** 2).mean()) * 100, 2),
        "Ty_Le_U_Tren_95 (%)": round((u > 0.95).mean() * 100, 2),
        "Borrow_APY_Mean (%)": round(br.mean(), 2),
        "Borrow_APY_Vol (%)": round(br.std(), 2),
        "Borrow_APY_Max (%)": round(br.max(), 2),
        "Max_Rate_Jump (%)": round(br.diff().abs().max(), 2),
        "Supply_APY_Mean (%)": round(sr.mean(), 2),
        "Avg_Avail_Liquidity_M_USD": round(g["available_liquidity"].mean() / 1e6, 2),
    })

q1_summary = pd.DataFrame(rows)
q1_summary.to_csv("results/q1_empirical_summary.csv", index=False)
print("\n=== BẢNG TỔNG HỢP THỰC NGHIỆM CÂU HỎI 1 (ĐÃ LÀM SẠCH) ===")
print(q1_summary.to_string(index=False))

# Vẽ lại biểu đồ USDC với đầy đủ lịch sử của cả 3 giao thức
usdc = df[df["asset"] == "USDC"]
if not usdc.empty:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for proto, g in usdc.groupby("protocol"):
        axes[0].plot(g["timestamp"], g["utilization"] * 100, label=proto, alpha=0.85)
        axes[1].plot(g["timestamp"], g["apyBaseBorrow"], label=proto, alpha=0.85)
    axes[0].axhline(80, color="red", linestyle=":", label="U* = 80%")
    axes[0].axhline(95, color="black", linestyle="--", label="Ngưỡng rủi ro 95%")
    axes[0].set_ylabel("Utilization (%)")
    axes[0].set_title("So sánh thực nghiệm USDC: Aave V3 vs Compound V3 vs Morpho")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("Borrow APY (%)")
    axes[1].set_xlabel("Thời gian")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/q1_usdc_comparison.png", dpi=200)
    plt.close()