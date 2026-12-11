import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests
from linearmodels.panel import PanelOLS

os.makedirs("results", exist_ok=True)
df = pd.read_csv("data/lending_panel_processed.csv", parse_dates=["timestamp"])
df = df.sort_values(["protocol", "asset", "timestamp"]).reset_index(drop=True)

# ==============================================================================
# 1. XÂY DỰNG ĐỦ 8 OUTCOMES & CÁC BIẾN KIỂM ĐỊNH 6 GIẢ THUYẾT
# ==============================================================================
df["entity"] = df["protocol"] + "_" + df["asset"]

# Tính các dòng vốn ngày (USD) và tỷ lệ tăng trưởng ròng (%)
df["delta_supply"] = df.groupby("entity")["totalSupplyUsd"].diff()
df["delta_borrow"] = df.groupby("entity")["totalBorrowUsd"].diff()

df["deposit_inflow"] = df["delta_supply"].clip(lower=0)
df["withdrawal_outflow"] = (-df["delta_supply"]).clip(lower=0)
df["borrow_volume"] = df["delta_borrow"].clip(lower=0)
df["repayment_volume"] = (-df["delta_borrow"]).clip(lower=0)

df["net_supply_flow"] = (df["delta_supply"] / df.groupby("entity")["totalSupplyUsd"].shift(1)) * 100
df["net_borrow_flow"] = (df["delta_borrow"] / df.groupby("entity")["totalBorrowUsd"].shift(1)) * 100

# Lọc ngoại lai cực đoan (winsorize 1% - 99%) để hồi quy không bị nhiễu bởi ngày khởi tạo pool
for col in ["net_supply_flow", "net_borrow_flow"]:
    lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
    df[col] = df[col].clip(lo, hi)

# Thay đổi lãi suất (lag 1 ngày để tránh nội sinh đồng thời)
df["d_borrow_apy_l1"] = df.groupby("entity")["apyBaseBorrow"].diff().shift(1)
df["d_supply_apy_l1"] = df.groupby("entity")["apyBase"].diff().shift(1)
df["supply_apy_l1"] = df.groupby("entity")["apyBase"].shift(1)
df["borrow_apy_l1"] = df.groupby("entity")["apyBaseBorrow"].shift(1)
df["reward_apy_l1"] = df.groupby("entity")["apyReward"].shift(1)

# Biến giả kiểm định các giả thuyết
df["is_stablecoin"] = (df["asset"] == "USDC").astype(int)
df["is_stress"] = (df["utilization"] > 0.90).astype(int)
df["is_above_kink"] = (df["utilization"] > 0.80).astype(int)

# Proxy Whale vs Retail trên dữ liệu panel: Top 15% ngày có quy mô dịch chuyển vốn lớn nhất (Whale-dominated)
q85_sup = df.groupby("entity")["delta_supply"].transform(lambda s: s.abs().quantile(0.85))
df["is_whale_flow"] = (df["delta_supply"].abs() >= q85_sup).astype(int)

# Cross-protocol spread: chênh lệch Supply APY so với trung bình các giao thức khác cùng tài sản & cùng ngày
mean_asset_apy = df.groupby(["asset", "timestamp"])["apyBase"].transform("mean")
df["apy_spread_vs_peers"] = df["apyBase"] - mean_asset_apy
df["apy_spread_l1"] = df.groupby("entity")["apy_spread_vs_peers"].shift(1)

# Biến tương tác cho các giả thuyết
df["supply_x_stable"] = df["supply_apy_l1"] * df["is_stablecoin"]
df["supply_x_stress"] = df["supply_apy_l1"] * df["is_stress"]
df["borrow_x_stress"] = df["borrow_apy_l1"] * df["is_stress"]

# ==============================================================================
# 2. THỐNG KÊ 8 OUTCOMES & THỜI GIAN PHẢN ỨNG SAU KHI VƯỢT KINK (U > 80%)
# ==============================================================================
lag_records = []
for ent, g in df.groupby("entity"):
    g = g.reset_index(drop=True)
    # Tìm các đợt bắt đầu vượt kink (từ <= 0.80 lên > 0.80)
    cross_idx = g.index[(g["utilization"] > 0.80) & (g["utilization"].shift(1) <= 0.80)].tolist()
    recovery_days = []
    for idx in cross_idx:
        future = g.loc[idx + 1:, "utilization"]
        below = future[future <= 0.80]
        if not below.empty:
            recovery_days.append(below.index[0] - idx)
    lag_records.append({
        "Market": ent,
        "Avg_Deposit_Inflow_M": round(g["deposit_inflow"].mean() / 1e6, 2),
        "Avg_Withdrawal_Outflow_M": round(g["withdrawal_outflow"].mean() / 1e6, 2),
        "Avg_Borrow_Vol_M": round(g["borrow_volume"].mean() / 1e6, 2),
        "Avg_Repay_Vol_M": round(g["repayment_volume"].mean() / 1e6, 2),
        "So_Lan_Vuot_Kink": len(cross_idx),
        "Avg_Days_To_Recover_Kink": round(np.mean(recovery_days), 2) if recovery_days else np.nan
    })

outcomes_df = pd.DataFrame(lag_records)
outcomes_df.to_csv("results/q2_outcomes_and_kink_lag.csv", index=False)
print("\n=== BẢNG 1 (Q2): TỔNG HỢP 8 OUTCOMES & THỜI GIAN PHẢN ỨNG SAU KINK ===")
print(outcomes_df.to_string(index=False))

# ==============================================================================
# 3. PHƯƠNG PHÁP 1: PANEL REGRESSION VỚI PROTOCOL-ASSET FIXED EFFECTS
# ==============================================================================
reg_df = df.dropna(subset=[
    "net_borrow_flow", "net_supply_flow", "borrow_apy_l1", "supply_apy_l1",
    "reward_apy_l1", "apy_spread_l1", "d_borrow_apy_l1", "d_supply_apy_l1"
]).set_index(["entity", "timestamp"])

# 3a. Hồi quy Net Borrow Flow (Kiểm định độ co giãn vay & stress regime)
exog_b = sm.add_constant(reg_df[["borrow_apy_l1", "d_borrow_apy_l1", "is_stress", "borrow_x_stress"]])
mod_borrow = PanelOLS(reg_df["net_borrow_flow"], exog_b, entity_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)

# 3b. Hồi quy Net Supply Flow (Kiểm định stablecoin, liquidity mining, stress, cross-protocol migration)
exog_s = sm.add_constant(reg_df[[
    "supply_apy_l1", "reward_apy_l1", "supply_x_stable",
    "is_stress", "supply_x_stress", "apy_spread_l1"
]])
mod_supply = PanelOLS(reg_df["net_supply_flow"], exog_s, entity_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)

# 3c. Tách Whale-dominated vs Retail-dominated (Độ co giãn Supply APY khác nhau)
whale_df = reg_df[reg_df["is_whale_flow"] == 1]
retail_df = reg_df[reg_df["is_whale_flow"] == 0]
mod_whale = PanelOLS(whale_df["net_supply_flow"], sm.add_constant(whale_df[["supply_apy_l1", "apy_spread_l1"]]), entity_effects=True, drop_absorbed=True).fit()
mod_retail = PanelOLS(retail_df["net_supply_flow"], sm.add_constant(retail_df[["supply_apy_l1", "apy_spread_l1"]]), entity_effects=True, drop_absorbed=True).fit()

panel_summary = pd.DataFrame([
    {"Model": "Borrow Flow (FE)", "Variable": k, "Coef": round(mod_borrow.params[k], 4), "P_Value": round(mod_borrow.pvalues[k], 4)}
    for k in mod_borrow.params.index if k != "const"
] + [
    {"Model": "Supply Flow (FE)", "Variable": k, "Coef": round(mod_supply.params[k], 4), "P_Value": round(mod_supply.pvalues[k], 4)}
    for k in mod_supply.params.index if k != "const"
] + [
    {"Model": "Whale Supply (FE)", "Variable": "supply_apy_l1", "Coef": round(mod_whale.params["supply_apy_l1"], 4), "P_Value": round(mod_whale.pvalues["supply_apy_l1"], 4)},
    {"Model": "Retail Supply (FE)", "Variable": "supply_apy_l1", "Coef": round(mod_retail.params["supply_apy_l1"], 4), "P_Value": round(mod_retail.pvalues["supply_apy_l1"], 4)},
])
panel_summary.to_csv("results/q2_panel_fe_results.csv", index=False)
print("\n=== BẢNG 2 (Q2): KẾT QUẢ PANEL REGRESSION (FIXED EFFECTS) ===")
print(panel_summary.to_string(index=False))

# Kiểm định độ dai dẳng của chênh lệch lãi suất giữa Aave & Compound USDC (Giả thuyết 4)
piv_usdc = df[df["asset"] == "USDC"].pivot(index="timestamp", columns="protocol", values="apyBaseBorrow").dropna()
if "Aave V3" in piv_usdc.columns and "Compound V3" in piv_usdc.columns:
    spread_ac = (piv_usdc["Aave V3"] - piv_usdc["Compound V3"]).dropna()
    ar1 = sm.OLS(spread_ac.iloc[1:].values, sm.add_constant(spread_ac.iloc[:-1].values)).fit()
    phi = ar1.params[1]
    half_life = -np.log(2) / np.log(abs(phi)) if 0 < abs(phi) < 1 else np.nan
    print(f"\n[Giả thuyết 4 - Cross-Protocol Spread Aave vs Compound USDC]: AR(1) phi = {phi:.3f}, Half-life = {half_life:.2f} ngày")

# ==============================================================================
# 4. PHƯƠNG PHÁP 2: VAR & GRANGER CAUSALITY (TRÊN AAVE V3 USDC)
# ==============================================================================
aave_usdc = df[df["entity"] == "Aave V3_USDC"].copy().dropna(subset=["net_supply_flow", "net_borrow_flow"])
var_data = pd.DataFrame({
    "d_borrow_apy": aave_usdc["apyBaseBorrow"].diff(),
    "d_supply_apy": aave_usdc["apyBase"].diff(),
    "net_borrow_flow": aave_usdc["net_borrow_flow"],
    "net_supply_flow": aave_usdc["net_supply_flow"]
}).dropna()

granger_rows = []
pairs = [
    ("d_borrow_apy", "net_borrow_flow"),
    ("d_supply_apy", "net_supply_flow"),
    ("net_borrow_flow", "d_borrow_apy"),
    ("net_supply_flow", "d_supply_apy")
]
for cause, effect in pairs:
    gc = grangercausalitytests(var_data[[effect, cause]], maxlag=3)
    pvals = [gc[lag][0]["ssr_ftest"][1] for lag in [1, 2, 3]]
    granger_rows.append({
        "Cause": cause,
        "Effect": effect,
        "Lag1_Pval": round(pvals[0], 4),
        "Lag2_Pval": round(pvals[1], 4),
        "Lag3_Pval": round(pvals[2], 4),
        "Significant_5pct": "Có" if min(pvals) < 0.05 else "Không"
    })
granger_df = pd.DataFrame(granger_rows)
granger_df.to_csv("results/q2_granger_causality.csv", index=False)
print("\n=== BẢNG 3 (Q2): KIỂM ĐỊNH GRANGER CAUSALITY (AAVE V3 USDC) ===")
print(granger_df.to_string(index=False))

# Fit VAR(3) và vẽ Impulse Response Function (IRF)
var_model = VAR(var_data).fit(3)
irf = var_model.irf(10)
fig = irf.plot(impulse="d_supply_apy", response="net_supply_flow", figsize=(7.5, 4.5))
fig.suptitle("VAR IRF: Tác động cú sốc Supply APY tới Net Supply Flow (Aave USDC)", fontsize=10, y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("results/q2_var_irf.png", dpi=200, bbox_inches="tight")
plt.close()

# ==============================================================================
# 5. PHƯƠNG PHÁP 3 & 4: EVENT STUDY & DIFFERENCE-IN-DIFFERENCES (DiD)
# ==============================================================================
# Chọn sự kiện cú sốc/thay đổi IRM lớn nhất trên Aave V3 USDC (ngày có nhảy vọt Borrow APY mạnh nhất)
event_date = aave_usdc.loc[aave_usdc["apyBaseBorrow"].idxmax(), "timestamp"]
print(f"\n[Event Study & DiD] Mốc sự kiện biến động mạnh trên Aave V3 USDC: {event_date.date()}")

# Event Study trong cửa sổ [-10, +10] ngày
ev_win = aave_usdc[
    (aave_usdc["timestamp"] >= event_date - pd.Timedelta(days=10)) &
    (aave_usdc["timestamp"] <= event_date + pd.Timedelta(days=10))
].copy()
ev_win["event_day"] = (ev_win["timestamp"] - event_date).dt.days

fig, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.bar(ev_win["event_day"] - 0.2, ev_win["net_supply_flow"], width=0.4, label="Net Supply Flow (%)", alpha=0.8)
ax1.bar(ev_win["event_day"] + 0.2, ev_win["net_borrow_flow"], width=0.4, label="Net Borrow Flow (%)", alpha=0.8)
ax1.axvline(0, color="red", linestyle="--", label=f"Event Day ({event_date.date()})")
ax1.set_xlabel("Số ngày tương đối so với sự kiện (Event Day)")
ax1.set_ylabel("Dòng vốn ròng (% / ngày)")
ax1.legend(loc="upper left")
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(ev_win["event_day"], ev_win["apyBaseBorrow"], color="black", marker="o", linewidth=2, label="Borrow APY (%)")
ax2.set_ylabel("Borrow APY (%)")
ax2.legend(loc="upper right")
plt.title("Event Study quanh thời điểm lãi suất vượt Kink đột biến (Aave V3 USDC)")
plt.tight_layout()
plt.savefig("results/q2_event_study.png", dpi=200)
plt.close()

# Difference-in-Differences (DiD): Treated = Aave V3 USDC vs Control = Compound V3 USDC trong cửa sổ [-30, +30] ngày
did_df = df[
    (df["entity"].isin(["Aave V3_USDC", "Compound V3_USDC"])) &
    (df["timestamp"] >= event_date - pd.Timedelta(days=30)) &
    (df["timestamp"] <= event_date + pd.Timedelta(days=30))
].copy()

did_df["treated"] = (did_df["entity"] == "Aave V3_USDC").astype(int)
did_df["post"] = (did_df["timestamp"] >= event_date).astype(int)
did_df["did_interaction"] = did_df["treated"] * did_df["post"]

did_res_sup = smf.ols("net_supply_flow ~ treated + post + did_interaction", data=did_df).fit()
did_res_u = smf.ols("utilization ~ treated + post + did_interaction", data=did_df).fit()

did_table = pd.DataFrame([
    {
        "Dependent_Var": "Net Supply Flow (%)",
        "DiD_Coef (treated*post)": round(did_res_sup.params["did_interaction"], 4),
        "P_Value": round(did_res_sup.pvalues["did_interaction"], 4),
        "R_Squared": round(did_res_sup.rsquared, 4)
    },
    {
        "Dependent_Var": "Utilization Rate",
        "DiD_Coef (treated*post)": round(did_res_u.params["did_interaction"], 4),
        "P_Value": round(did_res_u.pvalues["did_interaction"], 4),
        "R_Squared": round(did_res_u.rsquared, 4)
    }
])
did_table.to_csv("results/q2_did_results.csv", index=False)
print("\n=== BẢNG 4 (Q2): KẾT QUẢ DIFFERENCE-IN-DIFFERENCES (AAVE USDC vs COMPOUND USDC) ===")
print(did_table.to_string(index=False))
print("\nHoàn tất Câu hỏi 2! Đã xuất đủ 4 bảng CSV và 2 biểu đồ PNG vào thư mục results/.")