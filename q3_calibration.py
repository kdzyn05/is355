# Quy đổi hệ số Q2 (%/ngày trên mỗi điểm % APY) sang K_BOR, K_SUP của mô phỏng Q3 (M$/giờ)
import pandas as pd, statsmodels.api as sm
from linearmodels.panel import PanelOLS

src = open("02_q2_econometrics.py", encoding="utf-8").read().split("# 2. THỐNG KÊ")[0]
ns = {}; exec(src, ns); df = ns["df"]

def coef(data, y, cols, key):
    d = data.dropna(subset=cols + [y]).set_index(["entity", "timestamp"])
    m = PanelOLS(d[y], sm.add_constant(d[cols]), entity_effects=True, drop_absorbed=True).fit(cov_type="robust")
    return m.params[key], m.pvalues[key]

usdc = df[df.asset == "USDC"]
b, pb = coef(df, "net_borrow_flow", ["borrow_apy_l1", "d_borrow_apy_l1", "is_stress", "borrow_x_stress"], "borrow_apy_l1")
s, ps = coef(usdc, "net_supply_flow", ["supply_apy_l1", "is_stress", "supply_x_stress"], "supply_apy_l1")
# Mô phỏng: k*0.01 M$/giờ cho 1 điểm % APY; dư nợ ~80, cung ~100 -> %/ngày = k*0.3 và k*0.24
print(f"Borrow (gộp):  {b:+.4f} (p={pb:.4f}) -> K_BOR = {abs(b)/0.3:.2f}  (đang dùng 6.5)")
print(f"Supply (USDC): {s:+.4f} (p={ps:.4f}) -> K_SUP = {s/0.24:.2f}  (đang dùng 7.5)")
