# Phân tích độ nhạy Câu hỏi 3 (trung bình 100 kịch bản, seed 1-100)
import numpy as np, pandas as pd

SRC = open("03_q3_simulation.py", encoding="utf-8").read().split('print("Đang huấn')[0]

def load(old=None, new=None, **const):
    ns = {}
    code = SRC
    if old:
        assert old in code, old
        code = code.replace(old, new)
    exec(code, ns)
    ns.update(const)
    return ns

# Huấn luyện Q-learning một lần trên môi trường gốc
base = load()
agent = base["RiskAwareRLIRM"](); agent.train()

def models(ns):
    def rl():
        agent.reset_eval(); return agent
    return {"Aave": lambda: ns["irm_aave_kinked"],
            "Compound": lambda: ns["irm_compound_jump"],
            "Morpho": ns["MorphoAdaptiveCurveIRM"],
            "PID": ns["PIDControllerIRM"],
            "RLS": ns["RLSAdaptiveIRM"],
            "QLearning": rl}

def capped(fn, step=0.06):
    """Áp cùng giới hạn thay đổi lãi mỗi giờ cho đường cong tĩnh."""
    def make():
        prev = [0.06]
        def c(u):
            prev[0] = float(np.clip(fn(u), prev[0] - step, prev[0] + step))
            return prev[0]
        return c
    return make

KEYS = {"MAE_U (%)": "MAE_U (%)", "Gio_U_tren_95": "So_Gio_U_Tren_95 (h)",
        "Thieu_hut_rut_von (M$)": "Withdrawal_Shortage (M$)",
        "Buoc_nhay_max (%)": "Max_Rate_Jump (%)", "Doanh_thu (k$)": "Protocol_Revenue (k$)"}

def run(label, ns, ms):
    out = []
    for name, make in ms.items():
        res = [ns["run_simulation"](name, make(), *ns["generate_market_scenario"](s))[0] for s in range(1, 101)]
        out.append({"Kich_ban": label, "Mo_hinh": name,
                    **{k: round(float(np.mean([r[v] for r in res])), 2) for k, v in KEYS.items()}})
    return out

rows = run("Goc", base, models(base))

class Frozen(base["RLSAdaptiveIRM"]):
    def update(self, u):
        pass
rows += run("Thanh phan", base, {"RLS_khong_cap_nhat": Frozen,
                                 "PID_bo_ki_kd": lambda: base["PIDControllerIRM"](ki=0, kd=0)})
rows += run("Cung gioi han 6%/gio", base, {"Aave_cap6": capped(base["irm_aave_kinked"]),
                                           "Compound_cap6": capped(base["irm_compound_jump"])})

# Độ co giãn quy đổi từ Q2: borrow -0.1512 %/ngày và supply (USDC) +0.0994 %/ngày cho mỗi 1 điểm % APY
ns = load(K_BOR=0.50, K_SUP=0.41)
rows += run("Do co gian theo Q2", ns, models(ns))
for mult in (0.5, 0.2):
    ns = load(K_BOR=6.5 * mult, K_SUP=7.5 * mult)
    rows += run(f"Do co gian x{mult}", ns, models(ns))
ns = load("bor_inelastic = 0.55", "bor_inelastic = 0.06")
rows += run("Nguoi vay kem co gian khi U>90", ns, models(ns))
ns = load("sup_panic = 0.35 if u > 0.90 else 1.0\n    bor_inelastic = 0.55",
          "sup_panic = 1.0\n    bor_inelastic = 1.0")
rows += run("Khong hoang loan", ns, models(ns))

out = pd.DataFrame(rows)
out.to_csv("results/q3_sensitivity.csv", index=False)
print(out.to_string(index=False))
