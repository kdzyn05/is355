# Phân tích độ nhạy Câu hỏi 3: trung bình trên 100 kịch bản (seed 1-100)
import numpy as np, pandas as pd

SRC = open("03_q3_simulation.py", encoding="utf-8").read().split('print("Đang huấn')[0]

def load(old=None, new=None):
    ns = {}
    code = SRC
    if old:
        assert old in code, old
        code = code.replace(old, new)
    exec(code, ns)
    return ns

def run(label, ns, models):
    rows = []
    for name, make in models.items():
        res = [ns["run_simulation"](name, make(), *ns["generate_market_scenario"](s))[0] for s in range(1, 101)]
        rows.append({"Kich_ban": label, "Mo_hinh": name,
                     "MAE_U (%)": round(np.mean([r["MAE_U (%)"] for r in res]), 2),
                     "Gio_U_tren_95": round(np.mean([r["So_Gio_U_Tren_95 (h)"] for r in res]), 2)})
    return rows

def base_models(ns):
    return {"Aave": lambda: ns["irm_aave_kinked"], "PID": ns["PIDControllerIRM"], "RLS": ns["RLSAdaptiveIRM"]}

ns = load()
class Frozen(ns["RLSAdaptiveIRM"]):
    def update(self, u):
        pass

rows = run("Goc", ns, base_models(ns))
rows += run("Thanh phan", ns, {"RLS_khong_cap_nhat": Frozen,
                               "PID_bo_ki_kd": lambda: ns["PIDControllerIRM"](ki=0, kd=0)})
for label, old, new in [
    ("Nguoi vay kem co gian (0.06)", "bor_inelastic = 0.55", "bor_inelastic = 0.06"),
    ("Dong von yeu di 3 lan", "endog_sup_flow = sup_panic * 7.5",
     "sup_panic *= 1/3; bor_inelastic *= 1/3\n    endog_sup_flow = sup_panic * 7.5"),
    ("Khong hoang loan", "sup_panic = 0.35 if u > 0.90 else 1.0\n    bor_inelastic = 0.55",
     "sup_panic = 1.0\n    bor_inelastic = 1.0"),
]:
    v = load(old, new)
    rows += run(label, v, base_models(v))
out = pd.DataFrame(rows)
out.to_csv("results/q3_sensitivity.csv", index=False)
print(out.to_string(index=False))
