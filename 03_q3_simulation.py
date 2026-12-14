import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

# ==============================================================================
# 1. MÔI TRƯỜNG STRESS MARKET GIẢ LẬP (hệ số hành vi là GIẢ ĐỊNH, xem q3_sensitivity.py)
# ==============================================================================
T_HOURS = 720
U_STAR = 0.80
TARGET_LOW, TARGET_HIGH = 0.75, 0.85
RESERVE_FACTOR = 0.10
DT_YEAR = 1.0 / 8760.0
K_SUP, K_BOR = 7.5, 6.5   # độ nhạy cung / cầu theo lãi suất (giả định)
N_TEST = 100              # số kịch bản kiểm thử (seed 1..100)


def generate_market_scenario(seed=42, T=T_HOURS, jitter=False):
    rng = np.random.default_rng(seed)
    sup_shock = rng.normal(0.0, 0.22, size=T)
    bor_shock = rng.normal(0.0, 0.20, size=T)

    # jitter=True (chỉ dùng khi huấn luyện): dời ngẫu nhiên thời điểm sốc để agent không học thuộc lịch sốc
    d1, d2, d3 = (rng.integers(-60, 61, size=3) if jitter else (0, 0, 0))

    # Mặt bằng lãi suất cân bằng bên ngoài (regime shift 6% -> 14%)
    r_bor_eq = np.full(T, 0.06)
    r_bor_eq[300 + d3:580 + d3] = 0.14

    # Cú sốc 1: Bank Run
    sup_shock[120 + d1:150 + d1] -= 2.15
    bor_shock[120 + d1:150 + d1] += 0.25

    # Cú sốc 2: Borrow Surge
    bor_shock[420 + d2:450 + d2] += 2.25
    sup_shock[420 + d2:450 + d2] -= 0.75
    return sup_shock, bor_shock, r_bor_eq


def market_step(supply, borrow, r_borrow, sup_shock_t, bor_shock_t, r_bor_eq_t):
    """Cập nhật Pool sau 1 giờ với đặc trưng Q2: Supplier chậm trong stress & Borrower kém co giãn."""
    u = borrow / max(supply, 1e-6)
    r_supply = r_borrow * u * (1.0 - RESERVE_FACTOR)
    r_sup_eq_t = r_bor_eq_t * U_STAR * (1.0 - RESERVE_FACTOR)

    # Phản ánh phát hiện Q2: khi U > 90%, supplier dè chừng rút vốn & borrower đòn bẩy kém nhạy lãi suất
    sup_panic = 0.35 if u > 0.90 else 1.0
    bor_inelastic = 0.55 if u > 0.90 else 1.0

    endog_sup_flow = sup_panic * K_SUP * (r_supply - r_sup_eq_t)
    endog_bor_flow = bor_inelastic * (-K_BOR) * (r_borrow - r_bor_eq_t)

    desired_d_supply = endog_sup_flow + sup_shock_t
    desired_d_borrow = endog_bor_flow + bor_shock_t

    avail_liq = max(0.0, supply - borrow)
    withdrawal_shortage = 0.0

    if desired_d_supply < 0 and abs(desired_d_supply) > avail_liq:
        withdrawal_shortage = abs(desired_d_supply) - avail_liq
        actual_d_supply = -avail_liq
    else:
        actual_d_supply = desired_d_supply

    new_supply = max(25.0, supply + actual_d_supply)
    max_new_borrow = 0.995 * new_supply
    new_borrow = float(np.clip(borrow + desired_d_borrow, 5.0, max_new_borrow))

    borrow_interest = borrow * r_borrow * DT_YEAR
    protocol_rev = borrow_interest * RESERVE_FACTOR
    return new_supply, new_borrow, r_supply, withdrawal_shortage, protocol_rev


# ==============================================================================
# 2. 4 MÔ HÌNH ĐỐI CHỨNG (BASELINES) + 3 MÔ HÌNH THÍCH NGHI (PID, RLS, RL)
# ==============================================================================
def irm_aave_kinked(u):
    if u <= U_STAR:
        return 0.02 + (u / U_STAR) * 0.04
    return 0.06 + ((u - U_STAR) / (1.0 - U_STAR)) * 0.65


def irm_compound_jump(u):
    if u <= U_STAR:
        return 0.015 + (u / U_STAR) * 0.045
    return 0.06 + ((u - U_STAR) / (1.0 - U_STAR)) * 0.45


def irm_fixed_optimal(u):
    if u <= U_STAR:
        return 0.02 + (u / U_STAR) * 0.04
    return 0.06 + ((u - U_STAR) / (1.0 - U_STAR)) * 0.30


class MorphoAdaptiveCurveIRM:
    """AdaptiveCurveIRM theo tài liệu Morpho: target 90%, steepness 4, tốc độ 50/năm.
    Rời rạc hoá theo giờ; lãi ban đầu 6% để cùng điểm xuất phát với các mô hình khác."""
    def __init__(self, target=0.90, r_target_init=0.06, speed_per_year=50.0):
        self.target = target
        self.r_target = r_target_init
        self.speed = speed_per_year

    def step(self, u):
        t = self.target
        err = (u - t) / (1.0 - t) if u > t else (u - t) / t
        self.r_target = float(np.clip(self.r_target * np.exp(self.speed * err * DT_YEAR), 0.001, 2.0))
        mult = (1.0 + 3.0 * err) if err > 0 else (1.0 + 0.75 * err)
        return float(self.r_target * mult)


class PIDControllerIRM:
    """Bộ điều khiển PID với đạo hàm phản ứng sớm (proactive) & giới hạn bước nhảy."""
    def __init__(self, kp=2.20, ki=0.22, kd=5.50, r_base=0.06):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.r_base = r_base
        self.integral = 0.0
        self.prev_u = U_STAR
        self.prev_r = r_base

    def step(self, u):
        err = u - U_STAR
        deriv = u - self.prev_u
        self.prev_u = u
        self.integral = float(np.clip(self.integral + err, -2.5, 2.5))

        raw_r = self.r_base + self.kp * err + self.ki * self.integral + self.kd * deriv
        if u > 0.90:
            raw_r += 2.2 * (u - 0.90)
        smooth_r = float(np.clip(raw_r, self.prev_r - 0.06, self.prev_r + 0.06))
        self.prev_r = float(np.clip(smooth_r, 0.01, 0.95))
        return self.prev_r


class RLSAdaptiveIRM:
    """Recursive Least Squares (RLS): Ước lượng trực tuyến dịch chuyển cân bằng & độ nhạy."""
    def __init__(self, lam=0.92, gamma_smooth=0.06):
        self.lam = lam
        self.gamma = gamma_smooth
        self.theta = np.array([0.004, -0.07, -0.02])
        self.P = np.eye(3) * 1.0
        self.prev_u = U_STAR
        self.prev_r = 0.06

    def update(self, u_now):
        du = u_now - self.prev_u
        phi = np.array([1.0, self.prev_r, self.prev_u - U_STAR])
        denom = self.lam + phi @ self.P @ phi
        K = (self.P @ phi) / denom
        pred_err = du - (phi @ self.theta)
        self.theta = self.theta + K * pred_err
        self.theta[0] = float(np.clip(self.theta[0], -0.10, 0.25))
        self.theta[1] = float(np.clip(self.theta[1], -0.35, -0.025))
        self.P = (self.P - np.outer(K, phi) @ self.P) / self.lam

    def step(self, u):
        self.update(u)
        du_trend = u - self.prev_u
        b = (u - U_STAR) + 0.6 * du_trend + self.theta[0] + self.theta[2] * (u - U_STAR)
        a = self.theta[1]
        r_opt = (self.gamma * self.prev_r - a * b) / (a * a + self.gamma)
        if u > 0.90:
            r_opt += 2.0 * (u - 0.90)
        r_opt = float(np.clip(r_opt, max(0.01, self.prev_r - 0.065), min(0.95, self.prev_r + 0.065)))
        self.prev_u = u
        self.prev_r = r_opt
        return r_opt


class RiskAwareRLIRM:
    """Risk-Aware Q-Learning huấn luyện trong mô phỏng (Delta-Action + Safety Shield) tránh dao động răng cưa."""
    def __init__(self):
        # Hành động là mức điều chỉnh lãi suất Δr mỗi giờ -> mượt và thích nghi được mọi regime shift
        self.actions = np.array([-0.035, -0.015, -0.005, 0.0, 0.005, 0.015, 0.035, 0.065])
        self.u_bins = [0.74, 0.78, 0.80, 0.82, 0.86, 0.90, 0.94]
        self.q_table = np.zeros((len(self.u_bins) + 1, 3, len(self.actions)))
        self.prev_u = U_STAR
        self.prev_r = 0.06

    def _get_state(self, u, du):
        u_bin = int(np.digitize(u, self.u_bins))
        du_bin = 0 if du < -0.003 else (2 if du > 0.003 else 1)
        return u_bin, du_bin

    def _valid_action_indices(self, u):
        # Risk-aware safety shield: chặn hạ lãi suất khi sắp cạn thanh khoản
        if u > 0.91:
            return [5, 6, 7]
        if u < 0.73:
            return [0, 1, 2, 3]
        return list(range(len(self.actions)))

    def train(self, episodes=250):
        rng = np.random.default_rng(2026)
        alpha, gamma = 0.12, 0.92
        for ep in range(episodes):
            eps = max(0.04, 0.50 * (0.985 ** ep))
            s_shk, b_shk, r_eq = generate_market_scenario(seed=1000 + ep, T=T_HOURS, jitter=True)
            S, B = 100.0, 80.0
            prev_u, prev_r = 0.80, 0.06
            for t in range(T_HOURS):
                u = B / S
                state = self._get_state(u, u - prev_u)
                valid_a = self._valid_action_indices(u)
                if rng.random() < eps:
                    a_idx = int(rng.choice(valid_a))
                else:
                    a_idx = valid_a[int(np.argmax(self.q_table[state][valid_a]))]

                delta_r = float(self.actions[a_idx])
                r_b = float(np.clip(prev_r + delta_r, 0.01, 0.95))
                S_next, B_next, _, shortage, _ = market_step(S, B, r_b, s_shk[t], b_shk[t], r_eq[t])
                u_next = B_next / S_next

                # Hàm thưởng tối ưu hóa đa mục tiêu (bám U*, an toàn thanh khoản, mượt lãi suất)
                reward = (
                    -30.0 * abs(u_next - U_STAR)
                    - (25.0 if u_next > 0.95 else 0.0)
                    - 60.0 * shortage
                    - 12.0 * abs(delta_r)
                )
                next_state = self._get_state(u_next, u_next - u)
                next_valid = self._valid_action_indices(u_next)
                td_target = reward + gamma * np.max(self.q_table[next_state][next_valid])
                self.q_table[state][a_idx] += alpha * (td_target - self.q_table[state][a_idx])
                prev_u, prev_r = u, r_b
                S, B = S_next, B_next

    def reset_eval(self):
        self.prev_u = U_STAR
        self.prev_r = 0.06

    def step(self, u):
        state = self._get_state(u, u - self.prev_u)
        valid_a = self._valid_action_indices(u)
        a_idx = valid_a[int(np.argmax(self.q_table[state][valid_a]))]
        r_out = float(np.clip(self.prev_r + float(self.actions[a_idx]), 0.01, 0.95))
        self.prev_u = u
        self.prev_r = r_out
        return r_out


# ==============================================================================
# 3. CHẠY MÔ PHỎNG & XUẤT TRỌN BỘ 6 NHÓM CHỈ SỐ ĐÁNH GIÁ
# ==============================================================================
def compute_recovery_hours(u_series, shock_end_idx):
    for h in range(shock_end_idx, len(u_series)):
        if TARGET_LOW <= u_series[h] <= TARGET_HIGH:
            return h - shock_end_idx
    return len(u_series) - shock_end_idx


def run_simulation(model_name, controller, sup_shock, bor_shock, r_bor_eq):
    S, B = 100.0, 80.0
    u_hist, rb_hist, rs_hist, liq_hist, short_hist, rev_hist = [], [], [], [], [], []

    for t in range(T_HOURS):
        u = B / S
        r_b = controller(u) if callable(controller) else controller.step(u)
        S_next, B_next, r_s, shortage, rev = market_step(S, B, r_b, sup_shock[t], bor_shock[t], r_bor_eq[t])

        u_hist.append(u)
        rb_hist.append(r_b)
        rs_hist.append(r_s)
        liq_hist.append(max(0.0, S - B))
        short_hist.append(shortage)
        rev_hist.append(rev)
        S, B = S_next, B_next

    u_arr = np.array(u_hist)
    rb_arr = np.array(rb_hist) * 100.0
    rs_arr = np.array(rs_hist) * 100.0
    liq_arr = np.array(liq_hist)
    short_arr = np.array(short_hist)

    rec1 = compute_recovery_hours(u_arr, 150)
    rec2 = compute_recovery_hours(u_arr, 450)

    metrics = {
        "Model": model_name,
        # 1. Bám mục tiêu
        "MAE_U (%)": round(np.mean(np.abs(u_arr - U_STAR)) * 100, 2),
        "RMSE_U (%)": round(np.sqrt(np.mean((u_arr - U_STAR) ** 2)) * 100, 2),
        "Gio_Ngoai_Muc_Tieu (h)": int(np.sum((u_arr < TARGET_LOW) | (u_arr > TARGET_HIGH))),
        # 2. Thanh khoản
        "Avail_Liq_Mean (M$)": round(np.mean(liq_arr), 2),
        "So_Gio_U_Tren_95 (h)": int(np.sum(u_arr > 0.95)),
        "Withdrawal_Shortage (M$)": round(np.sum(short_arr), 3),
        # 3. Lãi suất
        "Borrow_Rate_Mean (%)": round(np.mean(rb_arr), 2),
        "Borrow_Rate_Vol (%)": round(np.std(rb_arr), 2),
        "Borrow_Rate_Max (%)": round(np.max(rb_arr), 2),
        "Max_Rate_Jump (%)": round(np.max(np.abs(np.diff(rb_arr))), 2),
        # 4. Khả năng phục hồi
        "Recovery_After_Shock_Avg (h)": round((rec1 + rec2) / 2.0, 1),
        # 5. Hiệu quả vốn
        "Capital_Efficiency (%)": round(np.mean(u_arr) * 100, 2),
        # 6. Kinh tế
        "Protocol_Revenue (k$)": round(np.sum(rev_hist) * 1000.0, 2),
        "Supplier_Yield (%)": round(np.mean(rs_arr), 2),
        "Borrower_Cost (%)": round(np.mean(rb_arr), 2),
    }
    return metrics, u_arr, rb_arr


print("Đang huấn luyện Q-Learning (250 episodes)...")
rl_agent = RiskAwareRLIRM()
rl_agent.train(episodes=250)


def fresh_rl():
    rl_agent.reset_eval()
    return rl_agent


MODELS = {
    "Aave_Kinked": lambda: irm_aave_kinked,
    "Compound_Jump": lambda: irm_compound_jump,
    "Fixed_Optimal_U": lambda: irm_fixed_optimal,
    "Morpho_AdaptiveCurve": MorphoAdaptiveCurveIRM,          # tham số thật, target 90%
    "Morpho_target80": lambda: MorphoAdaptiveCurveIRM(0.80),  # cùng target với các mô hình khác
    "PID_Controller": PIDControllerIRM,
    "RLS_Adaptive": RLSAdaptiveIRM,
    "QLearning_Sim": fresh_rl,
}


def evaluate(models, n=N_TEST):
    """Trung bình chỉ số trên n kịch bản; mỗi kịch bản dùng controller mới."""
    rows = []
    for name, make in models.items():
        res = pd.DataFrame([run_simulation(name, make(), *generate_market_scenario(seed))[0]
                            for seed in range(1, n + 1)])
        row = {"Model": name, **res.drop(columns="Model").mean().round(2).to_dict()}
        row["Std_MAE_U"] = round(res["MAE_U (%)"].std(), 2)
        row["Std_Gio_U_Tren_95"] = round(res["So_Gio_U_Tren_95 (h)"].std(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


res_df = evaluate(MODELS)
res_df.to_csv("results/q3_stress_metrics_6groups.csv", index=False)
print(res_df.T.to_string())

# Quỹ đạo minh hoạ (một kịch bản, seed 42)
trajectories_u, trajectories_r = {}, {}
for name, make in MODELS.items():
    _, u_arr, rb_arr = run_simulation(name, make(), *generate_market_scenario(42))
    trajectories_u[name], trajectories_r[name] = u_arr * 100.0, rb_arr

# Lưu file JSON tham số tối ưu cho Smart Contract & IPFS
best_adaptive = res_df[res_df["Model"].isin(["PID_Controller", "RLS_Adaptive", "QLearning_Sim"])].sort_values(
    ["So_Gio_U_Tren_95 (h)", "MAE_U (%)", "Max_Rate_Jump (%)"]
).iloc[0]

optimal_params = {
    "selected_model": "PID/RLS (tương đương, p=0.75 trên 100 kịch bản)",
    "target_utilization_pct": 80,
    "pid_params": {"kp": 2.20, "ki": 0.22, "kd": 5.50, "base_rate_bps": 600, "max_step_bps": 600},
    "rls_params": {"forgetting_factor": 0.92, "smooth_gamma": 0.06},
    "stress_benchmark_summary": {
        "PID_Controller": res_df[res_df["Model"] == "PID_Controller"].iloc[0].to_dict(),
        "RLS_Adaptive": res_df[res_df["Model"] == "RLS_Adaptive"].iloc[0].to_dict(),
    },
}
with open("results/q3_optimal_params.json", "w", encoding="utf-8") as f:
    json.dump(optimal_params, f, indent=2, ensure_ascii=False)

# ==============================================================================
# 4. VẼ 2 BIỂU ĐỒ STRESS TEST RÕ NÉT
# ==============================================================================
hours = np.arange(T_HOURS)
plot_models = [
    ("Aave_Kinked", "--", 1.5, "#7f8c8d"),
    ("Compound_Jump", "--", 1.5, "#e67e22"),
    ("Fixed_Optimal_U", ":", 1.8, "#8e6e53"),
    ("Morpho_AdaptiveCurve", "-.", 1.7, "#3498db"),
    ("PID_Controller", "-", 2.2, "#2ecc71"),
    ("RLS_Adaptive", "-", 2.0, "#9b59b6"),
    ("QLearning_Sim", "-", 2.0, "#e74c3c"),
    ("Morpho_target80", "--", 1.4, "#1abc9c"),
]

fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.8), sharex=True)
for name, ls, lw, col in plot_models:
    axes[0].plot(hours, trajectories_u[name], label=name, linestyle=ls, linewidth=lw, color=col, alpha=0.9)
    axes[1].plot(hours, trajectories_r[name], label=name, linestyle=ls, linewidth=lw, color=col, alpha=0.9)

for ax in axes:
    ax.axvspan(120, 150, color="red", alpha=0.12, label="Shock 1: Bank Run" if ax == axes[0] else None)
    ax.axvspan(300, 580, color="gray", alpha=0.07, label="Regime Shift (r_eq=14%)" if ax == axes[0] else None)
    ax.axvspan(420, 450, color="orange", alpha=0.18, label="Shock 2: Borrow Surge" if ax == axes[0] else None)
    ax.grid(True, alpha=0.3)

axes[0].axhline(80, color="green", linestyle=":", linewidth=1.4, label="U* = 80%")
axes[0].axhline(95, color="black", linestyle="-.", linewidth=1.2, label="Ngưỡng rủi ro 95%")
axes[0].set_ylabel("Utilization (%)")
axes[0].set_title("So sánh đường cong cố định vs Mô hình thích nghi trong Stress Market & Regime Shift (720 giờ)")
axes[0].legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02))

axes[1].set_ylabel("Borrow Rate (% / năm)")
axes[1].set_xlabel("Thời gian mô phỏng (Giờ)")
axes[1].legend(ncol=2, fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig("results/q3_stress_trajectories.png", dpi=200)
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
metrics_plot = [
    ("MAE_U (%)", "Sai số bám mục tiêu MAE (Thấp hơn = Tốt hơn)"),
    ("Gio_Ngoai_Muc_Tieu (h)", "Số giờ ngoài vùng mục tiêu [75%, 85%] (Thấp hơn = Tốt hơn)"),
    ("So_Gio_U_Tren_95 (h)", "Số giờ rủi ro thanh khoản U > 95% (Thấp hơn = Tốt hơn)"),
    ("Max_Rate_Jump (%)", "Bước nhảy lãi suất tối đa (Thấp hơn = Ổn định hơn)")
]
colors = ["#7f8c8d", "#e67e22", "#95a5a6", "#3498db", "#1abc9c", "#2ecc71", "#9b59b6", "#e74c3c"]
for ax, (col, title) in zip(axes.flat, metrics_plot):
    ax.barh(res_df["Model"], res_df[col], color=colors)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    max_v = max(res_df[col].max(), 1)
    ax.set_xlim(0, max_v * 1.18)
    for i, v in enumerate(res_df[col]):
        ax.text(v, i, f" {v}", va="center", fontsize=8.5)
plt.tight_layout()
plt.savefig("results/q3_metrics_comparison.png", dpi=200)
plt.close()

print("\nHoàn tất Câu hỏi 3 bản nâng cấp! Mở results/ để kiểm tra 2 biểu đồ và bảng CSV mới.")