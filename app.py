import os
import json
import base64
import requests
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from web3 import Web3
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes, serialization
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

load_dotenv()
st.set_page_config(page_title="DeFi Adaptive IRM DApp - BT09", layout="wide")

# ==============================================================================
# 1. KẾT NỐI BLOCKCHAIN (WEB3.PY) & QUẢN LÝ KHÓA MÃ HÓA RSA
# ==============================================================================
RPC_URL = os.getenv("SEPOLIA_RPC_URL", "https://ethereum-sepolia-rpc.publicnode.com")
ADMIN_PK = os.getenv("ADMIN_PRIVATE_KEY", "").strip()
USER_PK = os.getenv("USER_PRIVATE_KEY", "").strip()
PINATA_JWT = os.getenv("PINATA_JWT", "").strip()

ADDR_FILE = "contracts/deployed_addresses.json"
USDC_ABI_FILE = "contracts/MockUSDC_abi.json"
POOL_ABI_FILE = "contracts/AdaptiveLendingPool_abi.json"
RSA_KEY_FILE = "contracts/rsa_private_key.pem"
DECIMALS = 10**18


@st.cache_resource
def load_web3_and_contracts():
    w3 = Web3(Web3.HTTPProvider(RPC_URL, request_kwargs={"timeout": 30}))
    if not (os.path.exists(ADDR_FILE) and os.path.exists(USDC_ABI_FILE) and os.path.exists(POOL_ABI_FILE)):
        return w3, None, None, "Thiếu file trong contracts/ (cần deployed_addresses.json và 2 file ABI)."

    with open(ADDR_FILE, "r", encoding="utf-8") as f:
        addrs = json.load(f)
    with open(USDC_ABI_FILE, "r", encoding="utf-8") as f:
        usdc_abi = json.load(f)
    with open(POOL_ABI_FILE, "r", encoding="utf-8") as f:
        pool_abi = json.load(f)

    usdc = w3.eth.contract(address=Web3.to_checksum_address(addrs["MockUSDC"]), abi=usdc_abi)
    pool = w3.eth.contract(address=Web3.to_checksum_address(addrs["AdaptiveLendingPool"]), abi=pool_abi)
    return w3, usdc, pool, None


def get_or_create_rsa_keys():
    os.makedirs("contracts", exist_ok=True)
    if os.path.exists(RSA_KEY_FILE):
        with open(RSA_KEY_FILE, "rb") as f:
            priv_key = serialization.load_pem_private_key(f.read(), password=None)
    else:
        priv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem = priv_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption()
        )
        with open(RSA_KEY_FILE, "wb") as f:
            f.write(pem)
    return priv_key, priv_key.public_key()


def send_tx(w3, func_call, private_key):
    """Ký và gửi giao dịch on-chain an toàn (tương thích cả Web3.py v6 & v7)."""
    acct = w3.eth.account.from_key(private_key)
    nonce = w3.eth.get_transaction_count(acct.address, "pending")
    gas_price = int(w3.eth.gas_price * 1.15)
    tx = func_call.build_transaction({
        "from": acct.address,
        "nonce": nonce,
        "gasPrice": gas_price,
        "chainId": w3.eth.chain_id,
    })
    # Ước lượng gas và cộng thêm 20% dự phòng để hạn chế lỗi out-of-gas lúc demo
    tx["gas"] = int(w3.eth.estimate_gas(tx) * 1.20)
    signed = w3.eth.account.sign_transaction(tx, private_key)
    raw = getattr(signed, "raw_transaction", None) or getattr(signed, "rawTransaction")
    tx_hash = w3.eth.send_raw_transaction(raw)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
    return tx_hash.hex(), receipt


def encrypt_hybrid_aes_rsa(file_bytes, pub_key):
    """Mã hóa lai: AES-256-GCM cho nội dung file + RSA-2048-OAEP cho khóa AES."""
    aes_key = AESGCM.generate_key(bit_length=256)
    nonce = os.urandom(12)
    ciphertext = AESGCM(aes_key).encrypt(nonce, file_bytes, None)
    payload = nonce + ciphertext

    enc_aes_key = pub_key.encrypt(
        aes_key,
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
    )
    return payload, base64.b64encode(enc_aes_key).decode("utf-8")


def decrypt_hybrid_aes_rsa(payload_bytes, enc_aes_key_b64, priv_key):
    """Giải mã khóa AES bằng RSA Private Key, sau đó giải mã nội dung file bằng AES-256-GCM."""
    enc_aes_key = base64.b64decode(enc_aes_key_b64)
    aes_key = priv_key.decrypt(
        enc_aes_key,
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
    )
    nonce, ciphertext = payload_bytes[:12], payload_bytes[12:]
    return AESGCM(aes_key).decrypt(nonce, ciphertext, None)


def upload_to_pinata(filename, content_bytes):
    if not PINATA_JWT:
        raise ValueError("Chưa cấu hình PINATA_JWT trong file .env")
    url = "https://api.pinata.cloud/pinning/pinFileToIPFS"
    headers = {"Authorization": f"Bearer {PINATA_JWT}"}
    files = {"file": (filename, content_bytes)}
    resp = requests.post(url, headers=headers, files=files, timeout=45)
    resp.raise_for_status()
    return resp.json()["IpfsHash"]


def retrieve_from_ipfs(cid):
    for gw in [f"https://gateway.pinata.cloud/ipfs/{cid}", f"https://ipfs.io/ipfs/{cid}"]:
        try:
            r = requests.get(gw, timeout=30)
            if r.status_code == 200:
                return r.content
        except Exception:
            continue
    raise RuntimeError(f"Không tải được CID {cid} từ IPFS Gateway.")


def generate_sample_pdf_report():
    """Tạo file PDF báo cáo rủi ro thật từ bảng kết quả Câu hỏi 3 để upload lên IPFS."""
    pdf_path = "results/q3_risk_report.pdf"
    os.makedirs("results", exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.axis("off")
        title = "BAO CAO RUI RO & THAM SO MO HINH LAI SUAT THICH NGHI (BT09)"
        ax.text(0.5, 0.92, title, ha="center", fontsize=13, fontweight="bold")
        if os.path.exists("results/q3_stress_metrics_6groups.csv"):
            df_m = pd.read_csv("results/q3_stress_metrics_6groups.csv")
            cols = ["Model", "MAE_U (%)", "So_Gio_U_Tren_95 (h)", "Max_Rate_Jump (%)", "Recovery_After_Shock_Avg (h)", "Protocol_Revenue (k$)"]
            sub = df_m[cols]
            short_labels = ["Model", "MAE_U (%)", "U > 95% (h)", "Max Jump (%)", "Recovery (h)", "Revenue (k$)"]
            tbl = ax.table(cellText=sub.values, colLabels=short_labels, loc="center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(9)
            tbl.scale(1.1, 1.6)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    return pdf_path


# ==============================================================================
# 2. SIDEBAR CHỌN VÍ & HIỂN THỊ TRẠNG THÁI KẾT NỐI
# ==============================================================================
w3, usdc_contract, pool_contract, load_err = load_web3_and_contracts()
rsa_priv, rsa_pub = get_or_create_rsa_keys()

st.title("Nền tảng DeFi Lending Lãi suất Thích nghi & Đánh giá Rủi ro (Bài tập 09)")

with st.sidebar:
    st.header("Cấu hình Ví & Vai trò (RBAC)")
    wallet_choice = st.radio(
        "Chọn ví thao tác Demo:",
        ["Ví 1: Admin / Risk Analyst", "Ví 2: User thường (Test RBAC)"]
    )
    active_pk = ADMIN_PK if "Ví 1" in wallet_choice else USER_PK
    active_addr = w3.eth.account.from_key(active_pk).address if active_pk else None

    st.divider()
    if w3.is_connected():
        st.success(f"Đã kết nối Sepolia (Chain ID: {w3.eth.chain_id})")
    else:
        st.error("Chưa kết nối được RPC Sepolia")

    if active_addr:
        st.caption(f"Địa chỉ ví đang chọn:\n`{active_addr}`")
        if w3.is_connected():
            eth_bal = w3.eth.get_balance(active_addr) / 1e18
            st.metric("Số dư Sepolia ETH", f"{eth_bal:.4f} ETH")
    else:
        st.warning("Chưa nhập Private Key cho ví này trong file `.env`.")

# ==============================================================================
# 3. GIAO DIỆN 3 TAB CHÍNH
# ==============================================================================
tab1, tab2, tab3 = st.tabs([
    "1. DeFi Lending & IRM On-Chain (Web3.py)",
    "2. Kho IPFS + RBAC + Mã hóa AES/RSA",
    "3. Kết quả Nghiên cứu Bài tập 09 (Q1-Q2-Q3)"
])

# ------------------------------------------------------------------------------
# TAB 1: LENDING POOL ON-CHAIN & ERC-20
# ------------------------------------------------------------------------------
with tab1:
    if load_err:
        st.error(load_err)
    elif not w3.is_connected():
        st.error("Vui lòng kiểm tra kết nối mạng Sepolia RPC.")
    else:
        # Đọc trạng thái real-time từ Smart Contract
        mode_names = {0: "Single-Slope", 1: "Kinked / Two-Slope (Aave)", 2: "Adaptive RLS / PID"}
        active_mode = pool_contract.functions.activeMode().call()
        tot_sup = pool_contract.functions.totalSupplied().call() / DECIMALS
        tot_bor = pool_contract.functions.totalBorrowed().call() / DECIMALS
        avail_liq = pool_contract.functions.getAvailableLiquidity().call() / DECIMALS
        u_pct = pool_contract.functions.getUtilizationBps().call() / 100.0
        b_rate = pool_contract.functions.getBorrowRateBps().call() / 100.0
        s_rate = pool_contract.functions.getSupplyRateBps().call() / 100.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Mô hình IRM đang chạy", mode_names.get(active_mode, str(active_mode)))
        c2.metric("Utilization (U)", f"{u_pct:.2f}%", delta=f"{u_pct - 80:.2f}% so với U*")
        c3.metric("Borrow APY", f"{b_rate:.2f}%")
        c4.metric("Supply APY", f"{s_rate:.2f}%")
        c5.metric("Thanh khoản khả dụng", f"{avail_liq:,.0f} mUSDC")

        if active_addr:
            bal_wallet = usdc_contract.functions.balanceOf(active_addr).call() / DECIMALS
            bal_sup = pool_contract.functions.suppliedBalance(active_addr).call() / DECIMALS
            bal_bor = pool_contract.functions.borrowedBalance(active_addr).call() / DECIMALS
            st.info(
                f"**Tài khoản ví hiện tại:** Ví đang có `{bal_wallet:,.2f} mUSDC` | "
                f"Đang gửi (Supplied): `{bal_sup:,.2f} mUSDC` | Đang vay (Borrowed): `{bal_bor:,.2f} mUSDC` | "
                f"Tổng Pool: Supply `{tot_sup:,.0f}` / Borrow `{tot_bor:,.0f}` mUSDC"
            )

        st.divider()
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Nghiệp vụ Token ERC-20 & Lending Pool")
            amt = st.number_input("Số lượng mUSDC:", min_value=1.0, value=10000.0, step=1000.0)
            amt_wei = int(amt * DECIMALS)

            b1, b2, b3 = st.columns(3)
            if b1.button("1. Faucet mUSDC", disabled=not active_pk):
                try:
                    with st.spinner("Đang gọi Faucet ERC-20 trên Sepolia..."):
                        txh, _ = send_tx(w3, usdc_contract.functions.faucet(amt_wei), active_pk)
                    st.success(f"Faucet thành công! Tx: https://sepolia.etherscan.io/tx/{txh}")
                except Exception as e:
                    st.error(f"Lỗi giao dịch: {e}")

            if b2.button("2. Approve + Supply", disabled=not active_pk):
                try:
                    with st.spinner("Đang Approve & Supply vào Pool..."):
                        send_tx(w3, usdc_contract.functions.approve(pool_contract.address, amt_wei), active_pk)
                        txh, _ = send_tx(w3, pool_contract.functions.supply(amt_wei), active_pk)
                    st.success(f"Supply thành công! Tx: https://sepolia.etherscan.io/tx/{txh}")
                except Exception as e:
                    st.error(f"Lỗi giao dịch: {e}")

            if b3.button("3. Borrow (Vay)", disabled=not active_pk):
                try:
                    with st.spinner("Đang kiểm tra ràng buộc LTV & giải ngân..."):
                        txh, _ = send_tx(w3, pool_contract.functions.borrow(amt_wei), active_pk)
                    st.success(f"Borrow thành công! Tx: https://sepolia.etherscan.io/tx/{txh}")
                except Exception as e:
                    st.error(f"Bị chặn bởi ràng buộc Smart Contract: {e}")

            b4, b5 = st.columns(2)
            if b4.button("4. Approve + Repay (Trả nợ)", disabled=not active_pk):
                try:
                    with st.spinner("Đang Approve & trả nợ..."):
                        send_tx(w3, usdc_contract.functions.approve(pool_contract.address, amt_wei), active_pk)
                        txh, _ = send_tx(w3, pool_contract.functions.repay(amt_wei), active_pk)
                    st.success(f"Repay thành công! Tx: https://sepolia.etherscan.io/tx/{txh}")
                except Exception as e:
                    st.error(f"Lỗi giao dịch: {e}")

            if b5.button("5. Withdraw (Rút tiền)", disabled=not active_pk):
                try:
                    with st.spinner("Đang kiểm tra thanh khoản & rút tiền..."):
                        txh, _ = send_tx(w3, pool_contract.functions.withdraw(amt_wei), active_pk)
                    st.success(f"Withdraw thành công! Tx: https://sepolia.etherscan.io/tx/{txh}")
                except Exception as e:
                    st.error(f"Bị chặn bởi ràng buộc Smart Contract: {e}")

        with col_right:
            st.subheader("Quản trị Mô hình Lãi suất (Yêu cầu ANALYST_ROLE)")
            new_mode = st.selectbox(
                "Chuyển đổi mô hình IRM on-chain:",
                options=[0, 1, 2],
                index=active_mode,
                format_func=lambda x: mode_names[x]
            )
            if st.button("Đổi Mô hình Lãi suất (switchIRM)", disabled=not active_pk):
                try:
                    with st.spinner("Đang kiểm tra RBAC & cập nhật IRM..."):
                        txh, _ = send_tx(w3, pool_contract.functions.switchIRM(new_mode), active_pk)
                    st.success(f"Đổi IRM thành công! Tx: https://sepolia.etherscan.io/tx/{txh}")
                except Exception as e:
                    st.error(f"Bị chặn (Kiểm tra quyền ANALYST_ROLE): {e}")

            st.markdown("**Cập nhật tham số Adaptive từ kết quả mô phỏng Q3:**")
            base_bps = st.slider("Base Rate (bps, 600 = 6%)", 100, 2000, 600, 50)
            kp_bps = st.slider("Hệ số khuếch đại Kp (bps, 22000 = 2.2)", 5000, 40000, 22000, 1000)
            shift_bps = st.slider("Regime Shift (bps, 800 = +8% khi stress)", 0, 2000, 0, 100)

            if st.button("Ghi tham số Adaptive lên Blockchain", disabled=not active_pk):
                try:
                    with st.spinner("Đang ghi tham số Adaptive on-chain..."):
                        txh, _ = send_tx(
                            w3,
                            pool_contract.functions.updateAdaptiveParams(base_bps, kp_bps, shift_bps),
                            active_pk
                        )
                    st.success(f"Cập nhật thành công! Tx: https://sepolia.etherscan.io/tx/{txh}")
                except Exception as e:
                    st.error(f"Lỗi phân quyền hoặc ràng buộc tham số: {e}")

# ------------------------------------------------------------------------------
# TAB 2: IPFS + RBAC + MÃ HÓA AES-256 / RSA-2048
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Lưu trữ Phi tập trung IPFS (PDF, PNG, JSON) kèm Mã hóa AES-256 + RSA-2048 & RBAC")

    if st.button("Tạo nhanh file PDF Báo cáo Rủi ro (results/q3_risk_report.pdf)"):
        p = generate_sample_pdf_report()
        st.success(f"Đã xuất file PDF thật tại `{p}`. Bạn đã có đủ 3 loại file: PDF, PNG và JSON trong thư mục results/!")

    if load_err or not w3.is_connected():
        st.warning("Cần kết nối Smart Contract trên Sepolia để dùng tính năng lưu CID & RBAC.")
    else:
        col_up, col_down = st.columns(2)

        with col_up:
            st.markdown("### 1. Upload & Mã hóa lên IPFS (chỉ `ANALYST_ROLE`)")
            up_file = st.file_uploader("Chọn tài liệu (PDF báo cáo, PNG biểu đồ, JSON tham số):", type=["pdf", "png", "jpg", "json"])
            doc_title = st.text_input("Tiêu đề tài liệu:", value="Bao cao Stress Test IRM Q3")
            role_choice = st.selectbox("Vai trò tối thiểu được phép truy xuất (RBAC):", ["ANALYST_ROLE", "USER_ROLE", "ADMIN_ROLE"])

            if st.button("Mã hóa (AES+RSA) -> Upload Pinata -> Lưu CID On-Chain", disabled=(not active_pk or up_file is None)):
                try:
                    raw_bytes = up_file.read()
                    ext = up_file.name.split(".")[-1].upper()
                    with st.spinner("Đang mã hóa AES-256-GCM & khóa RSA-2048..."):
                        enc_payload, enc_aes_key_b64 = encrypt_hybrid_aes_rsa(raw_bytes, rsa_pub)

                    with st.spinner("Đang đẩy file đã mã hóa lên Pinata IPFS..."):
                        cid = upload_to_pinata(f"enc_{up_file.name}", enc_payload)

                    role_hash = Web3.keccak(text=role_choice)
                    with st.spinner("Đang lưu CID & cấu hình RBAC lên Smart Contract Sepolia..."):
                        txh, _ = send_tx(
                            w3,
                            pool_contract.functions.addDocument(doc_title, ext, cid, enc_aes_key_b64, role_hash),
                            active_pk
                        )
                    st.success(f"Upload & lưu on-chain thành công! CID: `{cid}` | Tx: https://sepolia.etherscan.io/tx/{txh}")
                except Exception as e:
                    st.error(f"Thất bại: {e}")

        with col_down:
            st.markdown("### 2. Danh sách tài liệu & Kiểm tra Truy xuất RBAC")
            try:
                count = pool_contract.functions.getDocumentCount().call()
                st.write(f"Tổng số tài liệu đã đăng ký on-chain: **{count}**")

                role_map = {
                    Web3.keccak(text="ADMIN_ROLE"): "ADMIN_ROLE",
                    Web3.keccak(text="ANALYST_ROLE"): "ANALYST_ROLE",
                    Web3.keccak(text="USER_ROLE"): "USER_ROLE",
                }

                for i in range(count):
                    title, dtype, req_role, uploader, ts = pool_contract.functions.getDocumentMeta(i).call()
                    role_label = role_map.get(req_role, "CUSTOM_ROLE")
                    with st.expander(f"#{i} | [{dtype}] {title} — Yêu cầu quyền: {role_label}"):
                        st.caption(f"Uploader: `{uploader}`")
                        if st.button(f"Truy xuất & Giải mã tài liệu #{i}", key=f"dec_{i}", disabled=not active_addr):
                            try:
                                # Truyền 'from': active_addr để Smart Contract kiểm tra RBAC đúng ví đang chọn
                                cid, enc_key = pool_contract.functions.getDocumentSecret(i).call({"from": active_addr})
                                st.info(f"RBAC Hợp lệ! Đã lấy được CID: `{cid}`. Đang tải từ IPFS & giải mã...")
                                enc_bytes = retrieve_from_ipfs(cid)
                                plain_bytes = decrypt_hybrid_aes_rsa(enc_bytes, enc_key, rsa_priv)

                                st.success("Giải mã AES-256 + RSA-2048 thành công!")
                                if dtype in ["PNG", "JPG"]:
                                    st.image(plain_bytes, caption=f"{title} (Giải mã từ IPFS)")
                                elif dtype == "JSON":
                                    st.json(json.loads(plain_bytes.decode("utf-8")))
                                st.download_button(
                                    label=f"Tải file gốc ({title}.{dtype.lower()})",
                                    data=plain_bytes,
                                    file_name=f"decrypted_{i}.{dtype.lower()}"
                                )
                            except Exception as e:
                                st.error(f"Truy cập bị từ chối bởi Smart Contract RBAC: {e}")
            except Exception as e:
                st.error(f"Lỗi đọc danh sách tài liệu: {e}")

# ------------------------------------------------------------------------------
# TAB 3: DASHBOARD KẾT QUẢ BÀI TẬP 09
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Câu hỏi 01: So sánh thực nghiệm Aave V3, Compound V3 và Morpho")
    if os.path.exists("results/q1_empirical_summary.csv"):
        st.dataframe(pd.read_csv("results/q1_empirical_summary.csv"))
    c1, c2 = st.columns(2)
    if os.path.exists("results/q1_irm_curves.png"):
        c1.image("results/q1_irm_curves.png", caption="Hình 1.1: So sánh 3 nhóm đường cong lãi suất")
    if os.path.exists("results/q1_usdc_comparison.png"):
        c2.image("results/q1_usdc_comparison.png", caption="Hình 1.2: Diễn biến Utilization & Borrow APY thực tế")

    st.divider()
    st.subheader("Câu hỏi 02: Kinh tế lượng phản ứng của Borrower & Supplier")
    q2_c1, q2_c2 = st.columns(2)
    if os.path.exists("results/q2_panel_fe_results.csv"):
        q2_c1.markdown("**Panel Regression (Fixed Effects)**")
        q2_c1.dataframe(pd.read_csv("results/q2_panel_fe_results.csv"))
    if os.path.exists("results/q2_did_results.csv"):
        q2_c2.markdown("**Difference-in-Differences (DiD) & Granger**")
        q2_c2.dataframe(pd.read_csv("results/q2_did_results.csv"))
        if os.path.exists("results/q2_granger_causality.csv"):
            q2_c2.dataframe(pd.read_csv("results/q2_granger_causality.csv"))
    q2_i1, q2_i2 = st.columns(2)
    if os.path.exists("results/q2_event_study.png"):
        q2_i1.image("results/q2_event_study.png", caption="Hình 2.1: Event Study quanh cú sốc 30/07/2023")
    if os.path.exists("results/q2_var_irf.png"):
        q2_i2.image("results/q2_var_irf.png", caption="Hình 2.2: Phản ứng xung VAR IRF")

    st.divider()
    st.subheader("Câu hỏi 03: Mô phỏng Stress Market & 6 nhóm Chỉ số đánh giá")
    if os.path.exists("results/q3_stress_metrics_6groups.csv"):
        st.dataframe(pd.read_csv("results/q3_stress_metrics_6groups.csv"))
    q3_i1, q3_i2 = st.columns(2)
    if os.path.exists("results/q3_stress_trajectories.png"):
        q3_i1.image("results/q3_stress_trajectories.png", caption="Hình 3.1: Quỹ đạo Utilization & Borrow Rate trong Stress Market")
    if os.path.exists("results/q3_metrics_comparison.png"):
        q3_i2.image("results/q3_metrics_comparison.png", caption="Hình 3.2: So sánh 4 chỉ số trọng yếu")