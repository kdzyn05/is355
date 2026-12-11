# Đánh giá Mô hình Lãi suất Động trong DeFi Lending & DApp Tích hợp IPFS, AES/RSA và RBAC (IS355 - Bài tập 09)

Dự án kết hợp **Nghiên cứu định lượng (Bài tập 09)** trên dữ liệu thực tế từ DeFiLlama (>4.600 quan sát, mô phỏng Stress Market 720 giờ cho 7 mô hình IRM) và **Ứng dụng DApp hoàn chỉnh** triển khai trên mạng thử nghiệm **Ethereum Sepolia Testnet**.

---

## 1. Thông tin Smart Contract (Sepolia Testnet)

- **Mạng triển khai:** Ethereum Sepolia (Chain ID: `11155111`)
- **MockUSDC (ERC-20):** [`0x525afd87f0e95bdc81a7a284aa5f1e39efe625ef`](https://sepolia.etherscan.io/address/0x525afd87f0e95bdc81a7a284aa5f1e39efe625ef)
- **AdaptiveLendingPool:** [`0xd8dfd5e532e20f3e0309aa0aa61372a88dd3728b`](https://sepolia.etherscan.io/address/0xd8dfd5e532e20f3e0309aa0aa61372a88dd3728b)

---

## 2. Cấu trúc thư mục

```text
├── contracts/
│   ├── MockUSDC.sol                    # Token ERC-20 + Faucet
│   ├── AdaptiveLendingPool.sol         # Lending Pool + 3 IRM + LTV 90% + RBAC + IPFS
│   ├── MockUSDC_abi.json               # ABI hợp đồng MockUSDC
│   ├── AdaptiveLendingPool_abi.json    # ABI hợp đồng AdaptiveLendingPool
│   └── deployed_addresses.json         # Địa chỉ 2 Contract trên Sepolia
├── data/                               # Dữ liệu DeFiLlama đã làm sạch
├── results/                            # Kết quả Q1, Q2, Q3 (CSV, PNG, PDF, JSON)
├── 01_fetch_and_q1.py                  # Thu thập dữ liệu & phân tích Q1
├── 02_q2_econometrics.py               # Phân tích kinh tế lượng Q2
├── 03_q3_simulation.py                 # Mô phỏng Stress Market 720h Q3
├── app.py                              # Giao diện DApp (Streamlit + Web3.py)
├── .env.example                        # Mẫu biến môi trường
└── requirements.txt                    # Thư viện Python cần thiết
