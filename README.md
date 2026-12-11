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
```

---

## 3. Hướng dẫn lấy các khóa cấu hình (API Keys & Private Keys)

Trước khi chạy DApp, mỗi thành viên cần tạo tệp `.env` ở thư mục gốc (sao chép từ `.env.example`) và điền đủ 4 giá trị sau:

```env
SEPOLIA_RPC_URL=[https://eth-sepolia.g.alchemy.com/v2/YOUR_API_KEY](https://eth-sepolia.g.alchemy.com/v2/YOUR_API_KEY)
ANALYST_PRIVATE_KEY=0xYOUR_WALLET_1_PRIVATE_KEY
USER_PRIVATE_KEY=0xYOUR_WALLET_2_PRIVATE_KEY
PINATA_JWT=YOUR_PINATA_JWT_TOKEN
```

### 3.1. Lấy `SEPOLIA_RPC_URL` (Alchemy)
1. Đăng nhập hoặc đăng ký tài khoản miễn phí tại [dashboard.alchemy.com](https://dashboard.alchemy.com/).
2. Bấm **Create new app** → Chọn mạng **Ethereum** → **Sepolia**.
3. Mở App vừa tạo → Bấm **API Key** → Copy đường dẫn **HTTPS** dán vào `SEPOLIA_RPC_URL`.

### 3.2. Lấy `ANALYST_PRIVATE_KEY` và `USER_PRIVATE_KEY` (MetaMask)
1. Mở tiện ích **MetaMask** trên trình duyệt và chuyển mạng sang **Sepolia Test Network**.
2. Tạo 2 tài khoản ví:
   - **Ví 1 (`ANALYST_PRIVATE_KEY`):** Dùng cho các thao tác Admin / Analyst (cần một ít Sepolia ETH làm phí gas; nhận miễn phí tại [Google Cloud Web3 Faucet](https://cloud.google.com/application/web3/faucet/ethereum/sepolia) hoặc [Alchemy Sepolia Faucet](https://www.alchemy.com/faucets/ethereum-sepolia)).
   - **Ví 2 (`USER_PRIVATE_KEY`):** Dùng làm User thường để kiểm thử tính năng chặn quyền truy xuất RBAC (không cần Sepolia ETH).
3. Với mỗi ví, bấm dấu `⋮` → **Account details** → **Show private key** → Nhập mật khẩu MetaMask → Copy chuỗi khóa (thêm `0x` ở đầu nếu chưa có).
4. **Lưu ý phân quyền:** Nếu dùng ví mới chưa được cấp `ANALYST_ROLE` trên hợp đồng hiện tại, hãy nhờ trưởng nhóm gọi hàm `grantRole` cấp quyền hoặc dùng chung khóa thử nghiệm nội bộ (gửi qua kênh chat riêng, **tuyệt đối không push `.env` lên GitHub**).

### 3.3. Lấy `PINATA_JWT` (Pinata IPFS)
1. Đăng nhập hoặc đăng ký tài khoản miễn phí tại [app.pinata.cloud](https://app.pinata.cloud/).
2. Chọn mục **API Keys** ở thanh bên trái → Bấm **+ New Key**.
3. Bật quyền **Admin** (hoặc tích chọn `pinFileToIPFS`, `pinJSONToIPFS`), đặt tên khóa → Bấm **Create Key**.
4. Copy chuỗi **JWT (secret access token)** dán vào `PINATA_JWT`.

---

## 4. Hướng dẫn cài đặt và chạy DApp Streamlit

### Bước 1: Clone dự án và tạo môi trường ảo
```bash
git clone [https://github.com/kdzyn05/is355.git](https://github.com/kdzyn05/is355.git)
cd is355
python -m venv venv
```

Kích hoạt môi trường ảo:
- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### Bước 2: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 3: Tạo tệp cấu hình `.env`
```powershell
copy .env.example .env
```
Mở tệp `.env` và điền đầy đủ 4 khóa đã lấy ở **Mục 3**.

### Bước 4: Khởi chạy giao diện DApp Streamlit
```bash
streamlit run app.py
```
Trình duyệt sẽ tự động mở tại địa chỉ: `http://localhost:8501`

- **Tab 1:** Thao tác Lending Pool (`Faucet`, `Supply`, `Borrow`, `Repay`, `Withdraw`), kiểm thử ràng buộc LTV 90% và chuyển đổi mô hình lãi suất (`switchIRM`).
- **Tab 2:** Mã hóa lai AES-256 + RSA-2048, upload/truy xuất 3 định dạng tệp (`PDF`, `PNG`, `JSON`) trên IPFS Pinata và kiểm thử phân quyền RBAC giữa Ví 1 và Ví 2.
- **Tab 3:** Xem Dashboard kết quả nghiên cứu Q1–Q3.
