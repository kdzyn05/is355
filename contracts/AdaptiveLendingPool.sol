// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts@5.0.2/token/ERC20/IERC20.sol";
import "@openzeppelin/contracts@5.0.2/access/AccessControl.sol";
import "@openzeppelin/contracts@5.0.2/utils/ReentrancyGuard.sol";

contract AdaptiveLendingPool is AccessControl, ReentrancyGuard {
    // =========================================================================
    // 1. ĐỊNH NGHĨA VAI TRÒ RBAC (Role-Based Access Control)
    // =========================================================================
    bytes32 public constant ADMIN_ROLE = keccak256("ADMIN_ROLE");
    bytes32 public constant ANALYST_ROLE = keccak256("ANALYST_ROLE");
    bytes32 public constant USER_ROLE = keccak256("USER_ROLE");

    // 3 nhóm mô hình lãi suất của Bài tập 09
    enum IRMMode { SINGLE_SLOPE, KINKED, ADAPTIVE_RLS_PID }

    IERC20 public immutable token;
    IRMMode public activeMode = IRMMode.ADAPTIVE_RLS_PID;

    // Trạng thái thanh khoản Pool
    uint256 public totalSupplied;
    uint256 public totalBorrowed;
    mapping(address => uint256) public suppliedBalance;
    mapping(address => uint256) public borrowedBalance;

    // Tham số kinh tế & IRM (đơn vị basis points: 10000 = 100%, 8000 = 80%, 600 = 6%)
    uint256 public constant BPS = 10000;
    uint256 public constant LTV_BPS = 9000;            // Tỷ lệ vay tối đa 90% (E-Mode)
    uint256 public constant U_OPTIMAL_BPS = 8000;      // Ngưỡng mục tiêu U* = 80%
    uint256 public constant RESERVE_FACTOR_BPS = 1000; // Phí dự trữ giao thức 10%

    // Tham số mô hình thích nghi (mặc định lấy từ kết quả tối ưu Câu hỏi 3)
    uint256 public adaptiveBaseRateBps = 600;   // 6.00%
    uint256 public adaptiveKpBps = 22000;       // Hệ số khuếch đại Kp = 2.20
    uint256 public adaptiveShiftBps = 0;        // Độ dịch chuyển mặt bằng lãi suất (Regime Shift)

    // =========================================================================
    // 2. KHO LƯU TRỮ METADATA & CID IPFS CÓ PHÂN QUYỀN RBAC
    // =========================================================================
    struct IPFSDocument {
        string title;
        string docType;          // "PDF", "PNG", "JSON"
        string cid;              // IPFS CID từ Pinata
        string encryptedAesKey;  // Khóa AES đã mã hóa bằng RSA (hex/base64)
        bytes32 requiredRole;    // Vai trò tối thiểu được phép truy xuất
        address uploader;
        uint256 timestamp;
    }

    IPFSDocument[] private documents;

    // Events ghi log minh bạch trên Blockchain
    event Supplied(address indexed user, uint256 amount, uint256 newUtilizationBps);
    event Borrowed(address indexed user, uint256 amount, uint256 newUtilizationBps);
    event Repaid(address indexed user, uint256 amount, uint256 newUtilizationBps);
    event Withdrawn(address indexed user, uint256 amount, uint256 newUtilizationBps);
    event IRMUpdated(IRMMode mode, uint256 baseRateBps, uint256 kpBps, uint256 shiftBps);
    event DocumentStored(uint256 indexed docId, string title, string docType, bytes32 requiredRole);

    constructor(address _tokenAddress) {
        require(_tokenAddress != address(0), "Dia chi token khong hop le");
        token = IERC20(_tokenAddress);

        // Cấp toàn quyền khởi tạo cho người triển khai contract
        _grantRole(DEFAULT_ADMIN_ROLE, msg.sender);
        _grantRole(ADMIN_ROLE, msg.sender);
        _grantRole(ANALYST_ROLE, msg.sender);
        _grantRole(USER_ROLE, msg.sender);
    }

    // =========================================================================
    // 3. TÍNH TOÁN UTILIZATION & 3 MÔ HÌNH LÃI SUẤT ON-CHAIN
    // =========================================================================
    function getAvailableLiquidity() public view returns (uint256) {
        return totalSupplied > totalBorrowed ? totalSupplied - totalBorrowed : 0;
    }

    function getUtilizationBps() public view returns (uint256) {
        if (totalSupplied == 0) return 0;
        return (totalBorrowed * BPS) / totalSupplied;
    }

    function getBorrowRateBps() public view returns (uint256) {
        uint256 u = getUtilizationBps();

        // 1. Single-slope: r = 2% + 15% * U
        if (activeMode == IRMMode.SINGLE_SLOPE) {
            return 200 + (u * 1500) / BPS;
        }

        // 2. Kinked / Two-slope (Aave V3): phẳng dưới 80%, dốc gắt sau 80%
        if (activeMode == IRMMode.KINKED) {
            if (u <= U_OPTIMAL_BPS) {
                return 200 + (u * 400) / U_OPTIMAL_BPS;
            } else {
                uint256 excess = u - U_OPTIMAL_BPS;
                return 600 + (excess * 6500) / (BPS - U_OPTIMAL_BPS);
            }
        }

        // 3. Adaptive RLS/PID Model: tự điều chỉnh quanh U* + lớp bảo vệ trên 90%
        uint256 base = adaptiveBaseRateBps + adaptiveShiftBps;
        if (u >= U_OPTIMAL_BPS) {
            uint256 err = u - U_OPTIMAL_BPS;
            uint256 rate = base + (err * adaptiveKpBps) / BPS;
            if (u > 9000) {
                rate += ((u - 9000) * 22000) / BPS; // Lớp bảo vệ chống cạn thanh khoản > 90%
            }
            return rate > 9500 ? 9500 : rate; // Trần an toàn 95%
        } else {
            uint256 errDown = U_OPTIMAL_BPS - u;
            uint256 discount = (errDown * 500) / U_OPTIMAL_BPS;
            return base > discount + 100 ? base - discount : 100; // Sàn 1%
        }
    }

    function getSupplyRateBps() public view returns (uint256) {
        uint256 borrowRate = getBorrowRateBps();
        uint256 u = getUtilizationBps();
        return (borrowRate * u * (BPS - RESERVE_FACTOR_BPS)) / (BPS * BPS);
    }

    // =========================================================================
    // 4. NGHIỆP VỤ LENDING CORE (TÍCH HỢP ERC-20 & RÀNG BUỘC LOGIC)
    // =========================================================================
    function supply(uint256 amount) external nonReentrant {
        require(amount > 0, "So tien gui phai lon hon 0");
        require(token.transferFrom(msg.sender, address(this), amount), "Chuyen token that bai (chua approve?)");

        suppliedBalance[msg.sender] += amount;
        totalSupplied += amount;
        emit Supplied(msg.sender, amount, getUtilizationBps());
    }

    function borrow(uint256 amount) external nonReentrant {
        require(amount > 0, "So tien vay phai lon hon 0");
        // Ràng buộc 1: Thanh khoản khả dụng trong Pool
        require(getAvailableLiquidity() >= amount, "Pool khong du thanh khoan kha dung");
        // Ràng buộc 2: Tỷ lệ vay trên tài sản thế chấp (LTV <= 90%)
        uint256 maxBorrow = (suppliedBalance[msg.sender] * LTV_BPS) / BPS;
        require(borrowedBalance[msg.sender] + amount <= maxBorrow, "Vuot han muc LTV (toi da 90% tai san gui)");

        borrowedBalance[msg.sender] += amount;
        totalBorrowed += amount;
        require(token.transfer(msg.sender, amount), "Giai ngan token that bai");
        emit Borrowed(msg.sender, amount, getUtilizationBps());
    }

    function repay(uint256 amount) external nonReentrant {
        require(amount > 0, "So tien tra phai lon hon 0");
        require(borrowedBalance[msg.sender] >= amount, "So tien tra vuot qua du no hien tai");
        require(token.transferFrom(msg.sender, address(this), amount), "Chuyen token tra no that bai");

        borrowedBalance[msg.sender] -= amount;
        totalBorrowed -= amount;
        emit Repaid(msg.sender, amount, getUtilizationBps());
    }

    function withdraw(uint256 amount) external nonReentrant {
        require(amount > 0, "So tien rut phai lon hon 0");
        require(suppliedBalance[msg.sender] >= amount, "So du gui khong du");
        require(getAvailableLiquidity() >= amount, "Pool dang cang thang thanh khoan, khong the rut");

        // Ràng buộc 3: Sau khi rút, phần tài sản còn lại vẫn phải đảm bảo ngưỡng LTV cho khoản nợ hiện có
        uint256 remainingSupply = suppliedBalance[msg.sender] - amount;
        require(borrowedBalance[msg.sender] <= (remainingSupply * LTV_BPS) / BPS, "Khong the rut vi vi pham ty le the chap LTV");

        suppliedBalance[msg.sender] = remainingSupply;
        totalSupplied -= amount;
        require(token.transfer(msg.sender, amount), "Chuyen token rut tien that bai");
        emit Withdrawn(msg.sender, amount, getUtilizationBps());
    }

    // =========================================================================
    // 5. QUẢN TRỊ MÔ HÌNH LÃI SUẤT & PHÂN QUYỀN RBAC
    // =========================================================================
    function switchIRM(IRMMode _newMode) external onlyRole(ANALYST_ROLE) {
        activeMode = _newMode;
        emit IRMUpdated(activeMode, adaptiveBaseRateBps, adaptiveKpBps, adaptiveShiftBps);
    }

    function updateAdaptiveParams(
        uint256 _baseRateBps,
        uint256 _kpBps,
        uint256 _shiftBps
    ) external onlyRole(ANALYST_ROLE) {
        require(_baseRateBps >= 100 && _baseRateBps <= 3000, "Base rate phai trong khoang 1% - 30%");
        require(_kpBps <= 50000, "He so Kp vuot gioi han an toan");
        require(_shiftBps <= 3000, "Regime shift vuot gioi han an toan");

        adaptiveBaseRateBps = _baseRateBps;
        adaptiveKpBps = _kpBps;
        adaptiveShiftBps = _shiftBps;
        emit IRMUpdated(activeMode, adaptiveBaseRateBps, adaptiveKpBps, adaptiveShiftBps);
    }

    function assignUserRole(address account, bytes32 role) external onlyRole(ADMIN_ROLE) {
        _grantRole(role, account);
    }

    // =========================================================================
    // 6. QUẢN LÝ TÀI LIỆU IPFS (PDF/PNG/JSON) KÈM KIỂM SOÁT TRUY CẬP RBAC
    // =========================================================================
    function addDocument(
        string calldata _title,
        string calldata _docType,
        string calldata _cid,
        string calldata _encryptedAesKey,
        bytes32 _requiredRole
    ) external onlyRole(ANALYST_ROLE) returns (uint256) {
        require(bytes(_cid).length > 0, "CID IPFS khong duoc rong");
        documents.push(IPFSDocument({
            title: _title,
            docType: _docType,
            cid: _cid,
            encryptedAesKey: _encryptedAesKey,
            requiredRole: _requiredRole,
            uploader: msg.sender,
            timestamp: block.timestamp
        }));
        uint256 docId = documents.length - 1;
        emit DocumentStored(docId, _title, _docType, _requiredRole);
        return docId;
    }

    function getDocumentCount() external view returns (uint256) {
        return documents.length;
    }

    // Xem danh sách công khai (không lộ CID và khóa mã hóa)
    function getDocumentMeta(uint256 docId) external view returns (
        string memory title,
        string memory docType,
        bytes32 requiredRole,
        address uploader,
        uint256 timestamp
    ) {
        require(docId < documents.length, "Tai lieu khong ton tai");
        IPFSDocument storage d = documents[docId];
        return (d.title, d.docType, d.requiredRole, d.uploader, d.timestamp);
    }

    // Truy xuất CID & Khóa giải mã: BẮT BUỘC đúng vai trò RBAC trên Blockchain
    function getDocumentSecret(uint256 docId) external view returns (
        string memory cid,
        string memory encryptedAesKey
    ) {
        require(docId < documents.length, "Tai lieu khong ton tai");
        IPFSDocument storage d = documents[docId];
        require(
            hasRole(d.requiredRole, msg.sender) || hasRole(DEFAULT_ADMIN_ROLE, msg.sender),
            "RBAC: Vi cua ban khong du quyen truy xuat tai nguyen IPFS nay"
        );
        return (d.cid, d.encryptedAesKey);
    }
}