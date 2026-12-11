// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts@5.0.2/token/ERC20/ERC20.sol";

contract MockUSDC is ERC20 {
    uint256 public constant MAX_FAUCET = 100_000 * 1e18;

    constructor() ERC20("Mock USD Coin", "mUSDC") {
        // Cấp sẵn 1,000,000 mUSDC cho ví deploy để nạp thanh khoản ban đầu
        _mint(msg.sender, 1_000_000 * 1e18);
    }

    // Nghiệp vụ 1 của Token: Cấp token test (Faucet) có ràng buộc giới hạn
    function faucet(uint256 amount) external {
        require(amount > 0 && amount <= MAX_FAUCET, "So luong faucet tu 1 den 100,000 mUSDC");
        _mint(msg.sender, amount);
    }
}