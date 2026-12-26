# Infinite Minesweeper 離線輔助工具

專為 Steam 遊戲 **Infinite Minesweeper** 設計的離線視覺辨識與自動／半自動解題工具（零 API、純本地執行）。

[English](README.md)

## Watch it play

This solver powers the daily videos on
**[Minesweeper ASMR](https://www.youtube.com/@InfiniteMinesweeperASMR)**:
no commentary, just crisp mouse clicks and an ever-expanding board.
More than **3.4 million tiles** have been opened so far.

Not AI. Just logic, constraints, and probability.

## 功能與熱鍵

啟動 `啟動輔助.bat`（或 `python main.py`）後，將遊戲保持在前景即可使用以下熱鍵：

- **`F1`**：強制重新執行 10 幀多幀中位數裝置校準並更新 `calibration_profiles.json`
- **`F2`**：切換 `F4` 速度倍率（`0.75x` / `1x` / `1.25x` / `1.5x`，預設 `1x`）
- **`F3`**：切換 `F4` 探索方向（自由螺旋 / 往右衝刺 / 往左衝刺 / 往上衝刺 / 往下衝刺），啟動時亦可從選單選擇
- **`F4` 全自動探索模式**：
  - 依視窗大小與 ROI 載入／建立裝置校準檔，鎖定 `tile_size`（每幀僅在 1 格內估計 phase `x0, y0`），僅連續 10 幀穩定漂移 >5% 才重新校準
  - `UNKNOWN` 遮擋保護：無法分類格、鎖區文字（含凸出 chunk 外部）與橫向文字帶向外擴大至少 1 格皆標為 `UNKNOWN`，不點擊且跳過鄰近約束
  - 單人邏輯 + CSP 精確求解，支援點擊數字（Chording）一次開多格與自動拔除錯旗
  - 正常平移為 `6–8` 格（約 7 格）；進空白區**第一幀立即**往反方向退回 50%（最多 3 次退回 + 4 步 4 格小螺旋），退回與無特徵期間凍結 `tile_size`
  - 僅在連續平移 ≥2 次無進展時猜測：一般前沿上限 `<= 22%`，只有完全被包圍且不接觸畫面邊緣／ROI 邊界／`UNKNOWN` 的孤立小區塊才放寬至 `<= 50%`
  - 自動偵測鎖區並點擊未開格按 `Use ticket` 使用鑰匙解鎖（無鑰匙時退回 `Esc`）、防止 Windows 休眠，並將長跑紀錄與現場快照存於 `logs/`
  - **隨時按住 `F9` 或手動移動滑鼠超過 35px 立即暫停**
- **`F5`**：隱藏 / 顯示螢幕雙層框（操作區 / 辨識區）
- **`F6`**：排雷檢查（忽視舊旗子、開安全格並拔除錯旗）
- **`F7`**：截圖測試（僅辨識並輸出預覽圖，不點擊）
- **`F8`**：純粹推圖（信任既有旗子、點擊安全格並支援點擊數字）
- **`F9`**：緊急停止

## 安裝與啟動（Windows）

1. 安裝 Python 3，安裝時勾選 **Add Python to PATH**
2. 按 GitHub 的 **Code → Download ZIP**，解壓縮
3. 在專案資料夾空白處按右鍵，選 **在終端機中開啟**
4. 執行：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

5. 開啟遊戲並保持在前景
6. 雙擊 `啟動輔助.bat`

> 不需要執行 `activate`，可避免 PowerShell 執行原則阻擋。

## 離線測試

```bash
.venv\Scripts\python.exe test_suite.py
```

## 授權條款

本專案採用 [MIT License](LICENSE)。
