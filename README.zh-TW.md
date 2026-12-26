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

- **`F3`**：在主選單切換 `F4` 探索方向（自由螺旋 / 往右衝刺 / 往左衝刺 / 往上衝刺 / 往下衝刺），啟動時亦可從選單選擇
- **`F4` 全自動探索模式**：
  - 自動單向調整縮放至最小可讀區間（`30–44px`）
  - 單人邏輯 + CSP 精確求解，支援點擊數字（Chording）一次開多格與自動拔除錯旗
  - 無 100% 確定解時，優先朝前沿拖曳視角；僅在連續平移至少兩次仍無進展，且最低地雷機率 `<= 22%` 時，才謹慎猜測破局
  - 找不到前沿時啟動向外螺旋搜尋（每次移動約 3.5 個 8×8 分區，支援分段拖曳）
  - 自動閃避鎖定區、按 `Esc` 關閉解鎖彈窗、防止 Windows 休眠，並將長跑紀錄與異常現場快照存於 `logs/`
  - **隨時按住 `F9` 或手動移動滑鼠超過 35px 立即暫停**
- **`F5`**：隱藏 / 顯示螢幕雙層框（操作區 / 辨識區）
- **`F6`**：排雷檢查（忽視舊旗子、開安全格並拔除錯旗）
- **`F7`**：截圖測試（僅辨識並輸出預覽圖，不點擊）
- **`F8`**：純粹推圖（信任既有旗子、點擊安全格並支援點擊數字）
- **`F9`**：緊急停止

## 環境需求與安裝

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

直接執行 `啟動輔助.bat` 或 `.venv\Scripts\python.exe main.py` 即可。

## 離線測試

```bash
.venv\Scripts\python.exe test_suite.py
```

## 授權條款

本專案採用 [MIT License](LICENSE)。
