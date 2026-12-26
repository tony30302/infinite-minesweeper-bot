# Infinite Minesweeper Auto-Solver

An offline screenshot-based solver for the Steam game **Infinite Minesweeper**.  
It uses computer vision, logic, CSP constraints, and probability — no API and no machine learning.

[繁體中文](README.zh-TW.md)

## Watch it play

This solver powers the daily videos on
**[Minesweeper ASMR](https://www.youtube.com/@InfiniteMinesweeperASMR)**:
no commentary, just crisp mouse clicks and an ever-expanding board.

More than **3.4 million tiles** have been opened so far.

Not AI. Just logic, constraints, and probability.

## Features and hotkeys

Launch `啟動輔助.bat` or run `python main.py`, then keep the game in the foreground.

- **`F3`** — Select the exploration direction from the main menu: free spiral, right, left, up, or down.
- **`F4`** — Fully automatic exploration:
  - Automatically adjusts zoom to the smallest readable range (`30–44px`)
  - Solves with single-cell logic and exact CSP constraints
  - Supports chording and automatically removes incorrect flags
  - Pans toward the frontier before guessing
  - Guesses only after at least two no-progress pans, and only when the lowest mine probability is `<= 22%`
  - Uses an outward spiral search when no frontier is visible
  - Avoids locked zones, dismisses unlock popups, and prevents Windows from sleeping
  - Saves long-run logs and error screenshots under `logs/`
  - **Hold `F9` or move the mouse manually by more than 35px to pause immediately**
- **`F5`** — Show or hide the screen overlay
- **`F6`** — Check the board, ignore old flags, open safe cells, and remove incorrect flags
- **`F7`** — Capture and recognize the board without clicking
- **`F8`** — Trust existing flags, open safe cells, and use chording
- **`F9`** — Emergency stop

## Installation and Usage (Windows)

1. Install Python 3 and select **Add Python to PATH** during installation.
2. Click **Code → Download ZIP** on GitHub, then extract the archive.
3. Right-click an empty area inside the project folder and select **Open in Terminal**.
4. Run:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

5. Start the game and keep it in the foreground.
6. Double-click `啟動輔助.bat`.

> You do not need to run `activate`. This avoids PowerShell execution-policy errors.

## Offline tests

```bash
.venv\Scripts\python.exe test_suite.py
```

## License

This project is licensed under the [MIT License](LICENSE).
