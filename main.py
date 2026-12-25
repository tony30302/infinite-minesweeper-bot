import argparse
import ctypes
from datetime import datetime
import os
import sys
import time
import winsound
import cv2
import keyboard
import mss
import numpy as np
import pyautogui
import pygetwindow as gw

from overlay import ROIOverlay, expand_roi, get_default_roi
from solver import best_guess_cell, find_bad_flags, find_frontier_cells, plan_fast_clicks, solve_board
from vision import EMPTY, draw_debug_overlay, has_popup, parse_board

pyautogui.PAUSE = 0.0
pyautogui.FAILSAFE = True


DIRECTION_MODES: list[tuple[str, str, tuple[float, float] | None]] = [
    ("spiral", "自由螺旋（四向探索）", None),
    ("right", "往右衝刺（優先向右推進）", (1.0, 0.0)),
    ("left", "往左衝刺（優先向左推進）", (-1.0, 0.0)),
    ("up", "往上衝刺（優先向上推進）", (0.0, -1.0)),
    ("down", "往下衝刺（優先向下推進）", (0.0, 1.0)),
]


def safe_click(x: int, y: int, button: str = "left", slow: bool = False):
    """Move to cell, hover briefly so the game registers target, click, then rest."""
    d = 0.045 if slow else 0.035
    pyautogui.moveTo(x, y, duration=d)
    time.sleep(d)
    pyautogui.click(x, y, button=button)
    time.sleep(d)


def find_drag_anchor(grid: np.ndarray, centers, ox: int, oy: int, action_roi: dict[str, int]) -> tuple[int, int]:
    """Find an EMPTY (or number) cell near the center of action_roi to safely start a drag."""
    acx = action_roi["left"] + action_roi["width"] / 2.0
    acy = action_roi["top"] + action_roi["height"] / 2.0
    best_empty = None
    best_num = None
    best_ed = 1e18
    best_nd = 1e18
    rows, cols = grid.shape
    for r in range(rows):
        for c in range(cols):
            val = int(grid[r, c])
            px, py = ox + centers[r][c][0], oy + centers[r][c][1]
            if not in_action_roi(px, py, action_roi):
                continue
            d = (px - acx) ** 2 + (py - acy) ** 2
            if val == EMPTY and d < best_ed:
                best_ed = d
                best_empty = (px, py)
            elif 1 <= val <= 8 and d < best_nd:
                best_nd = d
                best_num = (px, py)
    return best_empty or best_num or (int(acx), int(acy))


def safe_drag_camera(
    dir_x: float,
    dir_y: float,
    grid: np.ndarray,
    centers,
    ox: int,
    oy: int,
    action_roi: dict[str, int],
    step_px: int = 340,
):
    """
    Drag the camera toward (dir_x, dir_y) in world space (meaning mouse drags
    in the opposite direction: (-dir_x, -dir_y)).
    """
    norm = (dir_x ** 2 + dir_y ** 2) ** 0.5
    if norm < 1e-6:
        return
    ux, uy = dir_x / norm, dir_y / norm
    # Clamp start/end inside action_roi with padding
    pad = 20
    min_x = action_roi["left"] + pad
    max_x = action_roi["left"] + action_roi["width"] - pad
    min_y = action_roi["top"] + pad
    max_y = action_roi["top"] + action_roi["height"] - pad

    span_x = max(180.0, (max_x - min_x) * 0.85)
    span_y = max(180.0, (max_y - min_y) * 0.85)
    max_single = min(
        span_x / abs(ux) if abs(ux) > 1e-4 else 1e9,
        span_y / abs(uy) if abs(uy) > 1e-4 else 1e9,
    )

    remaining = float(step_px)
    first_leg = True
    while remaining > 20.0:
        if keyboard.is_pressed("f9"):
            return
        leg_px = min(remaining, max_single)
        remaining -= leg_px

        if first_leg:
            sx, sy = find_drag_anchor(grid, centers, ox, oy, action_roi)
            first_leg = False
        else:
            sx = action_roi["left"] + action_roi["width"] // 2
            sy = action_roi["top"] + action_roi["height"] // 2

        dx = int(-ux * leg_px)
        dy = int(-uy * leg_px)

        # Shift start if end would go outside action_roi
        if sx + dx < min_x:
            sx = min(max_x, min_x - dx)
        elif sx + dx > max_x:
            sx = max(min_x, max_x - dx)
        if sy + dy < min_y:
            sy = min(max_y, min_y - dy)
        elif sy + dy > max_y:
            sy = max(min_y, max_y - dy)

        ex = max(min_x, min(max_x, sx + dx))
        ey = max(min_y, min(max_y, sy + dy))

        pyautogui.moveTo(sx, sy, duration=0.05)
        time.sleep(0.04)
        pyautogui.mouseDown(button="left")
        time.sleep(0.05)
        pyautogui.moveTo(ex, ey, duration=0.30)
        time.sleep(0.05)
        pyautogui.mouseUp(button="left")
        time.sleep(0.20)


def find_game_window_rect():
    """Find the Infinite Minesweeper window bounding box, or return primary monitor."""
    for win in gw.getAllWindows():
        title = (win.title or "").lower()
        if "infinite" in title and "minesweeper" in title:
            if win.width > 200 and win.height > 200:
                return {
                    "left": win.left,
                    "top": win.top,
                    "width": win.width,
                    "height": win.height,
                }
    return None


def grab_screen(region=None) -> tuple[np.ndarray, int, int]:
    with mss.mss() as sct:
        target = region if region is not None else sct.monitors[1]
        shot = sct.grab(target)
        img = np.array(shot)[:, :, :3]  # BGRA -> BGR
        return img, target["left"], target["top"]


def is_popup_open_fast(capture_roi: dict[str, int]) -> bool:
    """Check capture_roi using has_popup (includes bounded gold-border check)."""
    img, _, _ = grab_screen(capture_roi)
    return has_popup(img)


def in_popup_zone(cx: int, cy: int, capture_roi: dict[str, int]) -> bool:
    cw, ch = capture_roi["width"], capture_roi["height"]
    return int(cw * 0.28) <= cx <= int(cw * 0.72) and int(ch * 0.25) <= cy <= int(ch * 0.78)


def in_action_roi(x: int, y: int, action_roi: dict[str, int]) -> bool:
    return (
        action_roi["left"] <= x <= action_roi["left"] + action_roi["width"]
        and action_roi["top"] <= y <= action_roi["top"] + action_roi["height"]
    )


def plan_roi_open_clicks(
    grid: np.ndarray,
    centers,
    ox: int,
    oy: int,
    action_roi: dict[str, int],
    safe_moves: list[tuple[int, int]],
    mine_moves: list[tuple[int, int]],
) -> tuple[list[tuple[int, int]], int]:
    """
    Use plan_fast_clicks to chord satisfied numbers inside action_roi and
    return (open_clicks, chord_count).
    """
    chord_cells, rem_safe = plan_fast_clicks(grid, safe_moves, mine_moves)
    in_roi_chords = [
        rc for rc in chord_cells
        if in_action_roi(ox + centers[rc[0]][rc[1]][0], oy + centers[rc[0]][rc[1]][1], action_roi)
    ]
    if len(in_roi_chords) < len(chord_cells):
        safe_set = set(safe_moves)
        rem_set = set(rem_safe)
        rows, cols = grid.shape
        dropped = set(chord_cells) - set(in_roi_chords)
        for r, c in dropped:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) in safe_set:
                        rem_set.add((nr, nc))
        rem_safe = sorted(rem_set)
    return in_roi_chords + rem_safe, len(in_roi_chords)


def run_once(
    action_roi: dict[str, int],
    capture_roi: dict[str, int],
    dry_run: bool = False,
    save_debug: bool = True,
    ignore_flags: bool = False,
) -> tuple[int, bytes]:
    img, ox, oy = grab_screen(capture_roi)

    if has_popup(img) and not dry_run:
        print("[偵測到彈窗] 自動按 Esc 關閉確認視窗")
        pyautogui.press("esc")
        time.sleep(0.25)
        return 1, b"popup"

    top_hud_margin = max(4, 52 - capture_roi["top"])
    grid, centers, tile_size = parse_board(img, top_margin=top_hud_margin, bottom_margin=4)
    sig = grid.tobytes()
    # In F6 mode, only unflag proven-safe bad flags inside action_roi
    bad_flags = find_bad_flags(grid) if ignore_flags else []
    bad_flags = [(r, c) for r, c in bad_flags if in_action_roi(ox + centers[r][c][0], oy + centers[r][c][1], action_roi)]
    if bad_flags and not dry_run:
        print(f"[發現錯旗] 拔除 {len(bad_flags)} 個確定安全的錯旗（僅取消旗子，不直接點開）")
        if save_debug:
            vis = draw_debug_overlay(img, grid, centers, tile_size, bad_flags, [])
            cv2.imwrite("debug_preview.png", vis)
        clicked = 0
        for r, c in bad_flags:
            if keyboard.is_pressed("f9"):
                return clicked, sig
            cx, cy = centers[r][c]
            safe_click(ox + cx, oy + cy, button="right")
            clicked += 1
        return clicked, sig

    safe_moves, mine_moves = solve_board(grid, ignore_flags=ignore_flags)
    safe_moves = [(r, c) for r, c in safe_moves if in_action_roi(ox + centers[r][c][0], oy + centers[r][c][1], action_roi)]
    mine_moves = [(r, c) for r, c in mine_moves if in_action_roi(ox + centers[r][c][0], oy + centers[r][c][1], action_roi)]

    # Click from center of action_roi outward
    acx = action_roi["left"] + action_roi["width"] / 2.0
    acy = action_roi["top"] + action_roi["height"] / 2.0
    dist_key = lambda rc: (ox + centers[rc[0]][rc[1]][0] - acx) ** 2 + (oy + centers[rc[0]][rc[1]][1] - acy) ** 2
    mine_moves.sort(key=dist_key)
    open_clicks, chord_count = plan_roi_open_clicks(grid, centers, ox, oy, action_roi, safe_moves, mine_moves)
    open_clicks.sort(key=dist_key)

    mode_str = "排雷檢查" if ignore_flags else "快速推圖"
    print(
        f"[掃描完成 - {mode_str}] 網格: {grid.shape[0]}x{grid.shape[1]} (格寬 {tile_size:.1f}px) | "
        f"安全格: {len(safe_moves)} (點數字x{chord_count}) | 確定地雷: {len(mine_moves)} | 錯旗: {len(bad_flags)}"
    )

    if save_debug:
        vis = draw_debug_overlay(img, grid, centers, tile_size, safe_moves, mine_moves)
        cv2.imwrite("debug_preview.png", vis)
        print("[預覽圖已儲存] debug_preview.png")

    if dry_run or (not open_clicks and not mine_moves):
        return 0, sig

    clicked = 0
    for r, c in mine_moves:
        if keyboard.is_pressed("f9"):
            print("[緊急停止] 偵測到 F9")
            return clicked, sig
        cx, cy = centers[r][c]
        if (in_popup_zone(cx, cy, capture_roi) or clicked % 3 == 0) and is_popup_open_fast(capture_roi):
            print("[點擊途中偵測到彈窗] 立即按 Esc 關閉並重新掃描")
            pyautogui.press("esc")
            time.sleep(0.25)
            return clicked + 1, b"popup"
        safe_click(ox + cx, oy + cy, button="right")
        clicked += 1

    # Left-click chorded numbers + remaining single safe cells
    for r, c in open_clicks:
        if keyboard.is_pressed("f9"):
            print("[緊急停止] 偵測到 F9")
            return clicked, sig
        cx, cy = centers[r][c]
        if (in_popup_zone(cx, cy, capture_roi) or clicked % 3 == 0) and is_popup_open_fast(capture_roi):
            print("[點擊途中偵測到彈窗] 立即按 Esc 關閉並重新掃描")
            pyautogui.press("esc")
            time.sleep(0.25)
            return clicked + 1, b"popup"
        safe_click(ox + cx, oy + cy, button="left")
        clicked += 1

    return clicked, sig


def solve_current_view(action_roi: dict[str, int], capture_roi: dict[str, int], ignore_flags: bool = False):
    """Keep solving current ROI view until no more 100% certain moves remain."""
    mode_name = "排雷檢查（忽視舊旗）" if ignore_flags else "快速推圖（先拔錯旗+炸開）"
    print(f"\n=== 開始解算 [{mode_name}]（按住 F9 可隨時中斷）===")
    total_clicks = 0
    prev_signature = None
    same_count = 0
    last_bot_pos = None
    for round_idx in range(1, 50):
        if keyboard.is_pressed("f9"):
            print("[緊急停止] 已中斷本輪")
            break
        if last_bot_pos is not None:
            cur_pos = pyautogui.position()
            if abs(cur_pos.x - last_bot_pos.x) > 25 or abs(cur_pos.y - last_bot_pos.y) > 25:
                print("=== 偵測到手動移動滑鼠，立即暫停並交還控制權 ===")
                break
        clicked, sig = run_once(action_roi, capture_roi, dry_run=False, save_debug=(round_idx == 1), ignore_flags=ignore_flags)
        if sig == prev_signature:
            same_count += 1
            if same_count >= 2:
                print("=== 連續兩輪盤面無變化（可能已解完或視窗未聚焦），暫停等待操作 ===")
                break
        else:
            same_count = 0
            prev_signature = sig

        total_clicks += clicked
        if clicked == 0:
            print("=== 目前視角已無 100% 確定的格子，暫停等待你拖曳到新區域 ===")
            break
        last_bot_pos = pyautogui.position()
        time.sleep(0.30)  # Wait for tile reveal/cascade animation
    try:
        winsound.Beep(400, 40)
    except Exception:
        pass
    print(f"本輪共完成 {total_clicks} 次操作。請拖曳視角後再繼續。")


def test_on_image(image_path: str, out_path: str = "test_output.png"):
    img = cv2.imread(image_path)
    if img is None:
        print(f"無法讀取圖片: {image_path}")
        sys.exit(1)
    grid, centers, tile_size = parse_board(img)
    safe_moves, mine_moves = solve_board(grid)
    vis = draw_debug_overlay(img, grid, centers, tile_size, safe_moves, mine_moves)
    cv2.imwrite(out_path, vis)
    print(
        f"[離線測試] 網格: {grid.shape[0]}x{grid.shape[1]} (格寬 {tile_size:.1f}px) | "
        f"安全格: {len(safe_moves)} | 確定地雷: {len(mine_moves)} | 已輸出: {out_path}"
    )


def ensure_auto_zoom(
    action_roi: dict[str, int],
    capture_roi: dict[str, int],
    target_min: float = 30.0,
    target_max: float = 44.0,
) -> bool:
    """
    Adjust zoom into the smallest cleanly-readable tile size range (30–44px).
    Returns False if interrupted by F9.
    """
    cx = action_roi["left"] + action_roi["width"] // 2
    cy = action_roi["top"] + action_roi["height"] // 2
    top_hud_margin = max(4, 52 - capture_roi["top"])
    last_dir = 0
    scrolled = False
    for _ in range(6):
        if keyboard.is_pressed("f9"):
            print("[緊急停止] 偵測到 F9")
            return False
        img, _, _ = grab_screen(capture_roi)
        _, _, ts = parse_board(img, top_margin=top_hud_margin, bottom_margin=4)
        if target_min <= ts <= target_max:
            print(f"[自動縮放] 目前格寬 {ts:.1f}px，已在最佳可讀範圍 ({target_min:.0f}–{target_max:.0f}px)")
            if scrolled:
                time.sleep(0.45)
            return True
        scroll_dir = -120 if ts > target_max else 120
        if last_dir != 0 and scroll_dir != last_dir:
            print(f"[自動縮放] 已接近目標邊界 (格寬 {ts:.1f}px)，停止微調避免來回震盪")
            if scrolled:
                time.sleep(0.45)
            return True
        last_dir = scroll_dir
        scrolled = True
        pyautogui.moveTo(cx, cy, duration=0.04)
        pyautogui.scroll(scroll_dir)
        time.sleep(0.32)
    if scrolled:
        time.sleep(0.45)
    img, _, _ = grab_screen(capture_roi)
    _, _, ts = parse_board(img, top_margin=top_hud_margin, bottom_margin=4)
    print(f"[自動縮放] 調整後格寬: {ts:.1f}px")
    return True


def auto_play(
    action_roi: dict[str, int],
    capture_roi: dict[str, int],
    max_seconds: float | None = None,
    ignore_flags: bool = True,
    direction_mode: str = "spiral",
):
    """
    Near-full-auto loop: solves all certain moves, pans camera toward active
    frontier when stuck, and makes lowest-probability guesses when needed.
    """
    mode_map = {k: (label, vec) for k, label, vec in DIRECTION_MODES}
    mode_label, rush_vec = mode_map.get(direction_mode, mode_map["spiral"])
    print(f"\n=== 啟動 [全自動探索模式 - {mode_label}]（按住 F9 或移動滑鼠可隨時中斷）===")
    if not ensure_auto_zoom(action_roi, capture_roi):
        return
    zoom_cooldown = 15
    start_time = time.time()
    search_dirs = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
    dir_idx = 0
    spiral_leg_len = 1
    spiral_leg_step = 0
    spiral_legs_done = 0
    no_progress_pans = 0
    total_clicks = 0
    prev_sig = None
    same_sig_count = 0
    last_bot_pos = None

    def next_spiral_dir() -> tuple[float, float]:
        nonlocal dir_idx, spiral_leg_len, spiral_leg_step, spiral_legs_done
        d = search_dirs[dir_idx % 4]
        spiral_leg_step += 1
        if spiral_leg_step >= spiral_leg_len:
            spiral_leg_step = 0
            dir_idx += 1
            spiral_legs_done += 1
            if spiral_legs_done % 2 == 0:
                spiral_leg_len += 1
        return d

    def reset_spiral():
        nonlocal dir_idx, spiral_leg_len, spiral_leg_step, spiral_legs_done
        dir_idx = 0
        spiral_leg_len = 1
        spiral_leg_step = 0
        spiral_legs_done = 0

    loop_idx = 0
    guess_count = 0
    consecutive_errors = 0
    bad_zoom_streak = 0
    void_pans = 0
    last_drag_dir = (1.0, 0.0)
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    def log_event(msg: str) -> None:
        try:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")
        except Exception:
            pass

    log_event("START auto_play")
    # Prevent Windows sleep / screen-off during long unattended runs
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ES_DISPLAY_REQUIRED = 0x00000002
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    except Exception:
        pass

    try:
        while True:
            if max_seconds is not None and (time.time() - start_time) >= max_seconds:
                print(f"=== 已達測試時間上限 ({max_seconds}s)，自動停止 ===")
                break
            if keyboard.is_pressed("f9"):
                print("[緊急停止] 偵測到 F9")
                break
            if last_bot_pos is not None:
                cur_pos = pyautogui.position()
                if abs(cur_pos.x - last_bot_pos.x) > 35 or abs(cur_pos.y - last_bot_pos.y) > 35:
                    print("=== 偵測到手動移動滑鼠，立即暫停 ===")
                    break

            loop_idx += 1
            try:
                img, ox, oy = grab_screen(capture_roi)
                if has_popup(img):
                    print("[偵測到彈窗] 自動按 Esc 關閉")
                    pyautogui.press("esc")
                    time.sleep(0.30)
                    last_bot_pos = pyautogui.position()
                    continue

                top_hud_margin = max(4, 52 - capture_roi["top"])
                grid, centers, tile_size = parse_board(img, top_margin=top_hud_margin, bottom_margin=4)

                has_numbers = bool(((grid >= 1) & (grid <= 8)).any())
                if zoom_cooldown > 0:
                    zoom_cooldown -= 1
                if has_numbers and (tile_size < 30.0 or tile_size > 52.0):
                    bad_zoom_streak += 1
                else:
                    bad_zoom_streak = 0
                if zoom_cooldown == 0 and bad_zoom_streak >= 2:
                    log_event(f"REZOOM trigger tile_size={tile_size:.1f}")
                    if not ensure_auto_zoom(action_roi, capture_roi):
                        break
                    bad_zoom_streak = 0
                    zoom_cooldown = 15
                    last_bot_pos = pyautogui.position()
                    continue

                bad_flags = find_bad_flags(grid) if ignore_flags else []
                bad_flags = [(r, c) for r, c in bad_flags if in_action_roi(ox + centers[r][c][0], oy + centers[r][c][1], action_roi)]

                safe_moves, mine_moves = solve_board(grid, ignore_flags=ignore_flags)
                safe_moves = [(r, c) for r, c in safe_moves if in_action_roi(ox + centers[r][c][0], oy + centers[r][c][1], action_roi)]
                mine_moves = [(r, c) for r, c in mine_moves if in_action_roi(ox + centers[r][c][0], oy + centers[r][c][1], action_roi)]

                if loop_idx == 1 or loop_idx % 20 == 0:
                    vis = draw_debug_overlay(img, grid, centers, tile_size, safe_moves, mine_moves)
                    cv2.imwrite("debug_preview.png", vis)

                if bad_flags:
                    print(f"[自動] 拔除錯旗: {len(bad_flags)}")
                    for r, c in bad_flags:
                        if keyboard.is_pressed("f9"):
                            return
                        cx, cy = centers[r][c]
                        safe_click(ox + cx, oy + cy, button="right", slow=True)
                        total_clicks += 1
                    no_progress_pans = 0
                    prev_sig = None
                    same_sig_count = 0
                    reset_spiral()
                    last_bot_pos = pyautogui.position()
                    time.sleep(0.45)
                    continue

                cur_sig = grid.tobytes()
                if cur_sig == prev_sig:
                    same_sig_count += 1
                else:
                    prev_sig = cur_sig
                    same_sig_count = 0

                if (safe_moves or mine_moves) and same_sig_count < 2:
                    acx = action_roi["left"] + action_roi["width"] / 2.0
                    acy = action_roi["top"] + action_roi["height"] / 2.0
                    dist_key = lambda rc: (ox + centers[rc[0]][rc[1]][0] - acx) ** 2 + (oy + centers[rc[0]][rc[1]][1] - acy) ** 2
                    mine_moves.sort(key=dist_key)
                    open_clicks, chord_count = plan_roi_open_clicks(grid, centers, ox, oy, action_roi, safe_moves, mine_moves)
                    open_clicks.sort(key=dist_key)
                    print(f"[自動] 格寬={tile_size:.1f}px | 安全格={len(safe_moves)} (點數字x{chord_count}) | 地雷={len(mine_moves)}")

                    mine_interrupted = False
                    for r, c in mine_moves:
                        if keyboard.is_pressed("f9"):
                            return
                        cx, cy = centers[r][c]
                        if is_popup_open_fast(capture_roi):
                            pyautogui.press("esc")
                            time.sleep(0.25)
                            mine_interrupted = True
                            break
                        safe_click(ox + cx, oy + cy, button="right", slow=True)
                        total_clicks += 1

                    if not mine_interrupted:
                        for r, c in open_clicks:
                            if keyboard.is_pressed("f9"):
                                return
                            cx, cy = centers[r][c]
                            if is_popup_open_fast(capture_roi):
                                pyautogui.press("esc")
                                time.sleep(0.25)
                                break
                            safe_click(ox + cx, oy + cy, button="left", slow=True)
                            total_clicks += 1

                    no_progress_pans = 0
                    reset_spiral()
                    last_bot_pos = pyautogui.position()
                    time.sleep(0.45)
                    continue

                # No 100% certain moves in action_roi -> decide whether to guess or pan
                frontier = find_frontier_cells(grid)
                acx = action_roi["left"] + action_roi["width"] / 2.0
                acy = action_roi["top"] + action_roi["height"] / 2.0

                # Only guess on low mine probability (<=15% anytime, or <=25% after >=2 pans)
                guess = best_guess_cell(grid, ignore_flags=ignore_flags)
                if guess is not None and in_action_roi(ox + centers[guess[0][0]][guess[0][1]][0], oy + centers[guess[0][0]][guess[0][1]][1], action_roi):
                    (gr, gc), prob = guess
                    if prob <= 0.15 or (no_progress_pans >= 2 and prob <= 0.25):
                        guess_count += 1
                        msg = f"[自動-機率猜測] 無確定解，點最低地雷機率格 ({gr},{gc}) prob={prob:.1%}"
                        print(msg)
                        log_event(msg)
                        cx, cy = centers[gr][gc]
                        safe_click(ox + cx, oy + cy, button="left", slow=True)
                        total_clicks += 1
                        no_progress_pans = 0
                        consecutive_errors = 0
                        last_bot_pos = pyautogui.position()
                        time.sleep(0.45)
                        continue

                # Cap spiral radius so it does not wander infinitely far into blank space
                if spiral_leg_len > 6:
                    reset_spiral()

                # Otherwise pan camera toward frontier (keeping overlap so we never overshoot into void)
                overlap_step = max(240, int(tile_size * 12))  # ~1.5 8x8 chunks, keeps >50% screen overlap
                if not has_numbers and not frontier:
                    void_pans += 1
                else:
                    void_pans = 0

                if void_pans >= 2:
                    # Overshot into pure void -> step back toward last known board
                    vx, vy = -last_drag_dir[0], -last_drag_dir[1]
                    step_px = overlap_step
                    print("[自動-防飛過頭] 偵測到連續空白區，往回退回前沿...")
                elif rush_vec is not None:
                    rx, ry = rush_vec
                    if frontier:
                        # Prefer frontier cells furthest along rush_vec (top 35%)
                        scored = sorted(
                            frontier,
                            key=lambda rc: (ox + centers[rc[0]][rc[1]][0]) * rx + (oy + centers[rc[0]][rc[1]][1]) * ry,
                            reverse=True,
                        )
                        top_k = scored[: max(1, len(scored) * 35 // 100)]
                        fx = sum(ox + centers[r][c][0] for r, c in top_k) / len(top_k)
                        fy = sum(oy + centers[r][c][1] for r, c in top_k) / len(top_k)
                        vx, vy = fx - acx, fy - acy
                        fdist = (vx ** 2 + vy ** 2) ** 0.5
                        proj = vx * rx + vy * ry
                        if fdist < 80 or proj < -40:
                            # If frontier is behind us or already centered, take a gentle forward step
                            vx, vy = rx, ry
                            step_px = overlap_step
                        else:
                            step_px = max(240, min(int(fdist), overlap_step))
                    else:
                        # Alternate slight side offsets if stuck repeatedly while keeping forward rush
                        if no_progress_pans % 4 == 2:
                            vx, vy = rx + (-ry * 0.45), ry + (rx * 0.45)
                        elif no_progress_pans % 4 == 3:
                            vx, vy = rx + (ry * 0.45), ry + (-rx * 0.45)
                        else:
                            vx, vy = rx, ry
                        step_px = overlap_step
                elif frontier:
                    fx = sum(ox + centers[r][c][0] for r, c in frontier) / len(frontier)
                    fy = sum(oy + centers[r][c][1] for r, c in frontier) / len(frontier)
                    vx, vy = fx - acx, fy - acy
                    fdist = (vx ** 2 + vy ** 2) ** 0.5
                    if fdist < 80:
                        vx, vy = next_spiral_dir()
                        step_px = overlap_step
                    else:
                        step_px = max(240, min(int(fdist), overlap_step))
                else:
                    vx, vy = next_spiral_dir()
                    step_px = overlap_step

                print(f"[自動-移動視角] 往 ({vx:+.0f}, {vy:+.0f}) 拖曳 {step_px}px（約 {step_px / max(1.0, tile_size):.1f} 格）...")
                safe_drag_camera(vx, vy, grid, centers, ox, oy, action_roi, step_px=step_px)
                if void_pans < 2:
                    last_drag_dir = (vx, vy)
                no_progress_pans += 1
                consecutive_errors = 0
                last_bot_pos = pyautogui.position()
                time.sleep(0.35)
            except pyautogui.FailSafeException:
                print("[緊急停止] 觸發滑鼠角落安全停止")
                log_event("STOP failsafe")
                break
            except Exception as exc:
                consecutive_errors += 1
                print(f"[容錯恢復 {consecutive_errors}/5] 單輪發生異常 ({exc})，1 秒後繼續...")
                log_event(f"ERROR ({consecutive_errors}/5): {exc}")
                if consecutive_errors >= 5:
                    err_img_path = os.path.join("logs", f"err_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                    try:
                        err_img, _, _ = grab_screen(capture_roi)
                        cv2.imwrite(err_img_path, err_img)
                        print(f"[安全停止] 連續異常達 5 次，已保存現場截圖: {err_img_path}")
                        log_event(f"STOP consecutive_errors=5 saved={err_img_path}")
                    except Exception:
                        print("[安全停止] 連續異常達 5 次，已停止")
                    break
                time.sleep(1.0)
    finally:
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        except Exception:
            pass

    elapsed = time.time() - start_time
    summary = f"=== 全自動模式結束，耗時 {elapsed:.1f}s，共執行 {total_clicks} 次點擊（猜測 {guess_count} 次） ==="
    print(summary)
    log_event(summary)


def main():
    parser = argparse.ArgumentParser(description="Infinite Minesweeper 半自動離線輔助工具")
    parser.add_argument("--test-image", type=str, help="對指定截圖進行離線辨識與解題測試（不點擊）")
    parser.add_argument("--out", type=str, default="test_output.png", help="測試預覽圖輸出路徑")
    parser.add_argument("--auto-test", type=float, default=0.0, help="自動試跑指定秒數後停止")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        choices=[m[0] for m in DIRECTION_MODES],
        help="F4 全自動探索方向模式",
    )
    args = parser.parse_args()

    if args.test_image:
        test_on_image(args.test_image, args.out)
        return

    action_roi = get_default_roi()
    capture_roi = expand_roi(action_roi, margin=65)

    if args.auto_test > 0:
        auto_play(action_roi, capture_roi, max_seconds=args.auto_test, ignore_flags=True, direction_mode=args.dir or "spiral")
        return

    mode_idx = 0
    if args.dir is not None:
        mode_idx = next((i for i, m in enumerate(DIRECTION_MODES) if m[0] == args.dir), 0)
    else:
        print("\n請選擇 [F4] 全自動推進方向（之後也可隨時按 F3 切換）：")
        for idx, (_, label, _) in enumerate(DIRECTION_MODES, start=1):
            print(f"  {idx}. {label}")
        try:
            choice = input("輸入編號 [1-5，直接按 Enter 預設 1]: ").strip()
            if choice in ("1", "2", "3", "4", "5"):
                mode_idx = int(choice) - 1
        except EOFError:
            pass

    overlay = ROIOverlay(action_roi, capture_roi)
    time.sleep(0.15)
    overlay.set_mode_label(DIRECTION_MODES[mode_idx][1])

    print("==============================================")
    print(" Infinite Minesweeper 半自動 / 全自動輔助工具")
    print(f" 操作框: X={action_roi['left']}, Y={action_roi['top']}, {action_roi['width']}x{action_roi['height']}")
    print(f" 辨識區: X={capture_roi['left']}, Y={capture_roi['top']}, {capture_roi['width']}x{capture_roi['height']}")
    print(f" 目前 F4 方向: {DIRECTION_MODES[mode_idx][1]}")
    print("----------------------------------------------")
    print(" [F3] 切換 F4 探索方向（螺旋 / 右 / 左 / 上 / 下）")
    print(" [F4] 全自動模式：解題＋自動移動視角＋低機率破局")
    print(" [F5] 隱藏 / 顯示螢幕上的雙層框")
    print(" [F6] 排雷檢查：忽視舊旗子、開安全格並拔除錯旗")
    print(" [F8] 純粹推圖：信任既有旗子、點擊安全格（支援點擊數字）")
    print(" [F7] 只看不點：截取辨識區畫面並輸出 debug_preview.png")
    print(" [F9] 緊急停止 / 退出程式")
    print("==============================================")

    while True:
        if keyboard.is_pressed("f9"):
            print("已按 F9，程式結束。")
            break
        if keyboard.is_pressed("f3"):
            mode_idx = (mode_idx + 1) % len(DIRECTION_MODES)
            cur_label = DIRECTION_MODES[mode_idx][1]
            overlay.set_mode_label(cur_label)
            print(f"[方向切換] 目前 F4 模式: {cur_label}")
            try:
                winsound.Beep(650, 40)
            except Exception:
                pass
            time.sleep(0.35)
        elif keyboard.is_pressed("f4"):
            auto_play(action_roi, capture_roi, ignore_flags=True, direction_mode=DIRECTION_MODES[mode_idx][0])
            time.sleep(0.4)
        elif keyboard.is_pressed("f5"):
            overlay.toggle()
            time.sleep(0.35)
        elif keyboard.is_pressed("f8"):
            solve_current_view(action_roi, capture_roi, ignore_flags=False)
            time.sleep(0.4)
        elif keyboard.is_pressed("f6"):
            solve_current_view(action_roi, capture_roi, ignore_flags=True)
            time.sleep(0.4)
        elif keyboard.is_pressed("f7"):
            run_once(action_roi, capture_roi, dry_run=True, save_debug=True, ignore_flags=True)
            time.sleep(0.4)
        time.sleep(0.05)


if __name__ == "__main__":
    main()
