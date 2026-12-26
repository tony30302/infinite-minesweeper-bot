import argparse
import ctypes
from dataclasses import dataclass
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

from calibration import calibrate_device, load_calibration_profile
from overlay import ROIOverlay, expand_roi, get_default_roi
from solver import (
    best_guess_cell,
    find_bad_flags,
    find_frontier_cells,
    is_isolated_interior_pocket,
    plan_fast_clicks,
    solve_board,
)
from vision import EMPTY, UNKNOWN, classify_cell, draw_debug_overlay, find_popup_use_ticket_pos, find_tile_size, has_popup, parse_board

pyautogui.PAUSE = 0.0
pyautogui.FAILSAFE = True


DIRECTION_MODES: list[tuple[str, str, tuple[float, float] | None]] = [
    ("spiral", "自由螺旋（四向探索）", None),
    ("right", "往右衝刺（優先向右推進）", (1.0, 0.0)),
    ("left", "往左衝刺（優先向左推進）", (-1.0, 0.0)),
    ("up", "往上衝刺（優先向上推進）", (0.0, -1.0)),
    ("down", "往下衝刺（優先向下推進）", (0.0, 1.0)),
]

SPEED_PRESETS: list[float] = [0.75, 1.0, 1.25, 1.5]


@dataclass
class AutoPlayState:
    """Tracks locked tile_size, raw drift health, relative camera, and void recovery."""

    last_valid_tile_size: float | None = None
    camera: tuple[float, float] = (0.0, 0.0)
    last_valid_camera: tuple[float, float] = (0.0, 0.0)
    last_valid_loop: int = 0
    valid_anchor_streak: int = 0
    void_pans: int = 0
    void_backtrack_count: int = 0
    void_spiral_count: int = 0
    bad_zoom_streak: int = 0
    last_bad_zoom_ts: float | None = None
    zoom_cooldown: int = 15
    no_progress_pans: int = 0
    void_hits_here: int = 0

    def check_raw_health(
        self, raw_ts: float, has_features: bool, in_void: bool
    ) -> tuple[float, bool, str | None]:
        """
        Health-check raw_ts against locked last_valid_tile_size.
        Never overwrites locked tile_size directly!
        Only triggers recalibration after >=10 consecutive feature-rich frames
        with >5% drift (rejecting ~2x/~0.5x period jumps and void/featureless frames).
        Returns (locked_ts, should_recalibrate, reason_msg).
        """
        locked = self.last_valid_tile_size if self.last_valid_tile_size is not None else raw_ts
        if in_void or not has_features:
            self.bad_zoom_streak = 0
            self.last_bad_zoom_ts = None
            return locked, False, ("FROZEN_NO_FEATURES" if self.last_valid_tile_size is not None else None)

        if self.last_valid_tile_size is not None:
            diff_ratio = abs(raw_ts - self.last_valid_tile_size) / max(1.0, self.last_valid_tile_size)
            ratio = raw_ts / max(1.0, self.last_valid_tile_size)
            if (0.42 <= ratio <= 0.60) or (1.70 <= ratio <= 2.30) or diff_ratio > 0.25:
                self.bad_zoom_streak = 0
                self.last_bad_zoom_ts = None
                return (
                    locked,
                    False,
                    f"REJECT_JUMP old={locked:.1f} raw={raw_ts:.1f} diff={diff_ratio:.0%}",
                )
            if diff_ratio > 0.05:
                if self.last_bad_zoom_ts is None or abs(raw_ts - self.last_bad_zoom_ts) <= 2.5:
                    self.bad_zoom_streak += 1
                else:
                    self.bad_zoom_streak = 1
                self.last_bad_zoom_ts = raw_ts
                should_recal = self.zoom_cooldown == 0 and self.bad_zoom_streak >= 10
                return locked, should_recal, f"DRIFT raw={raw_ts:.1f} locked={locked:.1f} streak={self.bad_zoom_streak}/10"

        self.bad_zoom_streak = 0
        self.last_bad_zoom_ts = None
        return locked, False, None

    def try_update_anchor(
        self, loop_idx: int, has_features: bool, has_interior_frontier: bool
    ) -> bool:
        """
        Reset camera anchor and void recovery counters only when board has
        sufficient features AND interior frontier for 2 consecutive frames.
        """
        if has_features and has_interior_frontier:
            self.valid_anchor_streak += 1
            if self.valid_anchor_streak >= 2:
                self.camera = (0.0, 0.0)
                self.last_valid_camera = (0.0, 0.0)
                self.last_valid_loop = loop_idx
                self.void_pans = 0
                self.void_backtrack_count = 0
                self.void_spiral_count = 0
                return True
        else:
            self.valid_anchor_streak = 0
        return False

    def record_drag(self, moved_x: float, moved_y: float) -> None:
        self.camera = (self.camera[0] + moved_x, self.camera[1] + moved_y)

    def plan_void_recovery_move(self, active_ts: float) -> tuple[str, tuple[float, float] | None, int]:
        """
        Immediate bounded void recovery:
        - 1st backtrack: 50% of (last_valid_camera - camera)
        - 2nd & 3rd backtracks: remaining distance toward last_valid_camera
        - Then up to 4 small 4-tile spiral steps, then stop.
        """
        if self.void_backtrack_count < 3:
            self.void_backtrack_count += 1
            bx = self.last_valid_camera[0] - self.camera[0]
            by = self.last_valid_camera[1] - self.camera[1]
            bdist = (bx ** 2 + by ** 2) ** 0.5
            if bdist >= 40.0:
                if self.void_backtrack_count == 1:
                    step_px = max(100, int(round(bdist * 0.50)))
                else:
                    step_px = min(int(round(bdist)), max(180, int(active_ts * 8)))
                return "backtrack", (bx, by), step_px

        if self.void_spiral_count < 4:
            small_dirs = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
            vec = small_dirs[self.void_spiral_count % 4]
            self.void_spiral_count += 1
            step_px = max(140, int(active_ts * 4))
            return "spiral", vec, step_px

        return "stop", None, 0


def has_interior_frontier_cells(grid: np.ndarray, frontier: list[tuple[int, int]]) -> bool:
    """Return True if at least 2 frontier cells are inside the board (not edge-clipped)."""
    rows, cols = grid.shape
    interior = [
        (r, c) for r, c in frontier
        if 3 <= r <= rows - 4 and 3 <= c <= cols - 4
    ]
    return len(interior) >= 2


def safe_click(x: int, y: int, button: str = "left", slow: bool = False, speed_mult: float = 1.0):
    """Move to cell, hover (>=0.02s) so the game registers target, click, then rest."""
    base = 0.045 if slow else 0.035
    d = max(0.02, base / max(0.5, speed_mult))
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
    speed_mult: float = 1.0,
) -> tuple[float, float]:
    """
    Drag the camera toward (dir_x, dir_y) in world space (meaning mouse drags
    in the opposite direction: (-dir_x, -dir_y)).
    Returns actual world-space displacement (moved_x, moved_y).
    """
    norm = (dir_x ** 2 + dir_y ** 2) ** 0.5
    if norm < 1e-6:
        return (0.0, 0.0)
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

    total_moved_x = 0.0
    total_moved_y = 0.0
    remaining = float(step_px)
    first_leg = True
    drag_dur = max(0.15, 0.30 / max(0.5, speed_mult))
    post_wait = max(0.10, 0.20 / max(0.5, speed_mult))
    while remaining > 20.0:
        if keyboard.is_pressed("f9"):
            return (total_moved_x, total_moved_y)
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
        pyautogui.moveTo(ex, ey, duration=drag_dur)
        time.sleep(0.05)
        pyautogui.mouseUp(button="left")
        time.sleep(post_wait)

        total_moved_x += float(sx - ex)
        total_moved_y += float(sy - ey)
    return (total_moved_x, total_moved_y)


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


def handle_popup_unlock(capture_roi: dict[str, int], img: np.ndarray | None = None, attempts: int = 0) -> bool:
    """
    If a Zone Unlock Ticket popup is open, click 'Use ticket' to unlock it
    automatically (falls back to Esc only if repeated ticket clicks fail).
    Returns True if a popup was handled.
    """
    if img is None:
        img, ox, oy = grab_screen(capture_roi)
    else:
        ox, oy = capture_roi["left"], capture_roi["top"]
    pos = find_popup_use_ticket_pos(img)
    if pos is None:
        return False
    if attempts < 2:
        bx, by = ox + pos[0], oy + pos[1]
        print("[偵測到解鎖彈窗] 自動點擊 Use ticket 使用鑰匙解鎖")
        safe_click(bx, by, button="left", slow=True)
    else:
        print("[解鎖彈窗未關閉] 改按 Esc 關閉")
        pyautogui.press("esc")
    time.sleep(0.35)
    return True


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


def build_ordered_click_plan(
    grid: np.ndarray,
    centers,
    ox: int,
    oy: int,
    action_roi: dict[str, int],
    safe_moves: list[tuple[int, int]],
    mine_moves: list[tuple[int, int]],
    prio_key=None,
) -> tuple[list[tuple[tuple[int, int], str]], int]:
    """
    Order clicks so safe cells open FIRST (never batch-flagging all deduced
    mines before opening any safe cells):
    1. Direct single safe cells (left-click)
    2. For each chord number: right-click only its required mines, then left-click chord
    3. Any remaining non-chord deduced mines (right-click)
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
        for r, c in set(chord_cells) - set(in_roi_chords):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) in safe_set:
                        rem_set.add((nr, nc))
        rem_safe = sorted(rem_set)

    if prio_key is not None:
        rem_safe = sorted(rem_safe, key=prio_key)
        in_roi_chords = sorted(in_roi_chords, key=prio_key)
        mine_moves = sorted(mine_moves, key=prio_key)

    actions: list[tuple[tuple[int, int], str]] = [(rc, "left") for rc in rem_safe]
    mine_set = set(mine_moves)
    flagged_done: set[tuple[int, int]] = set()
    rows, cols = grid.shape

    for cr, cc in in_roi_chords:
        req_mines = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) in mine_set and (nr, nc) not in flagged_done:
                    req_mines.append((nr, nc))
        if prio_key is not None:
            req_mines.sort(key=prio_key)
        for m_rc in req_mines:
            actions.append((m_rc, "right"))
            flagged_done.add(m_rc)
        actions.append(((cr, cc), "left"))

    for m_rc in mine_moves:
        if m_rc not in flagged_done:
            actions.append((m_rc, "right"))

    return actions, len(in_roi_chords)


def run_once(
    action_roi: dict[str, int],
    capture_roi: dict[str, int],
    dry_run: bool = False,
    save_debug: bool = True,
    ignore_flags: bool = False,
) -> tuple[int, bytes]:
    img, ox, oy = grab_screen(capture_roi)

    if has_popup(img) and not dry_run:
        handle_popup_unlock(capture_roi, img=img)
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
            handle_popup_unlock(capture_roi)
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
            handle_popup_unlock(capture_roi)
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


def run_calibration_flow(
    action_roi: dict[str, int],
    capture_roi: dict[str, int],
    force: bool = False,
) -> dict | None:
    """Load matching device profile, or zoom + calibrate 10 frames and save."""
    win_rect = find_game_window_rect()
    if not force:
        prof = load_calibration_profile(win_rect, capture_roi)
        if prof is not None:
            try:
                mismatch_ts: list[float] = []
                for idx in range(3):
                    img, _, _ = grab_screen(capture_roi)
                    raw_ts, _, _ = find_tile_size(img)
                    if 24.0 <= raw_ts <= 70.0 and abs(raw_ts - prof["tile_size"]) / max(1.0, prof["tile_size"]) > 0.05:
                        mismatch_ts.append(raw_ts)
                    if idx < 2:
                        time.sleep(0.08)
                if len(mismatch_ts) >= 2:
                    med_raw = float(np.median(mismatch_ts))
                    print(
                        f"[裝置校準] 3 幀中有 {len(mismatch_ts)} 幀縮放 ({med_raw:.1f}px) 與設定檔 ({prof['tile_size']:.1f}px) 不符，自動重新校準..."
                    )
                    prof = None
            except Exception:
                pass
        if prof is not None:
            print(f"[裝置校準] 載入既有設定檔: locked_ts={prof['tile_size']:.2f}px (score={prof.get('score', 0):.2f})")
            return prof

    print("[裝置校準] 執行 10 幀多幀中位數校準...")
    if not ensure_auto_zoom(action_roi, capture_roi):
        return None
    prof = calibrate_device(
        action_roi=action_roi,
        capture_roi=capture_roi,
        win_rect=win_rect,
        grab_fn=grab_screen,
        parse_fn=parse_board,
        find_raw_ts_fn=find_tile_size,
        frontier_fn=find_frontier_cells,
        n_frames=10,
    )
    print(f"[裝置校準完成] locked_ts={prof['tile_size']:.2f}px | score={prof['score']:.2f} | dpi={prof['dpi_scale']}")
    return prof


def auto_play(
    action_roi: dict[str, int],
    capture_roi: dict[str, int],
    max_seconds: float | None = None,
    ignore_flags: bool = True,
    direction_mode: str = "spiral",
    speed_mult: float = 1.0,
    force_recalibrate: bool = False,
):
    """
    Near-full-auto loop: uses locked calibration tile_size, masks UNKNOWN text/occlusions,
    pans 6-8 tiles with immediate 1st-void 50% backtrack, and isolates 50% guesses.
    """
    mode_map = {k: (label, vec) for k, label, vec in DIRECTION_MODES}
    mode_label, rush_vec = mode_map.get(direction_mode, mode_map["spiral"])
    print(f"\n=== 啟動 [全自動探索模式 - {mode_label} | 速度 {speed_mult:.2g}x]（按住 F9 或移動滑鼠可隨時中斷）===")

    prof = run_calibration_flow(action_roi, capture_roi, force=force_recalibrate)
    if prof is None:
        return

    state = AutoPlayState(last_valid_tile_size=float(prof["tile_size"]))
    start_time = time.time()
    search_dirs = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
    dir_idx = 0
    spiral_leg_len = 1
    spiral_leg_step = 0
    spiral_legs_done = 0
    total_clicks = 0
    prev_sig = None
    same_sig_count = 0
    prev_unknown_count = 0
    unknown_spike_paused = False
    popup_attempts = 0
    unlock_cooldown = 0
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
    stop_reason = "completed"
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    def log_event(msg: str) -> None:
        try:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")
        except Exception:
            pass

    log_event(
        f"START auto_play mode={direction_mode} speed={speed_mult:.2g}x "
        f"locked_ts={state.last_valid_tile_size:.2f} profile={prof.get('key')} score={prof.get('score')}"
    )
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
                stop_reason = f"max_seconds={max_seconds}"
                print(f"=== 已達測試時間上限 ({max_seconds}s)，自動停止 ===")
                break
            if keyboard.is_pressed("f9"):
                stop_reason = "hotkey_f9"
                print("[緊急停止] 偵測到 F9")
                break
            if last_bot_pos is not None:
                cur_pos = pyautogui.position()
                if abs(cur_pos.x - last_bot_pos.x) > 35 or abs(cur_pos.y - last_bot_pos.y) > 35:
                    stop_reason = "manual_mouse_move"
                    print("=== 偵測到手動移動滑鼠，立即暫停 ===")
                    break

            loop_idx += 1
            try:
                img, ox, oy = grab_screen(capture_roi)
                if has_popup(img):
                    handle_popup_unlock(capture_roi, img=img, attempts=popup_attempts)
                    popup_attempts += 1
                    log_event(f"POPUP use_ticket attempt={popup_attempts}")
                    last_bot_pos = pyautogui.position()
                    continue
                popup_attempts = 0

                top_hud_margin = max(4, 52 - capture_roi["top"])
                # Parse strictly using locked_tile_size (only phase x0, y0 is estimated per frame)
                grid, centers, locked_ts, meta = parse_board(
                    img,
                    top_margin=top_hud_margin,
                    bottom_margin=4,
                    locked_tile_size=state.last_valid_tile_size,
                    return_meta=True,
                )
                raw_ts, _, _ = find_tile_size(img)

                num_count = int(((grid >= 1) & (grid <= 8)).sum())
                frontier = find_frontier_cells(grid)
                unknown_count = meta["unknown_count"]
                text_mask_count = meta["text_mask_count"]
                has_numbers = num_count > 0
                has_enough_features = num_count >= 4 and len(frontier) >= 2
                in_void_now = (not has_numbers and not frontier) or state.void_backtrack_count > 0 or state.void_spiral_count > 0

                if state.zoom_cooldown > 0:
                    state.zoom_cooldown -= 1

                active_ts, should_recal, health_msg = state.check_raw_health(
                    raw_ts, has_features=has_enough_features, in_void=in_void_now
                )
                if health_msg:
                    log_event(f"ZOOM_GUARD {health_msg} locked_ts={active_ts:.2f}")
                    if health_msg.startswith("REJECT_JUMP"):
                        print(f"[格寬防呆] 拒絕跳變 raw={raw_ts:.1f}px，鎖定使用 {active_ts:.1f}px")

                if should_recal and not in_void_now:
                    print(f"[重新校準] raw_ts={raw_ts:.1f}px 連續 10 幀偏離鎖定值 {active_ts:.1f}px >5%，重新校準...")
                    log_event(f"RECALIBRATE trigger raw_ts={raw_ts:.1f} old_locked={active_ts:.2f}")
                    new_prof = run_calibration_flow(action_roi, capture_roi, force=True)
                    if new_prof is None:
                        stop_reason = "hotkey_f9_during_recal"
                        break
                    state.last_valid_tile_size = float(new_prof["tile_size"])
                    state.zoom_cooldown = 15
                    state.bad_zoom_streak = 0
                    state.last_bad_zoom_ts = None
                    last_bot_pos = pyautogui.position()
                    continue

                # Auto-unlock locked chunks ONLY when an actual padlock is visible
                # (old MINE icons remain permanently after unlock and must NOT be clicked!).
                if unlock_cooldown > 0:
                    unlock_cooldown -= 1
                unlock_targets = [
                    (lx, ly) for lx, ly, _, _ in meta.get("padlocks", [])
                    if in_action_roi(ox + lx, oy + ly, action_roi)
                ]
                if unlock_cooldown == 0 and unlock_targets:
                    lx, ly = unlock_targets[0]
                    # Prefer an actual UNOPENED cell inside the locked chunk (fallback to padlock center)
                    ux, uy = ox + lx, oy + ly
                    half_c = active_ts * 0.5
                    chunk_r = active_ts * 4.2
                    for ri in range(grid.shape[0]):
                        found_unopened = False
                        for ci in range(grid.shape[1]):
                            cx, cy = centers[ri][ci]
                            if abs(cx - lx) <= chunk_r and abs(cy - ly) <= chunk_r and in_action_roi(ox + cx, oy + cy, action_roi):
                                x1, y1 = max(0, int(cx - half_c)), max(0, int(cy - half_c))
                                x2, y2 = min(img.shape[1], int(cx + half_c)), min(img.shape[0], int(cy + half_c))
                                if classify_cell(img[y1:y2, x1:x2]) == -1:  # UNOPENED
                                    ux, uy = ox + cx, oy + cy
                                    found_unopened = True
                                    break
                        if found_unopened:
                            break
                    print(f"[自動解鎖] 點擊鎖區未開格 ({ux}, {uy}) 準備使用鑰匙解鎖...")
                    log_event(f"UNLOCK_CLICK ({ux},{uy})")
                    safe_click(ux, uy, button="left", slow=True, speed_mult=speed_mult)
                    time.sleep(0.35)
                    if handle_popup_unlock(capture_roi, attempts=0):
                        log_event("UNLOCK_TICKET_USED")
                        time.sleep(0.25)
                        if is_popup_open_fast(capture_roi):
                            # Out of tickets or still open -> close with Esc and back off
                            handle_popup_unlock(capture_roi, attempts=2)
                            unlock_cooldown = 100
                        else:
                            unlock_cooldown = 3
                    else:
                        unlock_cooldown = 5
                    last_bot_pos = pyautogui.position()
                    continue

                # Pause 1 frame if UNKNOWN spikes suddenly (e.g. toast animation), never loop infinitely
                if not unknown_spike_paused and (unknown_count - prev_unknown_count >= 12):
                    log_event(f"UNKNOWN_SPIKE prev={prev_unknown_count} cur={unknown_count} text_masks={text_mask_count}")
                    prev_unknown_count = unknown_count
                    unknown_spike_paused = True
                    time.sleep(0.35)
                    last_bot_pos = pyautogui.position()
                    continue
                unknown_spike_paused = False
                prev_unknown_count = unknown_count

                bad_flags = find_bad_flags(grid) if ignore_flags else []
                bad_flags = [(r, c) for r, c in bad_flags if in_action_roi(ox + centers[r][c][0], oy + centers[r][c][1], action_roi)]

                safe_moves, mine_moves = solve_board(grid, ignore_flags=ignore_flags)
                safe_moves = [(r, c) for r, c in safe_moves if in_action_roi(ox + centers[r][c][0], oy + centers[r][c][1], action_roi)]
                mine_moves = [(r, c) for r, c in mine_moves if in_action_roi(ox + centers[r][c][0], oy + centers[r][c][1], action_roi)]

                log_event(
                    f"SCAN #{loop_idx} locked_ts={active_ts:.2f} raw_ts={raw_ts:.1f} "
                    f"phase=({meta['x0']:.1f},{meta['y0']:.1f}) nums={num_count} frontier={len(frontier)} "
                    f"unknown={unknown_count} text_masks={text_mask_count} "
                    f"safe={len(safe_moves)} mine={len(mine_moves)} cam=({state.camera[0]:+.0f},{state.camera[1]:+.0f})"
                )

                if has_numbers or frontier:
                    if state.void_backtrack_count > 0 or state.void_spiral_count > 0:
                        state.void_hits_here += 1
                        log_event(f"VOID_RECOVERED at loop={loop_idx} backtracks={state.void_backtrack_count} spirals={state.void_spiral_count} hits={state.void_hits_here}")
                    interior_ok = has_interior_frontier_cells(grid, frontier)
                    state.try_update_anchor(loop_idx, has_enough_features, interior_ok)

                if loop_idx == 1 or loop_idx % 20 == 0:
                    vis = draw_debug_overlay(img, grid, centers, active_ts, safe_moves, mine_moves)
                    cv2.imwrite("debug_preview.png", vis)

                if bad_flags:
                    print(f"[自動] 拔除錯旗: {len(bad_flags)}")
                    log_event(f"UNFLAG count={len(bad_flags)}")
                    for r, c in bad_flags:
                        if keyboard.is_pressed("f9"):
                            stop_reason = "hotkey_f9"
                            return
                        cx, cy = centers[r][c]
                        safe_click(ox + cx, oy + cy, button="right", slow=True, speed_mult=speed_mult)
                        total_clicks += 1
                    state.no_progress_pans = 0
                    prev_sig = None
                    same_sig_count = 0
                    consecutive_errors = 0
                    reset_spiral()
                    last_bot_pos = pyautogui.position()
                    time.sleep(max(0.20, 0.45 / speed_mult))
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
                    mine_coords = list(zip(*np.where(grid == -4)))  # MINE
                    if mine_coords:
                        prio_key = lambda rc: (
                            0 if any(abs(rc[0] - mr) <= 2 and abs(rc[1] - mc) <= 2 for mr, mc in mine_coords) else 1,
                            dist_key(rc),
                        )
                    else:
                        prio_key = dist_key
                    actions, chord_count = build_ordered_click_plan(
                        grid, centers, ox, oy, action_roi, safe_moves, mine_moves, prio_key=prio_key
                    )
                    print(f"[自動] 格寬={active_ts:.1f}px | 安全格={len(safe_moves)} (點數字x{chord_count}) | 地雷={len(mine_moves)}")

                    for (r, c), btn in actions:
                        if keyboard.is_pressed("f9"):
                            stop_reason = "hotkey_f9"
                            return
                        cx, cy = centers[r][c]
                        if is_popup_open_fast(capture_roi):
                            log_event("POPUP_MID_CLICK use_ticket")
                            handle_popup_unlock(capture_roi)
                            break
                        safe_click(ox + cx, oy + cy, button=btn, slow=True, speed_mult=speed_mult)
                        total_clicks += 1

                    state.no_progress_pans = 0
                    state.void_hits_here = 0
                    consecutive_errors = 0
                    reset_spiral()
                    last_bot_pos = pyautogui.position()
                    time.sleep(max(0.20, 0.45 / speed_mult))
                    continue

                # No 100% certain moves in action_roi -> decide whether to guess or pan
                acx = action_roi["left"] + action_roi["width"] / 2.0
                acy = action_roi["top"] + action_roi["height"] / 2.0

                # Forbid guessing during void recovery; otherwise:
                # - Isolated interior pocket (not touching screen/ROI edge or UNKNOWN): >=2 pans and prob <= 50%
                # - All other cases: >=2 pans and prob <= 22%
                if not in_void_now:
                    guess = best_guess_cell(grid, ignore_flags=ignore_flags)
                    if guess is not None and in_action_roi(ox + centers[guess[0][0]][guess[0][1]][0], oy + centers[guess[0][0]][guess[0][1]][1], action_roi):
                        (gr, gc), prob = guess
                        isolated = is_isolated_interior_pocket(
                            grid,
                            (gr, gc),
                            in_roi_fn=lambda rr, cc: in_action_roi(ox + centers[rr][cc][0], oy + centers[rr][cc][1], action_roi),
                        )
                        max_prob = 0.50 if isolated else 0.22
                        if state.no_progress_pans >= 2 and prob <= max_prob:
                            guess_count += 1
                            msg = (
                                f"[自動-機率猜測] 無確定解，點最低地雷機率格 ({gr},{gc}) "
                                f"prob={prob:.1%} isolated={isolated} frontier={len(frontier)}"
                            )
                            print(msg)
                            log_event(f"GUESS ({gr},{gc}) prob={prob:.1%} isolated={isolated} frontier={len(frontier)}")
                            cx, cy = centers[gr][gc]
                            safe_click(ox + cx, oy + cy, button="left", slow=True, speed_mult=speed_mult)
                            total_clicks += 1
                            state.no_progress_pans = 0
                            consecutive_errors = 0
                            last_bot_pos = pyautogui.position()
                            time.sleep(max(0.20, 0.45 / speed_mult))
                            continue

                if spiral_leg_len > 6:
                    reset_spiral()

                # Always use locked tile_size (active_ts); normal step is 6-8 tiles (~7 tiles)
                normal_step = max(180, int(active_ts * 7))
                shrink_step = max(120, int(active_ts * 4))
                if not has_numbers and not frontier:
                    state.void_pans += 1
                else:
                    state.void_pans = 0

                # Prefer frontier cells near visible MINE icons when panning
                mine_coords = list(zip(*np.where(grid == -4)))  # MINE
                mine_frontier = (
                    [rc for rc in frontier if any(abs(rc[0] - mr) <= 2 and abs(rc[1] - mc) <= 2 for mr, mc in mine_coords)]
                    if (mine_coords and frontier)
                    else []
                )
                target_frontier = mine_frontier if mine_frontier else frontier

                # Immediate 1st-void backtrack! Do not wait for 2nd blank frame
                if state.void_pans >= 1 or state.void_backtrack_count > 0 or state.void_spiral_count > 0:
                    action, vec, step_px = state.plan_void_recovery_move(active_ts)
                    if action == "stop" or vec is None:
                        void_img_path = os.path.join("logs", f"void_stop_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                        cv2.imwrite(void_img_path, img)
                        stop_reason = f"void_recovery_exhausted saved={void_img_path}"
                        print(f"[安全停止] 空白區退回與小範圍搜尋均失敗，已保存截圖: {void_img_path}")
                        log_event(f"STOP {stop_reason}")
                        break
                    vx, vy = vec
                    print(f"[自動-空白恢復:{action}] 退回 {state.void_backtrack_count}/3 螺旋 {state.void_spiral_count}/4 往 ({vx:+.0f},{vy:+.0f}) 拖曳 {step_px}px")
                    log_event(
                        f"VOID action={action} pans={state.void_pans} backtrack={state.void_backtrack_count}/3 "
                        f"spiral={state.void_spiral_count}/4 vec=({vx:+.1f},{vy:+.1f}) step={step_px}px "
                        f"cam=({state.camera[0]:+.0f},{state.camera[1]:+.0f})"
                    )
                elif rush_vec is not None:
                    rx, ry = rush_vec
                    if state.void_hits_here >= 1:
                        # Just recovered from void ahead -> slide perpendicular along frontier edge
                        sign = 1.0 if (state.void_hits_here % 2 == 1) else -1.0
                        vx, vy = -ry * sign, rx * sign
                        step_px = normal_step
                    elif target_frontier and state.no_progress_pans < 3:
                        if mine_frontier:
                            top_k = mine_frontier
                        else:
                            scored = sorted(
                                target_frontier,
                                key=lambda rc: (ox + centers[rc[0]][rc[1]][0]) * rx + (oy + centers[rc[0]][rc[1]][1]) * ry,
                                reverse=True,
                            )
                            top_k = scored[: max(1, len(scored) * 35 // 100)]
                        fx = sum(ox + centers[r][c][0] for r, c in top_k) / len(top_k)
                        fy = sum(oy + centers[r][c][1] for r, c in top_k) / len(top_k)
                        vx, vy = fx - acx, fy - acy
                        fdist = (vx ** 2 + vy ** 2) ** 0.5
                        proj = vx * rx + vy * ry
                        if fdist < 80 or (proj < -40 and not mine_frontier):
                            vx, vy = rx, ry
                            step_px = shrink_step if state.no_progress_pans >= 1 else normal_step
                        else:
                            # Keep generous overlap when frontier is near screen edge
                            step_px = max(100, min(int(fdist * 0.65), normal_step))
                    else:
                        if state.no_progress_pans <= 1:
                            vx, vy = rx, ry
                            step_px = shrink_step
                        elif state.no_progress_pans % 4 == 2:
                            vx, vy = rx + (-ry * 0.45), ry + (rx * 0.45)
                            step_px = shrink_step
                        elif state.no_progress_pans % 4 == 3:
                            vx, vy = rx + (ry * 0.45), ry + (-rx * 0.45)
                            step_px = shrink_step
                        else:
                            vx, vy = rx, ry
                            step_px = normal_step
                elif target_frontier and state.no_progress_pans < 3:
                    fx = sum(ox + centers[r][c][0] for r, c in target_frontier) / len(target_frontier)
                    fy = sum(oy + centers[r][c][1] for r, c in target_frontier) / len(target_frontier)
                    vx, vy = fx - acx, fy - acy
                    fdist = (vx ** 2 + vy ** 2) ** 0.5
                    if fdist < 80:
                        vx, vy = next_spiral_dir()
                        step_px = shrink_step if state.no_progress_pans >= 1 else normal_step
                    else:
                        step_px = max(100, min(int(fdist * 0.65), normal_step))
                else:
                    vx, vy = next_spiral_dir()
                    step_px = shrink_step if state.no_progress_pans >= 1 else normal_step

                cam_before = state.camera
                print(f"[自動-移動視角] 往 ({vx:+.0f}, {vy:+.0f}) 拖曳 {step_px}px（約 {step_px / max(1.0, active_ts):.1f} 格）...")
                moved_x, moved_y = safe_drag_camera(
                    vx, vy, grid, centers, ox, oy, action_roi, step_px=step_px, speed_mult=speed_mult
                )
                state.record_drag(moved_x, moved_y)
                log_event(
                    f"MOVE dir=({vx:+.1f},{vy:+.1f}) step={step_px}px ({step_px / max(1.0, active_ts):.1f}tiles) "
                    f"moved=({moved_x:+.0f},{moved_y:+.0f}) cam=({cam_before[0]:+.0f},{cam_before[1]:+.0f})->({state.camera[0]:+.0f},{state.camera[1]:+.0f})"
                )
                state.no_progress_pans += 1
                consecutive_errors = 0
                last_bot_pos = pyautogui.position()
                time.sleep(max(0.18, 0.35 / speed_mult))
            except pyautogui.FailSafeException:
                stop_reason = "failsafe_corner"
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
                        stop_reason = f"consecutive_errors=5 saved={err_img_path}"
                        print(f"[安全停止] 連續異常達 5 次，已保存現場截圖: {err_img_path}")
                        log_event(f"STOP {stop_reason}")
                    except Exception:
                        stop_reason = "consecutive_errors=5"
                        print("[安全停止] 連續異常達 5 次，已停止")
                    break
                time.sleep(1.0)
    finally:
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        except Exception:
            pass

    elapsed = time.time() - start_time
    summary = f"=== 全自動模式結束 ({stop_reason})，耗時 {elapsed:.1f}s，共執行 {total_clicks} 次點擊（猜測 {guess_count} 次） ==="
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
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        choices=SPEED_PRESETS,
        help="操作速度倍率 (0.75 / 1.0 / 1.25 / 1.5)",
    )
    args = parser.parse_args()

    if args.test_image:
        test_on_image(args.test_image, args.out)
        return

    action_roi = get_default_roi()
    capture_roi = expand_roi(action_roi, margin=65)

    if args.auto_test > 0:
        auto_play(
            action_roi,
            capture_roi,
            max_seconds=args.auto_test,
            ignore_flags=True,
            direction_mode=args.dir or "spiral",
            speed_mult=args.speed,
        )
        return

    mode_idx = 0
    speed_idx = SPEED_PRESETS.index(args.speed) if args.speed in SPEED_PRESETS else 1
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
    print(f" 目前 F4 方向: {DIRECTION_MODES[mode_idx][1]} | 速度: {SPEED_PRESETS[speed_idx]:.2g}x")
    print("----------------------------------------------")
    print(" [F1] 重新校準本機格寬並保存 profile")
    print(" [F2] 切換 F4 速度倍率（0.75x / 1x / 1.25x / 1.5x）")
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
        if keyboard.is_pressed("f1"):
            run_calibration_flow(action_roi, capture_roi, force=True)
            time.sleep(0.4)
        elif keyboard.is_pressed("f2"):
            speed_idx = (speed_idx + 1) % len(SPEED_PRESETS)
            print(f"[速度切換] 目前 F4 速度倍率: {SPEED_PRESETS[speed_idx]:.2g}x")
            try:
                winsound.Beep(750, 40)
            except Exception:
                pass
            time.sleep(0.35)
        elif keyboard.is_pressed("f3"):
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
            auto_play(
                action_roi,
                capture_roi,
                ignore_flags=True,
                direction_mode=DIRECTION_MODES[mode_idx][0],
                speed_mult=SPEED_PRESETS[speed_idx],
            )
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
