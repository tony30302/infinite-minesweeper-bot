import ctypes
from datetime import datetime
import json
import os
import time
import numpy as np

CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_profiles.json")


def get_windows_dpi_scale() -> float:
    try:
        dpi = ctypes.windll.user32.GetDpiForSystem()
        if dpi > 0:
            return round(float(dpi) / 96.0, 2)
    except Exception:
        pass
    return 1.0


def make_profile_key(win_rect: dict[str, int] | None, capture_roi: dict[str, int]) -> str:
    ww = win_rect["width"] if win_rect else 0
    wh = win_rect["height"] if win_rect else 0
    return (
        f"win_{ww}x{wh}_roi_{capture_roi['left']}_{capture_roi['top']}_"
        f"{capture_roi['width']}x{capture_roi['height']}"
    )


def load_calibration_profile(win_rect: dict[str, int] | None, capture_roi: dict[str, int]) -> dict | None:
    if not os.path.exists(CAL_FILE):
        return None
    try:
        with open(CAL_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        key = make_profile_key(win_rect, capture_roi)
        prof = data.get(key)
        if isinstance(prof, dict) and prof.get("tile_size", 0) > 10:
            return prof
    except Exception:
        pass
    return None


def save_calibration_profile(
    win_rect: dict[str, int] | None,
    capture_roi: dict[str, int],
    tile_size: float,
    score: float,
) -> dict:
    key = make_profile_key(win_rect, capture_roi)
    data: dict = {}
    if os.path.exists(CAL_FILE):
        try:
            with open(CAL_FILE, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}

    profile = {
        "key": key,
        "tile_size": round(float(tile_size), 4),
        "window_size": {
            "width": int(win_rect["width"]) if win_rect else 0,
            "height": int(win_rect["height"]) if win_rect else 0,
        },
        "capture_roi": dict(capture_roi),
        "calibrated_at": datetime.now().isoformat(timespec="seconds"),
        "score": round(float(score), 4),
        "dpi_scale": get_windows_dpi_scale(),
    }
    data[key] = profile
    try:
        with open(CAL_FILE, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return profile


def calibrate_device(
    action_roi: dict[str, int],
    capture_roi: dict[str, int],
    win_rect: dict[str, int] | None,
    grab_fn,
    parse_fn,
    find_raw_ts_fn,
    frontier_fn,
    n_frames: int = 10,
) -> dict:
    """
    Collect up to n_frames with sufficient numbers & frontier, compute median
    tile_size and consistency score, and save device calibration profile.
    """
    top_hud_margin = max(4, 52 - capture_roi["top"])
    samples: list[float] = []
    fallback_samples: list[float] = []

    for i in range(n_frames):
        img, _, _ = grab_fn(capture_roi)
        raw_ts, _, _ = find_raw_ts_fn(img)
        grid, _, _ = parse_fn(img, top_margin=top_hud_margin, bottom_margin=4, locked_tile_size=raw_ts)
        num_count = int(((grid >= 1) & (grid <= 8)).sum())
        frontier = frontier_fn(grid)
        if 24.0 <= raw_ts <= 70.0:
            fallback_samples.append(float(raw_ts))
            if num_count >= 4 and len(frontier) >= 2:
                samples.append(float(raw_ts))
        if i + 1 < n_frames:
            time.sleep(0.12)

    used = samples if samples else fallback_samples
    if not used:
        used = [33.0]
    med_ts = float(np.median(used))
    std_ts = float(np.std(used))
    score = max(0.0, min(1.0, 1.0 - std_ts / max(1.0, med_ts))) * (len(samples) / max(1, n_frames) if samples else 0.5)
    return save_calibration_profile(win_rect, capture_roi, med_ts, score)
