import os
import cv2
import numpy as np

# Cell state constants
UNOPENED = -1
EMPTY = 0
FLAG = -2
LOCKED = -3
MINE = -4
UNKNOWN = -5

# Load canonical 20x18 font-shape templates for digits 1..4 and mine icon if available
_TMPL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates.npz")
_DIGIT_TEMPLATES: dict[int, np.ndarray] = {}
_MINE_TEMPLATE: np.ndarray | None = None
_USE_TICKET_TEMPLATE: np.ndarray | None = None
if os.path.exists(_TMPL_PATH):
    with np.load(_TMPL_PATH) as _data:
        for _k in _data.files:
            if _k == "mine":
                _MINE_TEMPLATE = _data[_k].astype(np.float32)
            elif _k == "use_ticket":
                _USE_TICKET_TEMPLATE = _data[_k].astype(np.float32)
            else:
                _DIGIT_TEMPLATES[int(_k)] = _data[_k].astype(np.float32)


def find_chunk_lines(img: np.ndarray) -> tuple[list[float], list[float]]:
    """Detect thin (1-3px) yellow, blue, or pink chunk border lines."""
    h, w = img.shape[:2]
    b, g, r = cv2.split(img)
    bi, gi, ri = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)

    yellow_mask = (ri > 95) & (gi > 85) & (bi < 95) & (((ri + gi) // 2 - bi) > 50)
    blue_mask = (bi > 130) & (ri < 85) & ((bi - ri) > 75)
    pink_mask = (ri > 120) & (bi > 105) & (gi < 95) & (((ri + bi) // 2 - gi) > 55)
    raw_line = yellow_mask | blue_mask | pink_mask

    v_thin = raw_line.copy()
    v_thin[:, 3:-3] = raw_line[:, 3:-3] & ((~raw_line[:, :-6]) | (~raw_line[:, 6:]))
    h_thin = raw_line.copy()
    h_thin[3:-3, :] = raw_line[3:-3, :] & ((~raw_line[:-6, :]) | (~raw_line[6:, :]))

    col_hits = np.where(v_thin.sum(axis=0) > h * 0.35)[0]
    row_hits = np.where(h_thin.sum(axis=1) > w * 0.35)[0]

    def cluster_1d(indices: np.ndarray) -> list[float]:
        if len(indices) == 0:
            return []
        clusters = [[indices[0]]]
        for idx in indices[1:]:
            if idx - clusters[-1][-1] <= 3:
                clusters[-1].append(idx)
            else:
                clusters.append([idx])
        return [float(np.mean(c)) for c in clusters if len(c) <= 8]

    return cluster_1d(col_hits), cluster_1d(row_hits)


def find_tile_size(img: np.ndarray) -> tuple[float, float, float]:
    """
    Detect tile_size and grid origin (x0, y0) from chunk border lines
    (yellow, blue, pink) and tile edge autocorrelation.
    Returns (tile_size, x0, y0).
    """
    v_lines, h_lines = find_chunk_lines(img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    gy = np.abs(np.diff(gray, axis=0)).mean(axis=1)

    # Estimate chunk size from consecutive thin chunk lines (each chunk is 8x8 tiles)
    chunk_diffs = []
    for lines in (v_lines, h_lines):
        for i in range(len(lines) - 1):
            d = lines[i + 1] - lines[i]
            if 120 <= d <= 950:
                chunk_diffs.append(d)

    # Score candidate tile sizes using gradient periodicity
    def score_ts(ts: float) -> float:
        if ts < 14 or ts > 125:
            return -1.0
        xs_idx = np.arange(len(gx), dtype=np.float32)
        ys_idx = np.arange(len(gy), dtype=np.float32)
        # Check best phase for x and y
        best_x = 0.0
        x_cands = [vl % ts for vl in v_lines] if v_lines else np.linspace(0, ts, 12, endpoint=False)
        for xp in x_cands:
            grid_x = np.round((xs_idx - xp) / ts) * ts + xp
            near_x = np.abs(xs_idx - grid_x) < 1.3
            if near_x.any():
                best_x = max(best_x, float(gx[near_x].mean()))
        best_y = 0.0
        y_cands = [hl % ts for hl in h_lines] if h_lines else np.linspace(0, ts, 12, endpoint=False)
        for yp in y_cands:
            grid_y = np.round((ys_idx - yp) / ts) * ts + yp
            near_y = np.abs(ys_idx - grid_y) < 1.3
            if near_y.any():
                best_y = max(best_y, float(gy[near_y].mean()))
        return best_x + best_y

    tile_size = None
    if chunk_diffs:
        # Cluster chunk_diffs within +-6% and pick the most frequent cluster
        # (if tied, prefer the smaller fundamental chunk spacing)
        clusters = []
        for d in sorted(chunk_diffs):
            placed = False
            for c in clusters:
                if abs(d - c[0]) <= c[0] * 0.06:
                    c.append(d)
                    placed = True
                    break
            if not placed:
                clusters.append([d])
        best_ts = None
        best_score = -1.0
        for c in clusters:
            cand = float(np.median(c)) / 8.0
            # Only halve tile_size if a chunk line was missed (resulting in >115px per tile)
            if cand > 115.0 and cand / 2.0 >= 15.0:
                cand = cand / 2.0
            sc = score_ts(cand) + 0.05 * len(c)
            if cand / 2.0 >= 15.0 and score_ts(cand / 2.0) >= score_ts(cand) * 0.90:
                cand = cand / 2.0
                sc = score_ts(cand) + 0.05 * len(c)
            if sc > best_score:
                best_score = sc
                best_ts = cand
        tile_size = best_ts

    if tile_size is None:
        def best_period(sig: np.ndarray) -> float:
            s = sig - sig.mean()
            ac = np.correlate(s, s, mode="full")[len(s) - 1 :]
            seg = ac[20:101]
            p = 20 + int(np.argmax(seg))
            for div in (2, 3, 4):
                sub = p / div
                if 20 <= sub <= 100:
                    idx = int(round(sub)) - 20
                    if seg[idx] > seg[p - 20] * 0.65:
                        return float(sub)
            return float(p)

        tile_size = (best_period(gx) + best_period(gy)) / 2.0

    # Fine-tune tile_size & (x0, y0) in two stages (coarse 0.05px -> fine 0.01px)
    # so grid drift across the entire ROI stays < 0.3px regardless of chunk position.
    xs_idx = np.arange(len(gx), dtype=np.float32)
    ys_idx = np.arange(len(gy), dtype=np.float32)

    def best_phase(sig: np.ndarray, idx_arr: np.ndarray, ts: float, base_cands, tol: float):
        best_s = -1.0
        best_p = 0.0
        for p in base_cands:
            pm = p % ts
            grid_p = np.round((idx_arr - pm) / ts) * ts + pm
            near = np.abs(idx_arr - grid_p) < tol
            if near.any():
                s = float(sig[near].mean())
                if s > best_s:
                    best_s = s
                    best_p = float(pm)
        return best_p, best_s

    best_score = -1.0
    best_ts, best_x0, best_y0 = tile_size, 0.0, 0.0
    x_seed = [vl for vl in v_lines] if v_lines else np.linspace(0, tile_size, 16, endpoint=False)
    y_seed = [hl for hl in h_lines] if h_lines else np.linspace(0, tile_size, 16, endpoint=False)

    for ts in np.linspace(tile_size - 0.8, tile_size + 0.8, 17):
        xp, sx = best_phase(gx, xs_idx, ts, x_seed, 1.2)
        yp, sy = best_phase(gy, ys_idx, ts, y_seed, 1.2)
        if sx + sy > best_score:
            best_score = sx + sy
            best_ts, best_x0, best_y0 = float(ts), xp, yp

    # Stage 2: 0.02px refinement on tile_size and 0.25px refinement on phase
    fine_score = -1.0
    x_fine = np.linspace(best_x0 - 1.0, best_x0 + 1.0, 9)
    y_fine = np.linspace(best_y0 - 1.0, best_y0 + 1.0, 9)
    for ts in np.linspace(best_ts - 0.14, best_ts + 0.14, 15):
        xp, sx = best_phase(gx, xs_idx, ts, x_fine, 0.9)
        yp, sy = best_phase(gy, ys_idx, ts, y_fine, 0.9)
        if sx + sy > fine_score:
            fine_score = sx + sy
            best_ts, best_x0, best_y0 = float(ts), xp, yp

    return best_ts, best_x0, best_y0


def find_phase_only(img: np.ndarray, tile_size: float) -> tuple[float, float]:
    """
    Estimate only grid phase (x0, y0) within [0, tile_size) using a locked tile_size.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    gy = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    v_lines, h_lines = find_chunk_lines(img)
    xs_idx = np.arange(len(gx), dtype=np.float32)
    ys_idx = np.arange(len(gy), dtype=np.float32)

    def best_phase(sig: np.ndarray, idx_arr: np.ndarray, cands, tol: float) -> float:
        best_s = -1.0
        best_p = 0.0
        for p in cands:
            pm = p % tile_size
            grid_p = np.round((idx_arr - pm) / tile_size) * tile_size + pm
            near = np.abs(idx_arr - grid_p) < tol
            if near.any():
                s = float(sig[near].mean())
                if s > best_s:
                    best_s = s
                    best_p = float(pm)
        return best_p

    x_cands = list(v_lines) + list(np.linspace(0, tile_size, 24, endpoint=False))
    y_cands = list(h_lines) + list(np.linspace(0, tile_size, 24, endpoint=False))
    x0 = best_phase(gx, xs_idx, x_cands, 1.2)
    y0 = best_phase(gy, ys_idx, y_cands, 1.2)
    # Fine 0.25px pass within +-1px
    x0 = best_phase(gx, xs_idx, np.linspace(x0 - 1.0, x0 + 1.0, 9), 0.9)
    y0 = best_phase(gy, ys_idx, np.linspace(y0 - 1.0, y0 + 1.0, 9), 0.9)
    return float(x0), float(y0)


def detect_text_masks(img: np.ndarray, tile_size: float) -> list[tuple[int, int, int, int]]:
    """
    Detect horizontal UI/toast/countdown/locked text bands (e.g.
    'Locked — auto-recovers in ...') and return bounding boxes expanded
    outward by at least one full tile so any occluded/adjacent cells become UNKNOWN.
    """
    ih, iw = img.shape[:2]
    b, g, r = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)
    max_c = np.maximum(np.maximum(b, g), r)
    min_c = np.minimum(np.minimum(b, g), r)
    # Crisp neutral white/light-gray text pixels (exclude saturated colored digits 1..8)
    white_text = ((min_c >= 195) & ((max_c - min_c) <= 30)).astype(np.uint8) * 255
    colored_digit = ((max_c - min_c) > 55) & (max_c > 100)

    kw = max(12, int(round(tile_size * 0.60)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3))
    closed = cv2.morphologyEx(white_text, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    pad = max(18, int(round(tile_size)))
    min_w = max(72, int(round(tile_size * 2.4)))
    max_h = max(32, int(round(tile_size * 0.95)))
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if w < min_w or h < 6 or h > max_h:
            continue
        raw_density = float((white_text[y : y + h, x : x + w] > 0).mean())
        color_density = float(colored_digit[y : y + h, x : x + w].mean())
        if 0.08 <= raw_density <= 0.55 and color_density <= 0.045:
            boxes.append((max(0, x - pad), max(0, y - pad), min(iw, x + w + pad), min(ih, y + h + pad)))
    return boxes


def detect_locked_regions(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Detect yellow padlock icons from locked chunks and return a list of
    bounding boxes (cx, cy, w, h) covering the locked 8x8 chunk area.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Padlock body is bright warm yellow-orange: H ~ 16..30, S > 140, V > 170
    mask = cv2.inRange(hsv, (16, 140, 170), (30, 255, 255))
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    ih, iw = img.shape[:2]
    locked_boxes = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        # Padlock body is compact (~14..95px) and roughly square
        if not (area >= 180 and 14 <= w <= 95 and 14 <= h <= 80 and 0.6 <= w / max(1, h) <= 1.6):
            continue
        cx, cy = int(centroids[i][0]), int(centroids[i][1])
        # Verify neutral dark-gray square box around padlock & keyhole in center
        pad_x, pad_y = int(w * 0.8), int(h * 0.8)
        x1, y1 = max(0, cx - pad_x), max(0, cy - pad_y)
        x2, y2 = min(iw, cx + pad_x), min(ih, cy + pad_y)
        patch = img[y1:y2, x1:x2]
        b, g, r = patch[:, :, 0].astype(int), patch[:, :, 1].astype(int), patch[:, :, 2].astype(int)
        dark_gray_ratio = ((np.abs(b - g) < 15) & (np.abs(g - r) < 15) & (b >= 40) & (b <= 95)).mean()
        c_patch = img[max(0, cy - h // 4) : min(ih, cy + h // 4), max(0, cx - w // 4) : min(iw, cx + w // 4)]
        keyhole = (c_patch.mean(axis=2) < 90).mean() if c_patch.size > 0 else 0.0
        if dark_gray_ratio >= 0.28 and 0.06 <= keyhole <= 0.45:
            locked_boxes.append((cx, cy, w, h))
    return locked_boxes


def find_popup_use_ticket_pos(img: np.ndarray) -> tuple[int, int] | None:
    """
    If a Zone Unlock Ticket dialog is open, return (x, y) of its 'Use ticket'
    button inside img based on the detected gold border rows.
    """
    h, w = img.shape[:2]
    b, g, r = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)
    brown = (r >= 28) & (r <= 115) & (g >= 20) & (g <= 95) & (b >= 12) & (b <= 75) & (r - b >= 10)
    center_brown = float(brown[int(h * 0.35) : int(h * 0.65), int(w * 0.38) : int(w * 0.62)].mean())
    if center_brown < 0.72:
        return None
    gold = (r > 120) & (g > 95) & (b < 90) & (r - b > 50)
    y0, y1 = int(h * 0.15), int(h * 0.75)
    row_gold_mid = gold[y0:y1, int(w * 0.38) : int(w * 0.62)].mean(axis=1)
    row_gold_outer = np.maximum(
        gold[y0:y1, : int(w * 0.20)].mean(axis=1),
        gold[y0:y1, int(w * 0.80) :].mean(axis=1),
    )
    rows = np.where((row_gold_mid >= 0.60) & (row_gold_outer <= 0.05))[0]
    if len(rows) == 0:
        return None
    if _USE_TICKET_TEMPLATE is not None:
        rx0, ry0 = int(w * 0.35), int(h * 0.35)
        rx1, ry1 = int(w * 0.65), int(h * 0.78)
        roi_gray = cv2.cvtColor(img[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        best_sc = -1.0
        best_pos: tuple[int, int] | None = None
        th0, tw0 = _USE_TICKET_TEMPLATE.shape
        for scale in (0.55, 0.70, 0.85, 1.0, 1.15):
            tw = max(12, int(round(tw0 * scale)))
            th = max(6, int(round(th0 * scale)))
            if th >= roi_gray.shape[0] or tw >= roi_gray.shape[1]:
                continue
            t_scaled = cv2.resize(_USE_TICKET_TEMPLATE, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(roi_gray, t_scaled, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_sc:
                best_sc = float(max_val)
                best_pos = (rx0 + max_loc[0] + tw // 2, ry0 + max_loc[1] + th // 2)
        if best_sc >= 0.75 and best_pos is not None and abs(best_pos[0] - w // 2) <= max(40, int(w * 0.06)):
            return best_pos

    y_top = y0 + int(rows[0])
    min_th, max_th = max(24, int(h * 0.04)), max(60, int(h * 0.14))
    div_candidates = [int(r_idx - rows[0]) for r_idx in rows[1:] if min_th <= int(r_idx - rows[0]) <= max_th]
    title_h = div_candidates[0] if div_candidates else max(30, int(h * 0.085))
    btn_x = w // 2
    btn_y = min(h - 10, int(round(y_top + title_h * 2.75)))
    return btn_x, btn_y


def has_popup(img: np.ndarray) -> bool:
    """
    Detect if a centered dark-brown/gold-bordered dialog (e.g. Zone Unlock Ticket)
    is currently covering the middle of the board.
    """
    return find_popup_use_ticket_pos(img) is not None


def classify_cell(cell_bgr: np.ndarray) -> int:
    """
    Classify a single cropped cell (BGR) into:
    UNOPENED (-1), EMPTY (0), FLAG (-2), MINE (-4), or digit 1..8.
    """
    h, w = cell_bgr.shape[:2]
    if h < 10 or w < 10:
        return UNOPENED

    # Ignore 15% outer border to avoid grid lines & 3D bevels
    m = max(2, int(round(min(h, w) * 0.16)))
    inner = cell_bgr[m : h - m, m : w - m]
    if inner.size == 0:
        return UNOPENED

    b = inner[:, :, 0].astype(np.int16)
    g = inner[:, :, 1].astype(np.int16)
    r = inner[:, :, 2].astype(np.int16)
    total_px = inner.shape[0] * inner.shape[1]

    # Check white outline pixels (crisp white outline around digits 1..8)
    white_mask = (b > 205) & (g > 205) & (r > 205)
    white_ratio = white_mask.sum() / total_px

    # Color masks
    blue_mask = (b > 135) & (b - r > 55) & (b - g > 30)
    dark_blue_mask = (b > 90) & (b <= 165) & (b - r > 35) & (r < 85) & (g < 85)
    green_mask = (g > 110) & (g - r > 40) & (g - b > 30)
    red_mask = (r > 150) & (r - b > 65) & (r - g > 65)
    maroon_mask = (r > 85) & (r <= 155) & (r - b > 35) & (r - g > 35)
    cyan_mask = (b > 95) & (g > 95) & (r < 85) & (b - r > 35) & (g - r > 35)

    blue_ratio = blue_mask.sum() / total_px
    dark_blue_ratio = dark_blue_mask.sum() / total_px
    green_ratio = green_mask.sum() / total_px
    red_ratio = red_mask.sum() / total_px
    maroon_ratio = maroon_mask.sum() / total_px
    cyan_ratio = cyan_mask.sum() / total_px

    # Check if inner 50% center is uniform gray (away from 3D bevels and chunk lines)
    ch1, ch2 = max(1, h // 4), min(h - 1, 3 * h // 4)
    cw1, cw2 = max(1, w // 4), min(w - 1, 3 * w // 4)
    center_patch = cell_bgr[ch1:ch2, cw1:cw2]
    med_bgr = np.median(center_patch, axis=(0, 1))
    std_bgr = center_patch.std(axis=(0, 1))
    is_gray_bg = (
        abs(med_bgr[0] - med_bgr[1]) < 20
        and abs(med_bgr[1] - med_bgr[2]) < 20
        and 130 <= med_bgr.mean() <= 210
    )

    # 1. Digits (ALL digits 1..8 have a crisp white outline, ~2.5%..45% of inner area)
    if 0.025 <= white_ratio <= 0.45:
        # Use font-shape template matching for 1..4 (immune to changing background colors)
        if _DIGIT_TEMPLATES:
            c28 = cv2.resize(cell_bgr, (28, 28), interpolation=cv2.INTER_AREA)
            cb = c28[:, :, 0].astype(np.int16)
            cg = c28[:, :, 1].astype(np.int16)
            cr = c28[:, :, 2].astype(np.int16)
            cand_masks = {
                1: (blue_ratio >= 0.05, ((cb > 135) & (cb - cr > 55) & (cb - cg > 30))),
                2: (green_ratio >= 0.05, ((cg > 110) & (cg - cr > 40) & (cg - cb > 30))),
                3: (red_ratio >= 0.05, ((cr > 150) & (cr - cb > 65) & (cr - cg > 65))),
                4: (dark_blue_ratio >= 0.05, ((cb > 90) & (cb <= 165) & (cb - cr > 35) & (cr < 85) & (cg < 85))),
                5: (
                    maroon_ratio >= 0.08 and red_ratio < 0.05 and blue_ratio < 0.05,
                    ((cr > 85) & (cr <= 155) & (cr - cb > 35) & (cr - cg > 35)),
                ),
                6: (
                    cyan_ratio >= 0.05,
                    ((cb > 95) & (cg > 95) & (cr < 85) & (cb - cr > 35) & (cg - cr > 35)),
                ),
            }
            best_digit = 0
            best_score = 0.52  # Minimum font-shape similarity threshold
            for d_num, (has_color, mask28) in cand_masks.items():
                if not has_color or d_num not in _DIGIT_TEMPLATES:
                    continue
                blurred = cv2.GaussianBlur(mask28.astype(np.float32), (3, 3), 0.7)
                sc = float(cv2.matchTemplate(blurred, _DIGIT_TEMPLATES[d_num], cv2.TM_CCOEFF_NORMED).max())
                if sc > best_score:
                    best_score = sc
                    best_digit = d_num
            if best_digit:
                return best_digit
        else:
            if 0.06 <= green_ratio <= 0.55:
                return 2
            if 0.06 <= red_ratio <= 0.55:
                return 3
            if 0.06 <= blue_ratio <= 0.55:
                return 1
            if 0.06 <= dark_blue_ratio <= 0.55:
                return 4

        # Fallback for rarer digits 5..8: require compact centered white outline (avoid penguins/ice beams)
        border_white = (
            (b[:2, :] > 200).sum() + (b[-2:, :] > 200).sum()
            + (b[:, :2] > 200).sum() + (b[:, -2:] > 200).sum()
        ) / max(1, 2 * (inner.shape[0] + inner.shape[1]) * 2)
        if border_white < 0.20 and white_ratio <= 0.28:
            if 0.06 <= cyan_ratio <= 0.45:
                return 6
            if 0.08 <= maroon_ratio <= 0.45 and red_ratio < 0.05 and blue_ratio < 0.05:
                return 5

    # 2. Flag: gray tile background + small red flag + dark pole, no white outline
    if is_gray_bg and red_ratio >= 0.008 and white_ratio < 0.03:
        return FLAG

    # 3. Unopened: uniform medium gray center (bevels excluded by 50% center crop)
    if is_gray_bg and std_bgr.mean() < 28 and red_ratio < 0.008:
        return UNOPENED

    # 4. Exploded/revealed mine: match canonical spiky mine silhouette template (immune to tint/background)
    if _MINE_TEMPLATE is not None and white_ratio < 0.03 and cell_bgr.mean() > 75 and std_bgr.mean() >= 15:
        c28 = cv2.resize(cell_bgr, (28, 28), interpolation=cv2.INTER_AREA)
        g28 = cv2.cvtColor(c28, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inv28 = cv2.GaussianBlur((255.0 - g28) / 255.0, (3, 3), 0.7)
        mine_sc = float(cv2.matchTemplate(inv28, _MINE_TEMPLATE, cv2.TM_CCOEFF_NORMED).max())
        if mine_sc >= 0.72:
            return MINE

    # 5. Ambiguous white-text / flash / occluded gray cell -> UNKNOWN (never fallback to EMPTY)
    if white_ratio >= 0.03:
        return UNKNOWN
    if is_gray_bg and (std_bgr.mean() >= 28 or red_ratio >= 0.008):
        return UNKNOWN

    # 6. Otherwise opened empty cell (transparent showing pixel-art map)
    return EMPTY


def parse_board(
    img: np.ndarray,
    top_margin: int = 44,
    bottom_margin: int = 44,
    full_chunks_only: bool = False,
    locked_tile_size: float | None = None,
    return_meta: bool = False,
):
    """
    Parse the screenshot into a 2D grid of cell states and pixel centers.
    If locked_tile_size is provided, locks tile_size to it and only estimates
    phase (x0, y0) within one tile.
    Masks out top/bottom HUD margins, locked chunks, and expanded text bands (UNKNOWN).
    """
    h, w = img.shape[:2]
    if locked_tile_size is not None and locked_tile_size > 0:
        tile_size = float(locked_tile_size)
        x0, y0 = find_phase_only(img, tile_size)
    else:
        tile_size, x0, y0 = find_tile_size(img)
    chunk_px = tile_size * 8.0

    # Determine bounds of complete 8x8 chunks inside the screen
    min_vx, max_vx = 0.0, float(w)
    min_hy, max_hy = 0.0, float(h)
    if full_chunks_only:
        v_lines, h_lines = find_chunk_lines(img)

        def best_aligned_group(lines: list[float]) -> list[float]:
            if len(lines) < 2:
                return []
            best_grp: list[float] = []
            for ref in lines:
                grp = [
                    ln for ln in lines
                    if min((ln - ref) % chunk_px, chunk_px - ((ln - ref) % chunk_px)) < tile_size * 0.35
                ]
                if (len(grp), grp[-1] - grp[0]) > (len(best_grp), best_grp[-1] - best_grp[0] if best_grp else 0):
                    best_grp = grp
            return best_grp

        aligned_v = best_aligned_group(v_lines)
        if aligned_v:
            ref_v = aligned_v[0]
            while ref_v - chunk_px >= 0:
                ref_v -= chunk_px
            min_vx = ref_v
            end_v = aligned_v[-1]
            while end_v + chunk_px <= w:
                end_v += chunk_px
            max_vx = end_v

        aligned_h = best_aligned_group(h_lines)
        if aligned_h:
            ref_h = aligned_h[0]
            while ref_h - chunk_px >= 0:
                ref_h -= chunk_px
            min_hy = ref_h
            end_h = aligned_h[-1]
            while end_h + chunk_px <= h:
                end_h += chunk_px
            max_hy = end_h

    # Start indices so we only include full cells inside the image
    c_start = 0 if x0 >= 0 else 1
    r_start = 0 if y0 >= 0 else 1

    xs = []
    c = c_start
    while True:
        px = x0 + c * tile_size
        if px + tile_size > w:
            break
        xs.append(px)
        c += 1

    ys = []
    r = r_start
    while True:
        py = y0 + r * tile_size
        if py + tile_size > h:
            break
        ys.append(py)
        r += 1

    rows, cols = len(ys), len(xs)
    grid = np.full((rows, cols), EMPTY, dtype=np.int32)
    centers = [[(0, 0) for _ in range(cols)] for _ in range(rows)]

    # Detect padlocks for locked 8x8 chunks and expanded text masks (including protruding text)
    padlocks = detect_locked_regions(img)
    text_masks = detect_text_masks(img, tile_size)
    chunk_px = tile_size * 8.0
    half_cell = tile_size * 0.5

    for ri, py in enumerate(ys):
        for ci, px in enumerate(xs):
            cx = int(round(px + tile_size / 2))
            cy = int(round(py + tile_size / 2))
            centers[ri][ci] = (cx, cy)

            # Skip HUD areas, outermost 2-cell ROI buffer ring, and (if enabled) cut-off edge chunks
            if (
                ri <= 1
                or ri >= rows - 2
                or ci <= 1
                or ci >= cols - 2
                or cy < top_margin
                or cy > h - bottom_margin
                or cx < min_vx
                or cx > max_vx
                or cy < min_hy
                or cy > max_hy
            ):
                grid[ri, ci] = LOCKED
                continue

            # Check if inside any locked chunk around a padlock (~4 tiles radius)
            is_locked = False
            for lx, ly, _, _ in padlocks:
                if abs(cx - lx) <= chunk_px * 0.55 and abs(cy - ly) <= chunk_px * 0.55:
                    is_locked = True
                    break
            if is_locked:
                grid[ri, ci] = LOCKED
                continue

            # Check if overlapping any expanded text mask -> UNKNOWN
            is_text_masked = False
            for tx1, ty1, tx2, ty2 in text_masks:
                if (cx + half_cell) >= tx1 and (cx - half_cell) <= tx2 and (cy + half_cell) >= ty1 and (cy - half_cell) <= ty2:
                    is_text_masked = True
                    break
            if is_text_masked:
                grid[ri, ci] = UNKNOWN
                continue

            x1, y1 = int(round(px)), int(round(py))
            x2, y2 = int(round(px + tile_size)), int(round(py + tile_size))
            cell = img[y1:y2, x1:x2]
            grid[ri, ci] = classify_cell(cell)

    if return_meta:
        meta = {
            "x0": float(x0),
            "y0": float(y0),
            "unknown_count": int((grid == UNKNOWN).sum()),
            "text_mask_count": len(text_masks),
            "locked_count": len(padlocks),
            "padlocks": padlocks,
        }
        return grid, centers, tile_size, meta
    return grid, centers, tile_size


def draw_debug_overlay(
    img: np.ndarray,
    grid: np.ndarray,
    centers: list[list[tuple[int, int]]],
    tile_size: float,
    safe_moves: list[tuple[int, int]],
    mine_moves: list[tuple[int, int]],
) -> np.ndarray:
    """Draw detected states and planned moves on a copy of the image."""
    vis = img.copy()
    rows, cols = grid.shape
    half = int(tile_size / 2)

    for r in range(rows):
        for c in range(cols):
            cx, cy = centers[r][c]
            val = grid[r, c]
            if val == LOCKED:
                cv2.rectangle(vis, (cx - half, cy - half), (cx + half, cy + half), (60, 60, 60), 1)
            elif val == UNKNOWN:
                cv2.rectangle(vis, (cx - half, cy - half), (cx + half, cy + half), (0, 215, 255), 1)
            elif val == UNOPENED:
                cv2.circle(vis, (cx, cy), 2, (200, 200, 200), -1)
            elif val == FLAG:
                cv2.drawMarker(vis, (cx, cy), (0, 165, 255), cv2.MARKER_TRIANGLE_UP, 10, 2)
            elif val == MINE:
                cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
            elif 1 <= val <= 8:
                cv2.putText(
                    vis,
                    str(val),
                    (cx - 5, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

    for r, c in safe_moves:
        cx, cy = centers[r][c]
        cv2.circle(vis, (cx, cy), max(5, int(tile_size * 0.35)), (0, 255, 0), 2)

    for r, c in mine_moves:
        cx, cy = centers[r][c]
        cv2.circle(vis, (cx, cy), max(5, int(tile_size * 0.35)), (0, 0, 255), 2)

    return vis
