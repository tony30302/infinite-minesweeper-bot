from collections import defaultdict
import numpy as np
from vision import UNOPENED, FLAG, LOCKED, MINE, UNKNOWN


def get_neighbors(r: int, c: int, rows: int, cols: int):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                yield nr, nc


def solve_board(
    grid: np.ndarray, ignore_flags: bool = False, keep_flagged_safe: bool = False
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Find 100% guaranteed safe cells and 100% guaranteed mine cells.
    Uses iterative basic rules first, then exact CSP backtracking on
    connected frontier components.
    If ignore_flags=True, existing FLAG cells are treated as UNOPENED during
    deduction so misplaced flags cannot mislead the solver (MINE icons are
    always trusted).
    Returns (safe_cells, mine_cells).
    """
    rows, cols = grid.shape
    work = grid.copy()
    existing_flags = set(zip(*np.where(grid == FLAG)))
    if ignore_flags:
        work[work == FLAG] = UNOPENED
    safe_set: set[tuple[int, int]] = set()
    mine_set: set[tuple[int, int]] = set()

    # Phase 1: Iterative basic single-cell deduction
    changed = True
    while changed:
        changed = False
        for r in range(rows):
            for c in range(cols):
                val = int(work[r, c])
                if not (1 <= val <= 8):
                    continue
                unopened = []
                flagged = 0
                has_locked = False
                for nr, nc in get_neighbors(r, c, rows, cols):
                    nv = int(work[nr, nc])
                    if nv in (LOCKED, UNKNOWN):
                        has_locked = True
                        break
                    if nv == UNOPENED:
                        unopened.append((nr, nc))
                    elif nv in (FLAG, MINE):
                        flagged += 1
                if has_locked or not unopened:
                    continue
                rem = val - flagged
                if rem == 0:
                    for pos in unopened:
                        if pos not in safe_set:
                            safe_set.add(pos)
                            changed = True
                elif rem == len(unopened):
                    for pos in unopened:
                        if pos not in mine_set:
                            mine_set.add(pos)
                            work[pos] = FLAG
                            changed = True

    # Phase 2: Coupled-constraint CSP on frontier components
    # Build constraints: (list_of_unopened_vars, remaining_mines)
    constraints = []
    var_to_cons: dict[tuple[int, int], list[int]] = defaultdict(list)

    for r in range(rows):
        for c in range(cols):
            val = int(work[r, c])
            if not (1 <= val <= 8):
                continue
            unopened = []
            flagged = 0
            has_locked = False
            for nr, nc in get_neighbors(r, c, rows, cols):
                nv = int(work[nr, nc])
                if nv in (LOCKED, UNKNOWN):
                    has_locked = True
                    break
                if nv == UNOPENED and (nr, nc) not in safe_set:
                    unopened.append((nr, nc))
                elif nv in (FLAG, MINE):
                    flagged += 1
            if has_locked:
                continue
            rem = val - flagged
            if unopened and 0 <= rem <= len(unopened):
                cid = len(constraints)
                constraints.append((unopened, rem))
                for v in unopened:
                    var_to_cons[v].append(cid)

    if not constraints:
        if ignore_flags:
            if not keep_flagged_safe:
                safe_set -= existing_flags
            mine_set -= existing_flags
        return sorted(safe_set), sorted(mine_set)

    # Connected components of variables sharing constraints
    visited_vars: set[tuple[int, int]] = set()
    components: list[tuple[list[tuple[int, int]], list[int]]] = []
    for start_v in var_to_cons:
        if start_v in visited_vars:
            continue
        comp_vars = []
        comp_cons = set()
        stack = [start_v]
        visited_vars.add(start_v)
        while stack:
            v = stack.pop()
            comp_vars.append(v)
            for cid in var_to_cons[v]:
                comp_cons.add(cid)
                for nv in constraints[cid][0]:
                    if nv not in visited_vars:
                        visited_vars.add(nv)
                        stack.append(nv)
        components.append((comp_vars, sorted(comp_cons)))

    # Solve each small/medium component exactly (skip huge >26-var components)
    for comp_vars, comp_cons in components:
        if len(comp_vars) > 26:
            continue

        var_idx = {v: i for i, v in enumerate(comp_vars)}
        local_cons = [([var_idx[v] for v in constraints[cid][0]], constraints[cid][1]) for cid in comp_cons]

        # Order variables by degree for faster pruning
        order = sorted(range(len(comp_vars)), key=lambda i: len(var_to_cons[comp_vars[i]]), reverse=True)
        n_vars = len(comp_vars)
        assign = [-1] * n_vars

        # Map each var to its local constraints
        v_cons = [[] for _ in range(n_vars)]
        for lcid, (vs, _) in enumerate(local_cons):
            for vi in vs:
                v_cons[vi].append(lcid)

        mine_counts = [0] * n_vars
        total_solutions = 0
        max_solutions = 8000

        def valid_partial(vi: int) -> bool:
            for lcid in v_cons[vi]:
                vs, target = local_cons[lcid]
                mines = 0
                unassigned = 0
                for u in vs:
                    if assign[u] == 1:
                        mines += 1
                    elif assign[u] == -1:
                        unassigned += 1
                if mines > target or mines + unassigned < target:
                    return False
            return True

        def backtrack(step: int):
            nonlocal total_solutions
            if total_solutions >= max_solutions:
                return
            if step == n_vars:
                total_solutions += 1
                for i in range(n_vars):
                    if assign[i] == 1:
                        mine_counts[i] += 1
                return

            vi = order[step]
            for val in (0, 1):
                assign[vi] = val
                if valid_partial(vi):
                    backtrack(step + 1)
                assign[vi] = -1

        backtrack(0)
        if 0 < total_solutions < max_solutions:
            for i, v in enumerate(comp_vars):
                if mine_counts[i] == 0:
                    safe_set.add(v)
                elif mine_counts[i] == total_solutions:
                    mine_set.add(v)

    if ignore_flags:
        if not keep_flagged_safe:
            safe_set -= existing_flags
        mine_set -= existing_flags
    return sorted(safe_set), sorted(mine_set)


def find_bad_flags(grid: np.ndarray) -> list[tuple[int, int]]:
    """
    Find existing FLAG cells that are mathematically proven SAFE (not mines)
    by ignoring flags during deduction.
    """
    existing_flags = set(zip(*np.where(grid == FLAG)))
    if not existing_flags:
        return []
    safe_cells, _ = solve_board(grid, ignore_flags=True, keep_flagged_safe=True)
    return sorted(set(safe_cells) & existing_flags)


def best_guess_cell(grid: np.ndarray, ignore_flags: bool = True) -> tuple[tuple[int, int], float] | None:
    """
    When no 100% certain moves exist, compute exact mine probabilities on
    frontier CSP components and return ((r, c), mine_prob) for the safest cell.
    """
    rows, cols = grid.shape
    work = grid.copy()
    existing_flags = set(zip(*np.where(grid == FLAG)))
    if ignore_flags:
        work[work == FLAG] = UNOPENED

    constraints = []
    var_to_cons: dict[tuple[int, int], list[int]] = defaultdict(list)

    for r in range(rows):
        for c in range(cols):
            val = int(work[r, c])
            if not (1 <= val <= 8):
                continue
            unopened = []
            flagged = 0
            has_locked = False
            for nr, nc in get_neighbors(r, c, rows, cols):
                nv = int(work[nr, nc])
                if nv in (LOCKED, UNKNOWN):
                    has_locked = True
                    break
                if nv == UNOPENED:
                    unopened.append((nr, nc))
                elif nv in (FLAG, MINE):
                    flagged += 1
            if has_locked:
                continue
            rem = val - flagged
            if unopened and 0 < rem <= len(unopened):
                cid = len(constraints)
                constraints.append((unopened, rem))
                for v in unopened:
                    var_to_cons[v].append(cid)

    if not constraints:
        return None

    visited_vars: set[tuple[int, int]] = set()
    candidates: list[tuple[float, tuple[int, int]]] = []

    for start_v in var_to_cons:
        if start_v in visited_vars:
            continue
        comp_vars = []
        comp_cons = set()
        stack = [start_v]
        visited_vars.add(start_v)
        while stack:
            v = stack.pop()
            comp_vars.append(v)
            for cid in var_to_cons[v]:
                comp_cons.add(cid)
                for nv in constraints[cid][0]:
                    if nv not in visited_vars:
                        visited_vars.add(nv)
                        stack.append(nv)

        if len(comp_vars) <= 24:
            var_idx = {v: i for i, v in enumerate(comp_vars)}
            local_cons = [([var_idx[v] for v in constraints[cid][0]], constraints[cid][1]) for cid in comp_cons]
            order = sorted(range(len(comp_vars)), key=lambda i: len(var_to_cons[comp_vars[i]]), reverse=True)
            n_vars = len(comp_vars)
            assign = [-1] * n_vars
            v_cons = [[] for _ in range(n_vars)]
            for lcid, (vs, _) in enumerate(local_cons):
                for vi in vs:
                    v_cons[vi].append(lcid)

            mine_counts = [0] * n_vars
            total_solutions = 0
            max_solutions = 6000

            def valid_partial(vi: int) -> bool:
                for lcid in v_cons[vi]:
                    vs, target = local_cons[lcid]
                    mines = 0
                    unassigned = 0
                    for u in vs:
                        if assign[u] == 1:
                            mines += 1
                        elif assign[u] == -1:
                            unassigned += 1
                    if mines > target or mines + unassigned < target:
                        return False
                return True

            def backtrack(step: int):
                nonlocal total_solutions
                if total_solutions >= max_solutions:
                    return
                if step == n_vars:
                    total_solutions += 1
                    for i in range(n_vars):
                        if assign[i] == 1:
                            mine_counts[i] += 1
                    return
                vi = order[step]
                for val in (0, 1):
                    assign[vi] = val
                    if valid_partial(vi):
                        backtrack(step + 1)
                    assign[vi] = -1

            backtrack(0)
            if 0 < total_solutions < max_solutions:
                for i, v in enumerate(comp_vars):
                    if ignore_flags and v in existing_flags:
                        continue
                    prob = mine_counts[i] / total_solutions
                    candidates.append((prob, v))

    # Fallback: estimate single-constraint probability if CSP components were too large
    if not candidates:
        for vs, rem in constraints:
            prob = rem / len(vs)
            for v in vs:
                if ignore_flags and v in existing_flags:
                    continue
                candidates.append((prob, v))

    if not candidates:
        return None
    # Pick lowest mine probability (tie-break closest to center of grid)
    cr, cc = rows / 2.0, cols / 2.0
    best_prob, best_pos = min(candidates, key=lambda item: (round(item[0], 4), (item[1][0] - cr) ** 2 + (item[1][1] - cc) ** 2))
    return best_pos, best_prob


def find_frontier_cells(grid: np.ndarray) -> list[tuple[int, int]]:
    """
    Return all UNOPENED cells adjacent to at least one revealed number (1..8)
    where that number is not touching a LOCKED cell.
    """
    rows, cols = grid.shape
    frontier: set[tuple[int, int]] = set()
    for r in range(rows):
        for c in range(cols):
            val = int(grid[r, c])
            if not (1 <= val <= 8):
                continue
            nbrs = list(get_neighbors(r, c, rows, cols))
            if any(int(grid[nr, nc]) in (LOCKED, UNKNOWN) for nr, nc in nbrs):
                continue
            for nr, nc in nbrs:
                if int(grid[nr, nc]) == UNOPENED:
                    frontier.add((nr, nc))
    return sorted(frontier)


def is_isolated_interior_pocket(
    grid: np.ndarray,
    target_pos: tuple[int, int],
    in_roi_fn=None,
    max_cells: int = 8,
) -> bool:
    """
    Return True only if target_pos belongs to a small UNOPENED pocket (<= max_cells)
    surrounded by revealed/locked cells inside the board, NOT touching screen/ROI
    edges and NOT touching any UNKNOWN cell.
    """
    rows, cols = grid.shape
    tr, tc = target_pos
    if int(grid[tr, tc]) != UNOPENED:
        return False
    pocket: set[tuple[int, int]] = {(tr, tc)}
    stack = [(tr, tc)]
    while stack:
        r, c = stack.pop()
        if r <= 2 or r >= rows - 3 or c <= 2 or c >= cols - 3:
            return False
        if in_roi_fn is not None and not in_roi_fn(r, c):
            return False
        for nr, nc in get_neighbors(r, c, rows, cols):
            nv = int(grid[nr, nc])
            if nv == UNKNOWN:
                return False
            if in_roi_fn is not None and not in_roi_fn(nr, nc):
                return False
            if nv == UNOPENED and (nr, nc) not in pocket:
                pocket.add((nr, nc))
                if len(pocket) > max_cells:
                    return False
                stack.append((nr, nc))
    return True


def plan_fast_clicks(
    grid: np.ndarray,
    safe_moves: list[tuple[int, int]],
    mine_moves: list[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    After flagging `mine_moves`, find satisfied number cells that can be
    left-clicked (chording) to open multiple safe cells at once.
    Returns (chord_cells, remaining_safe_cells).
    """
    rows, cols = grid.shape
    work = grid.copy()
    for pos in mine_moves:
        work[pos] = FLAG

    uncovered_safe = set(safe_moves)
    chord_cells: list[tuple[int, int]] = []

    # Greedily pick satisfied numbers that cover >= 2 uncovered safe cells
    candidates = []
    for r in range(rows):
        for c in range(cols):
            val = int(work[r, c])
            if not (1 <= val <= 8):
                continue
            flagged = 0
            unopened = []
            blocked = False
            for nr, nc in get_neighbors(r, c, rows, cols):
                nv = int(work[nr, nc])
                if nv in (LOCKED, UNKNOWN):
                    blocked = True
                    break
                if nv in (FLAG, MINE):
                    flagged += 1
                elif nv == UNOPENED:
                    unopened.append((nr, nc))
            if not blocked and flagged == val and unopened and all(u in uncovered_safe for u in unopened):
                candidates.append(((r, c), set(unopened)))

    # Sort by most safe cells covered
    candidates.sort(key=lambda item: len(item[1]), reverse=True)
    for num_pos, targets in candidates:
        newly_covered = targets & uncovered_safe
        if len(newly_covered) >= 2:
            chord_cells.append(num_pos)
            uncovered_safe -= newly_covered

    return chord_cells, sorted(uncovered_safe)
