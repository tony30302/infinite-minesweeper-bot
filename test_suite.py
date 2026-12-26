import os
import tempfile
import unittest
import cv2
import numpy as np

import calibration
from main import AutoPlayState, SPEED_PRESETS, build_ordered_click_plan, has_interior_frontier_cells
from solver import (
    best_guess_cell,
    find_bad_flags,
    is_isolated_interior_pocket,
    plan_fast_clicks,
    solve_board,
)
from vision import EMPTY, FLAG, LOCKED, UNKNOWN, UNOPENED, detect_text_masks, find_popup_use_ticket_pos, has_popup, parse_board


class TestSolverAndVision(unittest.TestCase):
    def test_solve_board_basic_mine_and_safe(self):
        grid = np.full((3, 3), EMPTY, dtype=np.int8)
        grid[1, 1] = 1
        grid[0, 0] = UNOPENED
        safe, mines = solve_board(grid, ignore_flags=True)
        self.assertEqual(safe, [])
        self.assertEqual(mines, [(0, 0)])

    def test_plan_fast_clicks_chording(self):
        grid = np.array([
            [UNOPENED, 1, UNOPENED],
            [1, EMPTY, UNOPENED],
            [EMPTY, EMPTY, EMPTY],
        ], dtype=np.int8)
        safe, mines = solve_board(grid, ignore_flags=True)
        self.assertEqual(mines, [(0, 0)])
        self.assertEqual(set(safe), {(0, 2), (1, 2)})
        chords, rem = plan_fast_clicks(grid, safe, mines)
        self.assertIn((0, 1), chords)
        self.assertEqual(rem, [])

    def test_find_bad_flags(self):
        grid = np.array([
            [FLAG, 1, UNOPENED],
            [EMPTY, EMPTY, 1],
            [EMPTY, EMPTY, EMPTY],
        ], dtype=np.int8)
        self.assertEqual(find_bad_flags(grid), [(0, 0)])

    def test_has_popup_rejects_brown_bg_with_full_gridline(self):
        synth = np.full((600, 1000, 3), (36, 47, 56), dtype=np.uint8)
        synth[220:222, :] = (40, 170, 200)
        self.assertFalse(has_popup(synth))

    def test_find_popup_use_ticket_pos_on_dialog(self):
        img = np.zeros((525, 1024, 3), dtype=np.uint8)
        img[200:340, 320:700] = (36, 47, 56)  # dark brown dialog
        img[191, 320:700] = (40, 170, 200)    # top gold border
        img[238, 320:700] = (40, 170, 200)    # divider gold line
        pos = find_popup_use_ticket_pos(img)
        self.assertIsNotNone(pos)
        bx, by = pos
        self.assertEqual(bx, 512)
        self.assertTrue(290 <= by <= 350)


class TestStabilitySpec(unittest.TestCase):
    def test_1_text_covered_cells_marked_unknown_and_not_clicked(self):
        img = np.full((320, 480, 3), (30, 30, 40), dtype=np.uint8)
        cv2.putText(img, "Locked - auto-recovers in 08:58", (90, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 2)
        masks = detect_text_masks(img, tile_size=32.0)
        self.assertGreater(len(masks), 0)
        grid, _, _ = parse_board(img, top_margin=10, bottom_margin=10, locked_tile_size=32.0)
        self.assertGreater(int((grid == UNKNOWN).sum()), 0)
        safe, mines = solve_board(grid, ignore_flags=True)
        for pos in safe + mines:
            self.assertNotEqual(int(grid[pos]), UNKNOWN)

    def test_2_numbers_adjacent_to_unknown_excluded_from_deduction(self):
        grid = np.full((5, 5), EMPTY, dtype=np.int8)
        grid[2, 2] = 1
        grid[2, 1] = UNOPENED
        grid[2, 3] = UNKNOWN
        safe, mines = solve_board(grid, ignore_flags=True)
        self.assertEqual(safe, [])
        self.assertEqual(mines, [])

    def test_3_protruding_locked_text_outside_chunk_is_masked(self):
        img = np.full((420, 640, 3), (20, 25, 35), dtype=np.uint8)
        # Draw white text extending wide beyond a single chunk
        cv2.putText(img, "Locked - auto-recovers in 04:12", (80, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)
        masks = detect_text_masks(img, tile_size=33.0)
        self.assertTrue(any((x2 - x1) >= 260 for x1, y1, x2, y2 in masks))

    def test_4_locked_tile_size_ignores_2x_raw_jump_and_slices_with_locked(self):
        state = AutoPlayState(last_valid_tile_size=39.0, zoom_cooldown=0)
        locked, recal, msg = state.check_raw_health(78.0, has_features=True, in_void=False)
        self.assertAlmostEqual(locked, 39.0)
        self.assertFalse(recal)
        self.assertTrue(msg and msg.startswith("REJECT_JUMP"))

        img = np.zeros((400, 600, 3), dtype=np.uint8)
        grid, _, used_ts = parse_board(img, top_margin=10, bottom_margin=10, locked_tile_size=39.0)
        self.assertAlmostEqual(used_ts, 39.0)

    def test_5_new_profile_created_when_window_size_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig = calibration.CAL_FILE
            calibration.CAL_FILE = os.path.join(tmp, "cal.json")
            try:
                roi_a = {"left": 50, "top": 100, "width": 1600, "height": 800}
                roi_b = {"left": 50, "top": 100, "width": 1200, "height": 700}
                p1 = calibration.save_calibration_profile({"width": 1920, "height": 1080}, roi_a, 33.0, 0.95)
                p2 = calibration.save_calibration_profile({"width": 1440, "height": 900}, roi_b, 42.5, 0.92)
                self.assertNotEqual(p1["key"], p2["key"])
                loaded_a = calibration.load_calibration_profile({"width": 1920, "height": 1080}, roi_a)
                loaded_b = calibration.load_calibration_profile({"width": 1440, "height": 900}, roi_b)
                self.assertAlmostEqual(loaded_a["tile_size"], 33.0)
                self.assertAlmostEqual(loaded_b["tile_size"], 42.5)
            finally:
                calibration.CAL_FILE = orig

    def test_6_first_void_frame_backtracks_50_percent_immediately(self):
        state = AutoPlayState(last_valid_tile_size=39.0)
        state.record_drag(280.0, 0.0)
        action, vec, step_px = state.plan_void_recovery_move(39.0)
        self.assertEqual(action, "backtrack")
        self.assertEqual(vec, (-280.0, 0.0))
        self.assertEqual(step_px, 140)  # 50% of 280px immediately

    def test_7_edge_only_frontier_does_not_reset_camera_anchor(self):
        grid = np.full((12, 12), EMPTY, dtype=np.int8)
        edge_frontier = [(1, 4), (1, 5), (2, 4)]
        self.assertFalse(has_interior_frontier_cells(grid, edge_frontier))
        state = AutoPlayState()
        state.record_drag(200.0, 0.0)
        updated = state.try_update_anchor(loop_idx=5, has_features=True, has_interior_frontier=False)
        self.assertFalse(updated)
        self.assertEqual(state.camera, (200.0, 0.0))

    def test_8_50_percent_guess_blocked_near_edge_or_unknown(self):
        # Edge-adjacent pocket -> NOT isolated -> 50% guess blocked
        grid_edge = np.full((10, 10), EMPTY, dtype=np.int8)
        grid_edge[1, 4] = UNOPENED
        grid_edge[1, 5] = UNOPENED
        self.assertFalse(is_isolated_interior_pocket(grid_edge, (1, 4)))

        # Interior pocket touching UNKNOWN -> NOT isolated -> 50% guess blocked
        grid_unk = np.full((10, 10), EMPTY, dtype=np.int8)
        grid_unk[5, 5] = UNOPENED
        grid_unk[5, 6] = UNKNOWN
        self.assertFalse(is_isolated_interior_pocket(grid_unk, (5, 5)))

        # Clean interior pocket surrounded by EMPTY/numbers -> isolated -> allowed
        grid_ok = np.full((10, 10), EMPTY, dtype=np.int8)
        grid_ok[5, 5] = UNOPENED
        grid_ok[5, 6] = UNOPENED
        grid_ok[4, 5] = 1
        self.assertTrue(is_isolated_interior_pocket(grid_ok, (5, 5)))

    def test_9_safe_cells_open_before_non_chord_deduced_mines(self):
        grid = np.full((6, 6), EMPTY, dtype=np.int8)
        grid[2, 2] = 1
        grid[2, 3] = UNOPENED
        centers = [[(c * 40 + 20, r * 40 + 20) for c in range(6)] for r in range(6)]
        roi = {"left": 0, "top": 0, "width": 240, "height": 240}
        actions, _ = build_ordered_click_plan(grid, centers, 0, 0, roi, safe_moves=[(1, 1)], mine_moves=[(2, 3)])
        self.assertEqual(actions[0], ((1, 1), "left"))
        self.assertEqual(actions[1], ((2, 3), "right"))


if __name__ == "__main__":
    unittest.main()
