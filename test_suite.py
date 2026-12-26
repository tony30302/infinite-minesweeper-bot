import unittest
import numpy as np

from main import AutoPlayState, SPEED_PRESETS
from solver import best_guess_cell, find_bad_flags, plan_fast_clicks, solve_board
from vision import EMPTY, FLAG, UNOPENED, has_popup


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

    def test_best_guess_cell_probability(self):
        grid = np.array([
            [UNOPENED, UNOPENED],
            [1, 1],
        ], dtype=np.int8)
        guess = best_guess_cell(grid, ignore_flags=True)
        self.assertIsNotNone(guess)
        _, prob = guess
        self.assertAlmostEqual(prob, 0.5)

    def test_has_popup_rejects_brown_bg_with_full_gridline(self):
        synth = np.full((600, 1000, 3), (36, 47, 56), dtype=np.uint8)
        synth[220:222, :] = (40, 170, 200)
        self.assertFalse(has_popup(synth))


class TestAcceptanceReliability(unittest.TestCase):
    def test_1_tile_size_jump_rejected_and_no_rezoom(self):
        state = AutoPlayState(zoom_cooldown=0)
        ts1, rezoom1, _ = state.validate_tile_size(39.0, has_features=True, in_void=False)
        self.assertAlmostEqual(ts1, 39.0)
        self.assertFalse(rezoom1)

        # 2x jump (78px) and 0.5x jump (19.5px) must be rejected without triggering REZOOM
        ts2, rezoom2, msg2 = state.validate_tile_size(78.0, has_features=True, in_void=False)
        self.assertAlmostEqual(ts2, 39.0)
        self.assertFalse(rezoom2)
        self.assertTrue(msg2 and msg2.startswith("REJECT_JUMP"))
        self.assertAlmostEqual(state.last_valid_tile_size, 39.0)

        ts3, rezoom3, _ = state.validate_tile_size(19.5, has_features=True, in_void=False)
        self.assertAlmostEqual(ts3, 39.0)
        self.assertFalse(rezoom3)

    def test_2_void_frames_keep_stable_tile_size_and_no_zoom(self):
        state = AutoPlayState(zoom_cooldown=0)
        state.validate_tile_size(39.0, has_features=True, in_void=False)
        steps = []
        for noisy_ts in (22.0, 75.0, 18.0, 90.0, 25.0):
            active_ts, rezoom, _ = state.validate_tile_size(noisy_ts, has_features=False, in_void=True)
            self.assertFalse(rezoom)
            self.assertAlmostEqual(active_ts, 39.0)
            self.assertAlmostEqual(state.last_valid_tile_size, 39.0)
            steps.append(max(240, int(active_ts * 12)))
        self.assertEqual(steps, [468, 468, 468, 468, 468])

    def test_3_overshoot_backtracks_via_camera_delta_and_recovers(self):
        state = AutoPlayState()
        state.mark_valid_anchor(loop_idx=1, tile_size=39.0)
        state.record_drag(468.0, 0.0)
        self.assertEqual(state.camera, (468.0, 0.0))

        action, vec, step_px = state.plan_void_recovery_move(39.0)
        self.assertEqual(action, "backtrack")
        self.assertEqual(vec, (-468.0, 0.0))
        self.assertEqual(step_px, 468)

        state.record_drag(-468.0, 0.0)
        self.assertEqual(state.camera, (0.0, 0.0))
        state.mark_valid_anchor(loop_idx=3, tile_size=39.0)
        self.assertEqual(state.void_backtrack_count, 0)

    def test_4_void_recovery_caps_at_3_backtracks_then_spiral_then_stop(self):
        state = AutoPlayState()
        state.mark_valid_anchor(loop_idx=1, tile_size=39.0)
        state.record_drag(1200.0, 0.0)
        actions = []
        for _ in range(10):
            action, vec, step_px = state.plan_void_recovery_move(39.0)
            actions.append(action)
            if action == "stop":
                break
            if action == "backtrack" and vec is not None:
                norm = (vec[0] ** 2 + vec[1] ** 2) ** 0.5
                state.record_drag(vec[0] / norm * step_px, vec[1] / norm * step_px)
        self.assertEqual(actions.count("backtrack"), 3)
        self.assertEqual(actions.count("spiral"), 4)
        self.assertEqual(actions[-1], "stop")

    def test_6_speed_presets_and_min_hover(self):
        self.assertEqual(SPEED_PRESETS, [0.75, 1.0, 1.25, 1.5])
        for sp in SPEED_PRESETS:
            hover = max(0.02, 0.045 / sp)
            self.assertGreaterEqual(hover, 0.02)


if __name__ == "__main__":
    unittest.main()
