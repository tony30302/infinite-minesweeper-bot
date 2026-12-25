import unittest
import numpy as np

from solver import best_guess_cell, find_bad_flags, plan_fast_clicks, solve_board
from vision import EMPTY, FLAG, UNOPENED, has_popup


class TestSolverAndVision(unittest.TestCase):
    def test_solve_board_basic_mine_and_safe(self):
        # 3x3 board with center=1 and 1 unopened corner -> that corner must be a mine
        grid = np.full((3, 3), EMPTY, dtype=np.int8)
        grid[1, 1] = 1
        grid[0, 0] = UNOPENED
        safe, mines = solve_board(grid, ignore_flags=True)
        self.assertEqual(safe, [])
        self.assertEqual(mines, [(0, 0)])

    def test_plan_fast_clicks_chording(self):
        # (1,0)=1 forces (0,0) to be a mine, satisfying (0,1)=1 so (0,2) & (1,2) are safe via chord (0,1)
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
        # (1,2)=1 forces (0,2) to be a mine, so (0,1)=1 is satisfied and FLAG at (0,0) is proven safe
        grid = np.array([
            [FLAG, 1, UNOPENED],
            [EMPTY, EMPTY, 1],
            [EMPTY, EMPTY, EMPTY],
        ], dtype=np.int8)
        self.assertEqual(find_bad_flags(grid), [(0, 0)])

    def test_best_guess_cell_probability(self):
        # Genuine 50/50 ambiguity: two unopened cells sharing a '1'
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


if __name__ == "__main__":
    unittest.main()
