"""Checks for stress_test/: certificate formulas and the exact linear-loop routines."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stress_test import certificates as cert
from stress_test import linear_loops as ll


class Certificates(unittest.TestCase):
    def test_gamma_closed_form(self):
        for h in (1, 2, 7, 40):
            for ell in (1, 3, 16):
                for q in (.5, .9):
                    self.assertAlmostEqual(cert.gamma(h, ell, q), cert.gamma_brute(h, ell, q, 5000), places=12)

    def test_note_numbers(self):
        self.assertEqual(next(h for h in range(1, 200) if cert.delay_gain(h, 1, 1.5, 3, .9) < 1), 95)
        self.assertEqual(cert.ell_min(60, 1.5, 3, .9), 58)
        self.assertAlmostEqual(cert.best_rate(95, 1, 1.5, 3, .9), .949, places=3)

    def test_matches_original_runner(self):
        # final simulations/run.py uses C = 1 and the same closed form.
        lam, Cb, rate = cert.transient(27, 1, 1., .5, .9)
        q = math.sqrt(.9)
        self.assertAlmostEqual(lam, .5 / .9 * q ** 27 / (1 - q))
        self.assertAlmostEqual(rate, q)


class Loops(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.A = .6 * np.linalg.qr(rng.normal(size=(3, 3)))[0]
        self.F = -.8 * np.eye(3)
        self.K = self.F - self.A
        self.B = np.eye(3)

    def test_rate_matches_simulation(self):
        for h, ell in ((2, 1), (3, 2), (5, 4)):
            rate = ll.spectral_rate(self.A, self.B, self.K, self.F, h, ell)
            imp = ll.impulse_norms(self.A, self.B, self.K, self.F, h, ell, steps=600)[0]
            empirical = (imp[-1] / imp[-1 - 50 * ell]) ** (1 / (50 * ell))
            self.assertAlmostEqual(rate, empirical, delta=.02)

    def test_one_step_delay_is_state_feedback(self):
        # h = l = 1: u = K x, so the loop is A + K = F.
        self.assertAlmostEqual(ll.spectral_rate(self.A, self.B, self.K, self.F, 1, 1), .8)

    def test_window_array_matches_blocks(self):
        arr = ll.window_array(self.A, self.B, self.K, self.F, 6, 2, 20)
        blocks = ll.window_blocks(self.A, self.B, self.K, self.F, 6, 2, 20)
        np.testing.assert_allclose(arr[9, 3], blocks[9][3])


if __name__ == "__main__":
    unittest.main()
