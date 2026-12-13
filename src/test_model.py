import unittest

import numpy as np

from model import Config, call, gini, match, simulate, spread


class ModelTests(unittest.TestCase):
    def test_pricing(self):
        self.assertAlmostEqual(call(100, 100, 1, 0.2)[0], 7.9655674554, places=8)
        for price in [50, 100, 150]:
            value, delta = spread(price, 100, 10, 0.2, 0.3)
            self.assertTrue(0 <= value <= 10 and 0 <= delta <= 1)
            h = 1e-3
            up = spread(price + h, 100, 10, 0.2, 0.3)[0]
            down = spread(price - h, 100, 10, 0.2, 0.3)[0]
            self.assertAlmostEqual(delta, (up - down) / (2 * h), places=7)

    def test_gini(self):
        self.assertAlmostEqual(gini(np.ones(120)), 0)
        self.assertAlmostEqual(gini(np.array([0.0, 0.0, 1.0])), 2 / 3)

    def test_matching(self):
        cash = np.array([100.0, 0.0])
        shares = np.array([0.0, 1.0])
        cash_after, shares_after, fee, _ = match(
            np.array([1.0, -1.0]), cash, shares, np.zeros(2), 100, 101, 0.001
        )
        self.assertAlmostEqual(cash_after.sum() + fee, 100)
        self.assertAlmostEqual(shares_after.sum(), 1)
        self.assertTrue(np.min(cash_after) > -1e-10)

    def test_ledger_and_determinism(self):
        config = Config(steps=100, burn=20, impact=1)
        first_run = simulate(config, 17)
        second_run = simulate(config, 17)
        self.assertEqual(first_run, second_run)
        self.assertLess(first_run["conservation_error"], 1e-6)


if __name__ == "__main__":
    unittest.main()
