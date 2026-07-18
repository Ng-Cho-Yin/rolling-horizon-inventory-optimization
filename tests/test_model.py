"""Basic reproducibility checks for the public synthetic example."""

import unittest
from pathlib import Path

from src.model import load_case, run_simulation


ROOT = Path(__file__).resolve().parents[1]


class SyntheticDemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = load_case(ROOT / "data" / "synthetic")

    def test_all_containers_are_collected(self):
        summary, _rows = run_simulation(self.case, horizon_days=5)
        self.assertEqual(summary["containers_collected"], len(self.case["containers"]))

    def test_rolling_horizon_beats_one_day_planning(self):
        one_day, _rows = run_simulation(self.case, horizon_days=1)
        rolling, _rows = run_simulation(self.case, horizon_days=5)
        self.assertLess(rolling["total"], one_day["total"])

    def test_no_ending_backlog(self):
        summary, _rows = run_simulation(self.case, horizon_days=5)
        self.assertAlmostEqual(summary["ending_backlog_units"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
