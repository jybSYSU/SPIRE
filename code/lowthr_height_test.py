#!/usr/bin/env python3
import unittest

import numpy as np
import pandas as pd

import lowthr_height as L


class LowThrHeightTests(unittest.TestCase):
    def test_stratified_sample_reallocates_and_weights(self):
        rows = []
        for stratum, n in (("a", 2), ("b", 8), ("c", 20)):
            for i in range(n):
                rows.append(dict(orbit=f"{i:06d}", blk=i + 1, rank=1, stratum=stratum, value=i))
        d = pd.DataFrame(rows)
        d["orbit"] = [f"{i:06d}" for i in range(len(d))]
        out = L.stratified_sample(d, 15, 7)
        self.assertEqual(len(out), 15)
        self.assertEqual(out.loc[out.stratum == "a", "stratum_n_selected"].iloc[0], 2)
        self.assertTrue(out.case_id.is_unique)
        for stratum, q in out.groupby("stratum"):
            available = int((d.stratum == stratum).sum())
            self.assertTrue(np.allclose(q.weight, available / len(q)))
        self.assertEqual(L.stratified_sample(d, 15, 7).case_id.tolist(), out.case_id.tolist())

    def test_weighted_median(self):
        self.assertEqual(L.weighted_median([0, 100], [9, 1]), 0.0)
        self.assertEqual(L.weighted_median([0, 100], [1, 9]), 100.0)
        self.assertIsNone(L.weighted_median([np.nan], [1]))

    def test_weighted_stats_counts_failed_gate_as_no_height(self):
        d = pd.DataFrame(dict(weight=[1, 1, 2], gate=[True, False, False],
                              error=[None, "failed", None], dh=[100.0, np.nan, -100.0]))
        s = L.weighted_stats(d)
        self.assertAlmostEqual(s["run_success"], 0.75)
        self.assertAlmostEqual(s["gate"], 0.25)
        self.assertAlmostEqual(s["comparable"], 0.75)
        self.assertAlmostEqual(s["bias_median"], -100.0)
        self.assertAlmostEqual(s["medae"], 100.0)
        self.assertAlmostEqual(s["within250"], 1.0)

    def test_weighted_stats_without_height_column(self):
        d = pd.DataFrame(dict(weight=[1, 2], gate=[False, False], error=["x", "y"]))
        s = L.weighted_stats(d)
        self.assertEqual(s["run_success"], 0.0)
        self.assertEqual(s["comparable"], 0.0)
        self.assertIsNone(s["bias_median"])


if __name__ == "__main__":
    unittest.main()
