#!/usr/bin/env python3
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import autochain as A
import det_lib as D
import minxrep as M


class PipelineRegressionTests(unittest.TestCase):
    def test_empty_coverage_is_zero(self):
        self.assertEqual(A.wwnd_coverage("000001", 1, np.empty((0, 2), int), None, 90), 0.0)

    def test_empty_grid_keeps_axis_direction(self):
        verts = np.array([[16.0, 16.0], [20.0, 16.0], [20.0, 20.0]])
        with mock.patch.object(A, "oriented", return_value=(verts, None, False, 90.0)), \
                mock.patch.object(A, "grid_points", return_value=np.empty((0, 2), int)):
            v, origin, origin_in, az, how, c0, c1 = A.orient("000001", 1, verts, [], None)
        np.testing.assert_array_equal(v, verts)
        self.assertEqual((az, c0, c1), (90.0, 0.0, 0.0))

    def test_empty_retrieval_summarizes_without_points(self):
        case = dict(res=np.empty((0, 14)), band=None, red=None, poly=np.array([[0.0, 0.0]]), direc=[])
        with mock.patch.object(M, "load_case", return_value=case), \
                mock.patch.object(M, "make_cost", return_value=SimpleNamespace(name="ncc", prepare=lambda b, r: None)), \
                mock.patch.object(M.json, "dump") as dump, contextlib.redirect_stdout(io.StringIO()):
            out, summary = M.run("O000001-B001")
        self.assertEqual(out, [])
        self.assertEqual(summary["n"], 0)
        self.assertEqual(summary["cams_per_pt"], 0.0)
        self.assertEqual(summary["matcher"]["pairs"], 0)
        dump.assert_called_once()

    def test_empty_results_file_gets_block_from_filename(self):
        res = np.empty((0, 14))
        with mock.patch.object(M, "parse_plume_file", return_value=(None, [], [], res)), \
                mock.patch.object(M, "l1b2"), mock.patch.object(M, "block_shifts", return_value=np.zeros(2, int)) as shifts, \
                mock.patch.object(M, "Band"):
            case = M.load_case("O000001-B001", "Blue", ref="/tmp/Plumes_O000001-B0001-SPNB01.txt")
        self.assertEqual(case["blk"], 1)
        self.assertEqual(len(case["res"]), 0)
        self.assertEqual(shifts.call_args.args[1:], (1, 2))

    def test_geometry_rows_filter_block_before_validity(self):
        res = np.zeros((2, 14))
        res[:, 1:3] = 1.0
        res[:, 3] = 86
        res[1, 1] = np.nan
        np.testing.assert_array_equal(M.same_block_geometry_rows(res), [True, False])

    def test_height_status_distinguishes_empty_and_below_gate(self):
        self.assertEqual(A.height_status(0, 0, 0), "no_grid_points")
        self.assertEqual(A.height_status(4, 0, 0), "no_retrieved_points")
        self.assertEqual(A.height_status(4, 4, 2), "below_gate")
        self.assertEqual(A.height_status(4, 4, 3), "ok")

    def test_empty_evaluation_has_no_pairs(self):
        res = np.zeros((1, 14))
        verts = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        with mock.patch.object(A, "iou_grid", return_value=(0.0, 1, 1)):
            out = A.evaluate(None, [], [], None, verts, None, res)
        self.assertEqual(out["n_pairs_wwnd"], 0)
        self.assertEqual(out["n_pairs_nownd"], 0)
        self.assertIsNone(out["med_wwnd_auto"])

    def test_collinear_points_use_agp_orientation(self):
        res = np.zeros((3, 14))
        res[:, 1:3] = 1.0
        res[:, 3] = 95
        res[:, 4] = [584, 620, 656]
        res[:, 5] = 16
        key = ("000001", 94, 96, (0, 0, 0))
        with mock.patch.dict(M._GP_CACHE, {key: (None, None)}, clear=True), \
                mock.patch.object(M, "grid_orientation", return_value=(1e-5, 0.0, 0.0, 1e-5, 0.0)) as grid:
            geom = M.GP("000001", 94, 96, np.zeros(3, int), res, 6371000.0, blk=95)
        grid.assert_called_once_with("000001", 95)
        self.assertTrue(np.isfinite(geom.M).all())
        self.assertGreater(min(np.linalg.norm(geom.vs), np.linalg.norm(geom.vl)), 0)

    def test_area_threshold_boundaries(self):
        rule = (0.3, 0.5)
        self.assertFalse(D.area_score_ok(0.3, 499.9, rule))
        self.assertTrue(D.area_score_ok(0.3001, 499.9, rule))
        self.assertFalse(D.area_score_ok(0.4, 500.0, rule))
        self.assertFalse(D.area_score_ok(0.5, 500.0, rule))
        self.assertTrue(D.area_score_ok(0.5001, 500.0, rule))

    def test_rejected_candidate_does_not_suppress(self):
        boxes = np.array([[0.0, 0.0, 100.0, 100.0], [10.0, 10.0, 90.0, 90.0]])
        scores = np.array([0.6, 0.4])
        areas = [600.0, 100.0]
        cands = [i for i in range(len(scores)) if D.area_score_ok(scores[i], areas[i], (0.3, 0.7))]
        keep = D.suppress(boxes[cands], scores[cands])
        self.assertEqual([cands[i] for i in keep], [1])

    def test_high_containment_ignores_low_pieces(self):
        boxes = np.array([[0.0, 0.0, 100.0, 100.0], [0.0, 0.0, 90.0, 90.0], [0.0, 0.0, 95.0, 95.0]])
        masks = [np.ones((100, 100), bool), np.zeros((100, 100), bool), np.zeros((100, 100), bool)]
        masks[0][40:60, 40:60] = False
        masks[1][10:30, 10:30] = True
        masks[2][40:60, 40:60] = True
        args = dict(kept=[1, 2], cands=[0], box=lambda i: boxes[i], mask=lambda i: masks[i], contain=0.8, ratio=1.5)
        self.assertEqual(D.containment_extras(**args), [])
        out = D.containment_extras(**args, piece_valid=lambda i, j: j != 2)
        self.assertEqual(out, [(0, [1])])


if __name__ == "__main__":
    unittest.main()
