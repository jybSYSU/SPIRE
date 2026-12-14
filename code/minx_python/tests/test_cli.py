import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from minxpy.cli import main, run_bundle
from minxpy.examples import demo_bundle
from minxpy.matching import MatchConfig
from test_matching_pipeline import image_bundle


ROOT = Path(__file__).resolve().parents[1]


def test_module_demo_and_saved_disparity_round_trip(tmp_path):
    demo_dir = tmp_path/"demo"
    process = subprocess.run([sys.executable, "-m", "minxpy", "demo", "--out", str(demo_dir)],
                             cwd=ROOT, text=True, capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    summary = json.loads(process.stdout)
    assert summary["n_valid"] == 5 and summary["demo_only"] is True
    assert summary["demo_max_height_error_m"] < 25.
    assert main(["retrieve", str(demo_dir/"demo_input.npz"), "--out", str(tmp_path/"roundtrip")]) == 0
    with np.load(demo_dir/"results.npz", allow_pickle=False) as a, np.load(tmp_path/"roundtrip/results.npz") as b:
        np.testing.assert_array_equal(a["quality_flag"], b["quality_flag"])
        np.testing.assert_allclose(a["height_agl_m"], b["height_agl_m"])
    with (demo_dir/"points.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5 and all(int(r["n_cameras"])>=2 for r in rows)
    assert "NaN" not in (demo_dir/"summary.json").read_text()


def test_images_cli_and_failed_output(tmp_path):
    bundle = image_bundle()
    input_path = tmp_path/"image_input.npz"
    np.savez_compressed(input_path, **bundle)
    assert main(["images", str(input_path), "--out", str(tmp_path/"images"),
                 "--stride", "1", "--patch-size", "11", "--search-radius", "8", "5"]) == 0
    bundle["correlations"] = np.full((5, 9), 0.1)
    failed = demo_bundle()
    failed["correlations"][:] = 0.1
    input_path = tmp_path/"bad_input.npz"
    np.savez_compressed(input_path, **failed)
    assert main(["retrieve", str(input_path), "--out", str(tmp_path/"failed")]) == 3
    summary = json.loads((tmp_path/"failed/summary.json").read_text())
    assert summary["n_valid"] == 0 and summary["median_height_agl_m"] is None
    with (tmp_path/"failed/points.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert all(r["height_agl_m"] == "" for r in rows)


def test_cli_rejects_wrong_coordinates_and_no_input_overwrite(tmp_path):
    bundle = demo_bundle()
    bundle["coordinate_system"] = np.array("SOM")
    with np.testing.assert_raises_regex(ValueError, "swath"):
        run_bundle(bundle, "retrieve", tmp_path/"wrong")
    del bundle["coordinate_system"]
    target = tmp_path/"results.npz"
    np.savez_compressed(target, **bundle)
    before = target.read_bytes()
    with np.testing.assert_raises_regex(ValueError, "overwrite"):
        run_bundle(bundle, "retrieve", tmp_path, input_path=target)
    assert target.read_bytes() == before


def test_cli_help_and_malformed_input(tmp_path):
    process = subprocess.run([sys.executable, "-m", "minxpy", "--help"],
                             cwd=ROOT, text=True, capture_output=True, timeout=10)
    assert process.returncode == 0
    np.savez(tmp_path/"missing.npz", garbage=np.zeros(1))
    process = subprocess.run([sys.executable, "-m", "minxpy", "retrieve",
                              str(tmp_path/"missing.npz"), "--out", str(tmp_path/"out")],
                             cwd=ROOT, text=True, capture_output=True, timeout=10)
    assert process.returncode == 2 and "missing NPZ arrays" in process.stderr


def test_publish_reproducible_demo_artifacts():
    # Retain a runnable demo bundle and outputs for local scientific review.
    out = ROOT/"examples/demo_run"
    assert main(["demo", "--out", str(out)]) == 0
    summary = json.loads((out/"summary.json").read_text())
    assert summary["n_valid"] == summary["expected_n_valid"] == 5
    assert summary["demo_max_height_error_m"] < 25.

def test_publish_image_demo_artifacts():
    out = ROOT/"examples/image_demo"
    out.mkdir(parents=True, exist_ok=True)
    bundle = image_bundle(windy=True)
    np.savez_compressed(out/"image_input.npz", **bundle)
    summary = run_bundle(bundle, "images", out, sample_stride=1,
                         search_radius_rc=(12, 5), match_cfg=MatchConfig(patch_size=11))
    assert summary["n_valid"] == 1
    assert abs(summary["median_height_agl_m"]-2200.) < 30.
    with np.load(out/"results.npz", allow_pickle=False) as data:
        assert data["match_status"].tolist() == [["good", "reference", "good"]]
