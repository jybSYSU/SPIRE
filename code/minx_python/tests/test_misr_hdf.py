"""Integration checks against downloaded MISR HDF4 inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT/"data/validation_case_20170702/raw"
OUT = ROOT/"results/validation_case_20170702"
HDF_PYTHON = Path(os.environ.get("MISR_HDF_PYTHON", sys.executable))


def test_downloaded_hdf4_files_and_block_40():
    files = list(RAW.glob("*.hdf"))+list(RAW.glob("*.hdf.part"))
    if len(files) < 5 or not HDF_PYTHON.exists():
        pytest.skip("real-case HDF inputs or HDF4 runtime are unavailable")
    process = subprocess.run(
        [str(HDF_PYTHON), str(ROOT/"scripts/inspect_misr_case.py"),
         "--raw-dir", str(RAW), "--out", str(OUT), "--block", "40", "--finalize"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert process.returncode == 0, process.stderr+"\n"+process.stdout
    report = json.loads((OUT/"hdf_inventory.json").read_text())
    assert not report["errors"]
    assert len(report["files"]) >= 5
    assert all(f["hdf4_magic_valid"] and len(f["sha256"]) == 64 for f in report["files"])
    for record in report["files"]:
        inspection = json.loads((OUT/(Path(record["path"]).name+".inspection.json")).read_text())
        assert inspection["n_datasets"] > 0
        if "GRP_TERRAIN" in record["path"]:
            fields = {d["name"]: d for d in inspection["datasets"]}
            assert "Red Radiance/RDQI" in fields
            stats = fields["Red Radiance/RDQI"]["block_stats"]
            assert stats["block"] == 40 and stats["n_finite"] > 0
            assert sum(stats["rdqi_counts"].values()) == stats["shape"][0]*stats["shape"][1]

def test_real_case_geolocation_and_input_preparation():
    if not list(RAW.glob("*AN*.hdf")) or not HDF_PYTHON.exists():
        pytest.skip("real-case HDF inputs or HDF4 runtime are unavailable")
    process = subprocess.run(
        [str(HDF_PYTHON), str(ROOT/"scripts/prepare_misr_case.py"),
         "--raw-dir", str(RAW), "--out", str(OUT/"prepared"),
         "--block", "40", "--run-pilot"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert process.returncode == 0, process.stderr+"\n"+process.stdout
    metadata = json.loads((OUT/"prepared/prepared_case_metadata.json").read_text())
    assert metadata["roi_pixel_count"] > 0
    assert metadata["cameras"] == ["Af", "An", "Aa"]
    latitude, longitude = metadata["source_geolocation"]
    assert abs(latitude-62.689) < 0.02 and abs(longitude-102.958) < 0.05
    assert (OUT/"prepared/camera_roi_preview.png").exists()
    assert metadata["pilot_summary"]["n_points"] > 0
    assert metadata["pilot_summary"]["mode"] == "zero_wind"

def test_real_case_nine_camera_preparation():
    if len(list(RAW.glob("*GRP_TERRAIN*.hdf"))) < 9 or not HDF_PYTHON.exists():
        pytest.skip("nine-camera case inputs are unavailable")
    cameras = ["Df", "Cf", "Bf", "Af", "An", "Aa", "Ba", "Ca", "Da"]
    process = subprocess.run(
        [str(HDF_PYTHON), str(ROOT/"scripts/prepare_misr_case.py"),
         "--raw-dir", str(RAW), "--out", str(OUT/"prepared_nine"),
         "--block", "40", "--run-pilot", "--cameras", *cameras],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    assert process.returncode == 0, process.stderr+"\n"+process.stdout
    metadata = json.loads((OUT/"prepared_nine/prepared_case_metadata.json").read_text())
    assert metadata["cameras"] == cameras
    assert metadata["source_nearest_grid_terrain_m"] == 293.
    assert metadata["roi_pixel_count"] == 291
    assert metadata["pilot_summary"]["n_points"] == 291
    assert metadata["pilot_summary"]["n_valid"] > 0
    assert "no original MINX accuracy comparison" in metadata["pilot_summary"]["validation_status"]

def test_completed_download_manifest_resume_without_network():
    if len(list(RAW.glob("*.hdf"))) < 11 or not HDF_PYTHON.exists():
        pytest.skip("completed real-case downloads are unavailable")
    process = subprocess.run(
        [str(HDF_PYTHON), str(ROOT/"scripts/download_misr_case.py"),
         "--manifest", str(ROOT/"data/validation_case_20170702/manifest.json"),
         "--raw-dir", str(RAW), "--out", str(OUT/"download_report.json")],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stderr+"\n"+process.stdout
    report = json.loads((OUT/"download_report.json").read_text())
    assert report["n_success"] == 11 and report["n_failed"] == 0
    assert all(f["status"] == "already_present" for f in report["files"])
