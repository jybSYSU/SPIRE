import json
import subprocess
import sys
from pathlib import Path
import pytest
from minxpy.validation import run_stress_audit


def test_stress_audit():
    root = Path(__file__).resolve().parents[1]
    process = subprocess.run(
        [sys.executable, "-m", "minxpy.validation", "--out",
         str(root/"results/validation_20261010"), "--cases", "192", "--seed", "20261010"],
        cwd=root, capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stderr or process.stdout
    report = json.loads(process.stdout)
    assert report["n_total"] == 2112
    assert report["passed"], report["checks"]
    saved = json.loads((root/"results/validation_20261010/stress_report.json").read_text())
    assert saved["seed"] == 20261010
    assert saved["n_total"] == 2112


def test_stress_audit_invalid_count(tmp_path):
    with pytest.raises(ValueError):
        run_stress_audit(tmp_path, n_per_scenario=0)
