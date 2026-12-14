"""Deterministic stress audit for MINX Python retrieval.

Synthetic spherical forward inputs exercise the implementation; they are not
independent satellite truth. Independent planar/IDL-equation tests are in tests/.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import platform
import time
import numpy as np
from . import __version__
from .examples import synthetic_disparities
from .geometry import CameraGeometry, DEFAULT_CAMERA_TIMES_S, geocentric_radius
from .retrieval import RetrievalConfig, QualityFlag, retrieve_point

SCENARIOS = (
    "ideal", "terrain_relief", "pixel_noise_0_10", "pixel_noise_0_25",
    "one_camera_outlier", "two_comparison_cameras", "one_comparison_camera",
    "near_along_2_deg", "exact_along", "near_along_5_deg_noise", "wind_direction_error_5_deg",
)


def _stats(rows):
    valid = [row for row in rows if row["valid"]]
    errors = np.array([row["height_error_m"] for row in valid])
    wind_errors = np.array([row["wind_vector_error_ms"] for row in valid])
    summary = {
        "n": len(rows), "n_valid": len(valid),
        "valid_fraction": len(valid)/len(rows) if rows else 0.,
        "height_bias_m": float(np.mean(errors)) if len(errors) else None,
        "height_mae_m": float(np.mean(np.abs(errors))) if len(errors) else None,
        "height_rmse_m": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
        "height_abs_error_p95_m": float(np.percentile(np.abs(errors), 95)) if len(errors) else None,
        "height_abs_error_max_m": float(np.max(np.abs(errors))) if len(errors) else None,
        "wind_vector_rmse_ms": float(np.sqrt(np.mean(wind_errors**2))) if len(wind_errors) else None,
        "valid_with_height_error_over_250m": sum(abs(row["height_error_m"])>250 for row in valid),
        "quality_flag_counts": {str(flag): sum(row["quality_flag"]==flag for row in rows)
                                for flag in sorted({row["quality_flag"] for row in rows})},
    }
    return summary


def run_stress_audit(output_dir, *, n_per_scenario=192, seed=20261010):
    if not isinstance(n_per_scenario, int) or n_per_scenario < 1:
        raise ValueError("n_per_scenario must be a positive integer")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base_cases = []
    for i in range(n_per_scenario):
        terrain = float(rng.uniform(0, 1800))
        agl = float(rng.uniform(700, 5000))
        heading = float(rng.uniform(25, 155)+(180 if i%2 else 0))
        speed = float(rng.uniform(1, 24))
        latitude = float(rng.uniform(-70, 70))
        z = np.zeros((9, 2))
        z[:, 1] = [-70.5, -60., -45.6, -26.1, 0., 26.1, 45.6, 60., 70.5]
        z[:, 0] = rng.uniform(-2, 2)+np.linspace(-0.15, 0.15, 9)
        z[:, 1] += float(rng.uniform(-0.8, 0.8))
        relief = rng.uniform(-450, 450, 9)
        relief[4] = 0.
        base_cases.append((terrain, agl, heading, speed, latitude, z, relief))
    cfg = RetrievalConfig(max_height_ellipsoid_m=9000.)
    rows = []
    start = time.perf_counter()
    for scenario in SCENARIOS:
        # Same random perturbations on every rerun, independent of scenario order.
        srng = np.random.default_rng(seed+SCENARIOS.index(scenario)+1)
        for i, (terrain, agl, heading, speed, latitude, z, relief) in enumerate(base_cases):
            heights = np.full(9, terrain)
            if scenario == "terrain_relief":
                heights += relief
            g = CameraGeometry(z, heights, DEFAULT_CAMERA_TIMES_S, float(geocentric_radius(latitude)))
            if scenario == "near_along_2_deg":
                heading = 2. if i%2 == 0 else 182.
            elif scenario == "near_along_5_deg_noise":
                heading = 5. if i%2 == 0 else 185.
            elif scenario == "exact_along":
                heading = 0. if i%2 == 0 else 180.
            velocity = speed*np.array([np.sin(np.deg2rad(heading)), np.cos(np.deg2rad(heading))])
            truth_h = terrain+agl
            d = synthetic_disparities(g, truth_h, *velocity)
            corr = np.full(9, 0.95)
            corr[4] = np.nan
            if scenario.startswith("pixel_noise") or scenario == "near_along_5_deg_noise":
                sigma = 0.1 if scenario.endswith("0_10") or scenario == "near_along_5_deg_noise" else 0.25
                d += srng.normal(0, sigma, d.shape)
                d[4] = 0.
            elif scenario == "one_camera_outlier":
                cam = [0, 1, 2, 3, 5, 6, 7, 8][i%8]
                d[cam] += [8., -12.]
            elif scenario in ("two_comparison_cameras", "one_comparison_camera"):
                corr[:] = np.nan
                corr[3] = 0.95
                if scenario == "two_comparison_cameras":
                    corr[5] = 0.95
            input_heading = heading+5. if scenario == "wind_direction_error_5_deg" else heading
            r = retrieve_point(d, corr, g, input_heading, cfg)
            row = dict(scenario=scenario, case_index=i, valid=bool(r.valid),
                       quality_flag=int(r.quality_flag), latitude_deg=latitude,
                       heading_deg=heading, input_heading_deg=input_heading, truth_height_ellipsoid_m=truth_h,
                       truth_height_agl_m=agl, truth_wind_speed_ms=speed,
                       predicted_height_ellipsoid_m=float(r.height_ellipsoid_m) if r.valid else None,
                       height_error_m=float(r.height_ellipsoid_m-truth_h) if r.valid else None,
                       wind_vector_error_ms=float(np.hypot(r.wind_cross_ms-velocity[0], r.wind_along_ms-velocity[1])) if r.valid else None,
                       n_cameras_used=len(r.cameras_used),
                       height_camera_spread_m=float(r.height_camera_spread_m) if r.valid else None)
            rows.append(row)
    elapsed = time.perf_counter()-start
    groups = {scenario: _stats([row for row in rows if row["scenario"]==scenario])
              for scenario in SCENARIOS}
    checks = {
        "ideal_all_valid": groups["ideal"]["n_valid"] == n_per_scenario,
        "ideal_max_error_below_50m": (groups["ideal"]["height_abs_error_max_m"] is not None
                                    and groups["ideal"]["height_abs_error_max_m"] < 50),
        "one_comparison_camera_rejected": groups["one_comparison_camera"]["n_valid"] == 0,
        "exact_along_rejected": groups["exact_along"]["n_valid"] == 0,
        "clipped_near_along_rejected": groups["near_along_2_deg"]["n_valid"] == 0,
    }
    report = {
        "implementation": "minxpy", "version": __version__, "seed": seed,
        "n_per_scenario": n_per_scenario, "n_total": len(rows),
        "python": platform.python_version(), "numpy": np.__version__,
        "elapsed_s": elapsed, "retrieval_config": {
            "min_height_agl_m": cfg.min_height_agl_m,
            "max_height_ellipsoid_m": cfg.max_height_ellipsoid_m,
            "max_wind_ms": cfg.max_wind_ms,
        }, "scenarios": groups, "checks": checks, "passed": all(checks.values()),
        "evidence_scope": "Synthetic spherical forward model plus perturbations. Does not establish real-scene accuracy or full IDL equivalence.",
        "metrics_scope": "Errors are calculated only for valid outputs; coverage is reported separately.",
    }
    with (out/"stress_cases.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/"stress_report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=192)
    parser.add_argument("--seed", type=int, default=20261010)
    args = parser.parse_args(argv)
    report = run_stress_audit(args.out, n_per_scenario=args.cases, seed=args.seed)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
