"""CLI for prepared NPZ inputs and reproducible synthetic demonstrations."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import csv
import json
from pathlib import Path
import numpy as np
from . import __version__
from .examples import demo_bundle
from .matching import MatchConfig
from .pipeline import retrieve_images, retrieve_points
from .retrieval import QualityFlag, RetrievalConfig

UPSTREAM_COMMIT = "bc642f7a9428c54e8836bc3ecdeefc9584108b10"


def result_arrays(results, nc):
    fields = ("height_ellipsoid_m", "height_agl_m", "zero_wind_height_ellipsoid_m",
              "zero_wind_height_agl_m", "wind_cross_ms", "wind_along_ms", "height_camera_spread_m")
    arrays = {name: np.array([getattr(r, name) for r in results], float) for name in fields}
    arrays["quality_flag"] = np.array([int(r.quality_flag) for r in results], dtype=np.uint16)
    arrays["zero_wind_quality_flag"] = np.array([int(r.zero_wind_quality_flag) for r in results], dtype=np.uint16)
    arrays["n_cameras"] = np.array([len(r.cameras_used) for r in results], dtype=int)
    membership = np.zeros((len(results), nc), dtype=bool)
    for i, r in enumerate(results):
        membership[i, r.cameras_used] = True
    arrays["cameras_used"] = membership
    arrays["per_camera_height_m"] = np.asarray([r.per_camera_height_m for r in results]).reshape(-1, nc)
    return arrays


def save_results(output_dir, results, nc, *, mode, extras=None, input_path=None):
    out = Path(output_dir)
    paths = [out/"results.npz", out/"points.csv", out/"summary.json"]
    if input_path is not None and any(p.resolve() == Path(input_path).resolve() for p in paths):
        raise ValueError("output files would overwrite the input bundle")
    out.mkdir(parents=True, exist_ok=True)
    arrays = result_arrays(results, nc)
    if extras:
        arrays.update(extras)
    # Atomic replacement avoids partially written scientific outputs.
    temporary = out/"results.npz.tmp"
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(paths[0])
    columns = ["point_index", "height_ellipsoid_m", "height_agl_m",
               "zero_wind_height_ellipsoid_m", "zero_wind_height_agl_m",
               "wind_cross_ms", "wind_along_ms", "height_camera_spread_m",
               "quality_flag", "zero_wind_quality_flag", "n_cameras", "camera_indices"]
    with (out/"points.csv.tmp").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for i, r in enumerate(results):
            row = {name: arrays[name][i].item() for name in columns[1:-1]}
            # Invalid numeric results are empty cells, not zeros.
            row = {k: ("" if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}
            row.update(point_index=i, camera_indices=" ".join(map(str, r.cameras_used)))
            writer.writerow(row)
    (out/"points.csv.tmp").replace(paths[1])
    valid = np.array([r.valid for r in results], dtype=bool)
    h = arrays["height_agl_m"][valid]
    summary = {
        "implementation": "minxpy", "version": __version__, "upstream": "NASA MINX 4.1",
        "upstream_commit": UPSTREAM_COMMIT, "mode": mode,
        "n_points": len(results), "n_valid": int(valid.sum()),
        "valid_fraction": float(valid.mean()) if len(valid) else 0.,
        "median_height_agl_m": float(np.median(h)) if len(h) else None,
        "min_height_agl_m": float(np.min(h)) if len(h) else None,
        "max_height_agl_m": float(np.max(h)) if len(h) else None,
        "quality_flag_counts": {str(int(flag)): int(np.count_nonzero(arrays["quality_flag"] == flag))
                                for flag in np.unique(arrays["quality_flag"])},
        "quality_flag_bits": {name: int(flag) for name, flag in QualityFlag.__members__.items()},
        "height_datum": "local ellipsoid; AGL subtracts reference-pixel terrain",
        "spread_definition": "sample standard deviation of accepted camera heights; not a calibrated uncertainty",
        "validation_status": "synthetic and translated-equation tests; no real-scene IDL comparison yet",
    }
    (out/"summary.json.tmp").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    (out/"summary.json.tmp").replace(paths[2])
    return summary


def _value(bundle, key, default):
    return np.asarray(bundle[key]).item() if key in bundle else default


def run_bundle(bundle, command, output_dir, *, cfg=None, match_cfg=None,
               sample_stride=4, search_radius_rc=None, input_path=None):
    required = ("zenith_deg", "terrain_m", "time_offset_s", "latitude_deg")
    missing = [key for key in required if key not in bundle]
    if missing:
        raise ValueError("missing NPZ arrays: "+", ".join(missing))
    coordinate_system = _value(bundle, "coordinate_system", "swath")
    native_som_images = (command == "images" and coordinate_system == "SOM"
                         and "image_to_swath_deg" in bundle)
    if coordinate_system != "swath" and not native_som_images:
        raise ValueError("convert geometry and disparities to swath axes before retrieval")
    if _value(bundle, "height_datum", "ellipsoid") != "ellipsoid":
        raise ValueError("terrain_m must use the local ellipsoid datum")
    kwargs = dict(wind_direction_deg=bundle.get("wind_direction_deg"),
                  pixel_size_m=float(_value(bundle, "pixel_size_m", 275.)),
                  reference_index=int(_value(bundle, "reference_index", 4)), config=cfg)
    geom = {key: bundle[key] for key in required}
    if command == "retrieve":
        if "disparity_px" not in bundle or "correlations" not in bundle:
            raise ValueError("retrieve requires disparity_px and correlations arrays")
        results = retrieve_points(bundle["disparity_px"], bundle["correlations"], **geom, **kwargs)
        nc = bundle["disparity_px"].shape[1]
        extras = {"disparity_px": bundle["disparity_px"], "correlations": bundle["correlations"]}
    elif command == "images":
        if "images" not in bundle or "plume_mask" not in bundle:
            raise ValueError("images requires images and plume_mask arrays")
        run = retrieve_images(bundle["images"], bundle["plume_mask"], **geom, **kwargs,
                              match_config=match_cfg, sample_stride=sample_stride,
                              search_radius_rc=search_radius_rc,
                              image_to_swath_deg=float(_value(bundle, "image_to_swath_deg", 0.)))
        results, nc = run["results"], bundle["images"].shape[0]
        extras = {key: value for key, value in run.items() if key != "results"}
    else:
        raise ValueError("command must be retrieve or images")
    for key in ("zenith_deg", "terrain_m", "time_offset_s", "latitude_deg",
                "wind_direction_deg", "pixel_size_m", "reference_index"):
        if key in bundle:
            extras["input_"+key] = bundle[key]
    mode = "zero_wind" if kwargs["wind_direction_deg"] is None else "wind_corrected"
    summary = save_results(output_dir, results, nc, mode=mode, extras=extras, input_path=input_path)
    summary["retrieval_config"] = asdict(cfg or RetrievalConfig())
    summary["input_path"] = str(input_path) if input_path is not None else None
    if command == "images":
        summary["matching_config"] = asdict(match_cfg or MatchConfig())
        summary["image_to_swath_deg"] = float(_value(bundle, "image_to_swath_deg", 0.))
        summary["input_image_coordinate_system"] = coordinate_system
        summary["sample_stride"] = sample_stride
        summary["search_radius_rc"] = None if search_radius_rc is None else list(map(int, search_radius_rc))
    (Path(output_dir)/"summary.json.tmp").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    (Path(output_dir)/"summary.json.tmp").replace(Path(output_dir)/"summary.json")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="MINX 4.1 Python stereo core (prepared arrays)")
    sub = ap.add_subparsers(dest="command", required=True)
    for command in ("retrieve", "images", "demo"):
        parser = sub.add_parser(command)
        if command != "demo":
            parser.add_argument("input", type=Path, help="prepared NPZ bundle (allow_pickle=False)")
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--min-height-agl", type=float, default=250.)
        parser.add_argument("--max-height-ellipsoid", type=float, default=6000.)
        parser.add_argument("--max-wind", type=float, default=30.)
        parser.add_argument("--min-correlation", type=float, default=0.65)
        parser.add_argument("--relaxed", action="store_true")
        parser.add_argument("--bidirectional-wind", action="store_true")
        if command == "images":
            parser.add_argument("--stride", type=int, default=4)
            parser.add_argument("--patch-size", type=int, default=15)
            parser.add_argument("--search-radius", nargs=2, type=int, metavar=("ROWS", "COLS"))
            parser.add_argument("--min-peak-gap", type=float, default=0.02)
    args = ap.parse_args(argv)
    try:
        cfg = RetrievalConfig(args.min_height_agl, args.max_height_ellipsoid, args.max_wind,
                              args.min_correlation, relaxed=args.relaxed,
                              bidirectional_wind=args.bidirectional_wind)
        if args.command == "demo":
            bundle = demo_bundle()
            args.out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.out/"demo_input.npz", **bundle)
            summary = run_bundle(bundle, "retrieve", args.out, cfg=cfg)
            summary["demo_only"] = True
            summary["expected_n_valid"] = len(bundle["truth_height_ellipsoid_m"])
            with np.load(args.out/"results.npz", allow_pickle=False) as data:
                errors = np.abs(data["height_ellipsoid_m"]-bundle["truth_height_ellipsoid_m"])
                summary["demo_max_height_error_m"] = float(errors.max()) if np.isfinite(errors).all() else None
            (args.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
        else:
            with np.load(args.input, allow_pickle=False) as loaded:
                bundle = {key: loaded[key] for key in loaded.files}
            mc = None
            if args.command == "images":
                mc = MatchConfig(patch_size=args.patch_size,
                                 min_correlation=0.5 if args.relaxed else args.min_correlation,
                                 min_peak_gap=args.min_peak_gap)
            summary = run_bundle(bundle, args.command, args.out, cfg=cfg, match_cfg=mc,
                                 sample_stride=getattr(args, "stride", 4),
                                 search_radius_rc=getattr(args, "search_radius", None),
                                 input_path=args.input)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        ap.error(str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["n_valid"] else 3
