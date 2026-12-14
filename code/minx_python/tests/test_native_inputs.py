"""Physical input contracts for the native MISR preparation helper."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("prepare_misr_case", ROOT/"scripts/prepare_misr_case.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_rdqi_quality_and_fill_decoding():
    packed = np.array([400, 401, 402, 403, 65515], dtype=np.uint16)
    expected = np.array([100., 100., np.nan, np.nan, np.nan])
    np.testing.assert_allclose(prepare.decode_rdqi(packed), expected, equal_nan=True)
    with pytest.raises(ValueError):
        prepare.decode_rdqi(np.array([400.]))


def test_common_grid_footprint_mean_and_missing_fraction():
    image = np.arange(64, dtype=float).reshape(8, 8)
    result = prepare.block_reduce_mean(image, (2, 2))
    np.testing.assert_allclose(result, [[13.5, 17.5], [45.5, 49.5]])
    image[:4, :4] = np.nan
    assert np.isnan(prepare.block_reduce_mean(image, (2, 2))[0, 0])
    with pytest.raises(ValueError):
        prepare.block_reduce_mean(image, (3, 3))


def test_swath_rotation_from_tilted_image_edges():
    image = np.full((100, 120), np.nan)
    for row in range(100):
        first = 10+row//10
        image[row, first:first+60] = 1.
    # Pixels are discretized, so allow a small edge-fitting difference.
    assert prepare.swath_rotation(image) == pytest.approx(-np.rad2deg(np.arctan(0.1)), abs=0.1)


def test_zenith_terrain_adjustment_at_zero_height_and_at_nadir():
    np.testing.assert_allclose(prepare.terrain_zenith([0., 26., 70.], 0., 45.),
                               [0., 26., 70.], atol=1e-8)
    assert prepare.terrain_zenith(0., 1200., 45.) == pytest.approx(0., abs=1e-6)


def test_look_vector_interpolation_across_azimuth_wrap():
    pytest.importorskip("scipy")
    azi = np.array([[359., 1.], [359., 1.]])
    zen = np.full((2, 2), 10.)
    az, ze = prepare.interpolate_look_vector(azi, zen, (3, 3))
    assert min(abs(az[1, 1]), abs(az[1, 1]-360.)) < 1e-8
    assert ze[1, 1] == pytest.approx(10., abs=0.002)
