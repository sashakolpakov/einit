"""Public interface, fallback and stability checks."""
import numpy as np
import pytest

from einit import RegistrationInfo, ellipsoid_init_icp, register_ellipsoid
from .test_local import _cropped_surface
from .test_features import make_colored_cube


def test_legacy_and_global_fast_path():
    points = np.random.default_rng(7).normal(size=(128, 3)) * [4, 2, 1]
    shifted = points[::-1] + [2, -1, 3]
    legacy = ellipsoid_init_icp(points, shifted)
    pose, info = register_ellipsoid(points.tolist(), shifted, mode="auto",
                                    positive_only=True, return_info=True)
    np.testing.assert_allclose(pose, legacy, atol=1e-12)
    assert isinstance(info, RegistrationInfo)
    assert info.method == "global" and info.success and not info.local_attempted
    assert info.candidates == 4
    assert info.inlier_fraction == 1 and info.score == 0
    for gaps in info.eigenvalue_gaps:
        assert gaps.shape == (2,) and np.all(gaps > 0)


@pytest.mark.parametrize("mode", ["global", "local", "auto"])
def test_failed_gate_cannot_return_reflection(mode):
    a, b = np.random.default_rng(2).normal(size=(2, 24, 3))
    pose, info = register_ellipsoid(a, b, positive_only=True, mode=mode,
                                    max_correspondence_distance=1e-8, return_info=True)
    assert not info.success and info.inlier_fraction == 0
    assert info.score == 1 and info.threshold == 1e-8
    assert info.local_attempted == (mode != "global")
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)


@pytest.mark.parametrize("mode", ["auto", "local"])
def test_partial_scan_centroid_bias(mode):
    x, y, r, t = _cropped_surface()
    pose, info = register_ellipsoid(x, y, positive_only=True, mode=mode, return_info=True)
    assert info.method == "local" and info.local_attempted and info.success
    assert 0 <= info.score <= 1
    assert info.score_margin is None or info.score_margin >= 0
    np.testing.assert_allclose(pose[:3, :3], r, atol=0.01)
    np.testing.assert_allclose(pose[:3, 3], t, atol=0.01)


def test_sparse_patches_fall_back_to_global():
    x = np.random.default_rng(12).normal(size=(35, 3))
    pose, info = register_ellipsoid(x, x, mode="local", local_radius=1e-6, return_info=True)
    np.testing.assert_allclose(pose, np.eye(4), atol=1e-12)
    assert info.local_attempted and info.method == "global" and info.candidates == 8


def test_feature_units_and_reflections():
    x, colors = make_colored_cube(9)
    rng = np.random.default_rng(32)
    y = x * [-1, 1, 1] + rng.normal(0, .01, x.shape)
    rgb = colors + rng.normal(0, .01, colors.shape)
    for scale in (1e-3, 1., 1e3):
        pose = register_ellipsoid(scale * x, scale * y, colors, rgb, feature_weight=1.)
        np.testing.assert_allclose(pose[:3, :3], np.diag([-1, 1, 1]), atol=.03)


def test_spacing_ignores_duplicates_and_order():
    x = np.random.default_rng(14).normal(size=(1200, 3))
    y = np.repeat(x, 2, axis=0)
    a, first = register_ellipsoid(x, x, return_info=True)
    b, second = register_ellipsoid(x, y[::-1], return_info=True)
    assert first.threshold == pytest.approx(second.threshold)
    np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("kwargs", [
    {"mode": "unknown"}, {"min_inlier_fraction": -.1}, {"min_inlier_fraction": 1.01},
    {"max_correspondence_distance": 0}, {"local_radius": np.nan}, {"leafsize": 0},
    {"feature_weight": np.inf}, {"feature_weight": 1}, {"src_features": [1, 2, 3]},
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        register_ellipsoid(np.eye(3), np.eye(3), **kwargs)


@pytest.mark.parametrize("cloud", [np.empty((0, 3)), np.zeros((3, 3)), np.eye(2),
                                   np.full((4, 3), np.inf)])
def test_invalid_clouds(cloud):
    with pytest.raises(ValueError):
        register_ellipsoid(cloud, np.eye(3))


def test_constant_channels_have_no_effect():
    x, y = np.random.default_rng(17).normal(size=(2, 100, 3))
    expected = register_ellipsoid(x, y)
    constant = np.full(len(x), 0.1)
    actual = register_ellipsoid(x, y, constant, constant, feature_weight=1)
    np.testing.assert_array_equal(actual, expected)
