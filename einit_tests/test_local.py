"""Regression tests for geometry-only local registration hypotheses."""

import numpy as np
import pytest

from einit._local import default_radius, local_candidates


def _cropped_surface():
    """Different views of a curved surface with a large centroid shift."""
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-1., 1., (1500, 2)).T
    points = np.column_stack((x, y, 0.5 * x**2 - 0.1 * y**2 + 0.13 * np.sin(6 * y)))
    rotation = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    translation = np.array([0.4, 0.7, -0.2])
    src = points[x < 0.67]
    dst = points[x > -0.67] @ rotation.T + translation
    return src, dst, rotation, translation


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_local_recovers_partial_views_in_different_units(scale):
    src, dst, rotation, translation = _cropped_surface()
    bias = dst.mean(axis=0) - rotation @ src.mean(axis=0) - translation
    assert np.linalg.norm(bias) > 0.3
    assert default_radius(src * scale, dst * scale) == pytest.approx(
        default_radius(src, dst) * scale
    )
    rotations, translations = local_candidates(src * scale, dst * scale)
    assert 0 < len(rotations) <= 20
    assert translations.shape == (len(rotations), 3)
    np.testing.assert_allclose(np.linalg.det(rotations), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        rotations @ rotations.transpose(0, 2, 1),
        np.broadcast_to(np.eye(3), rotations.shape),
        atol=1e-12,
    )
    rotation_error = np.linalg.norm(rotations - rotation, axis=(1, 2))
    translation_error = np.linalg.norm(translations / scale - translation, axis=1)
    assert np.min(rotation_error + translation_error) < 1e-8


def test_local_repeated_and_reordered_points():
    src, dst, _, _ = _cropped_surface()
    rng = np.random.default_rng(72)
    r, t = local_candidates(src, dst, radius=0.4, positive_only=False)
    assert len(r) > 0
    np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-12)
    reordered = rng.permutation(np.vstack([src, src[:50]]))
    r2, t2 = local_candidates(reordered, rng.permutation(dst), radius=0.4)
    np.testing.assert_allclose(r, r2, atol=1e-12)
    np.testing.assert_allclose(t, t2, atol=1e-12)


@pytest.mark.parametrize("radius", [0, -1, np.inf, np.nan])
def test_local_invalid_radius(radius):
    with pytest.raises(ValueError, match="radius"):
        local_candidates(np.eye(3), np.eye(3), radius=radius)


def test_local_no_usable_pairs():
    src, dst, _, _ = _cropped_surface()
    line = np.arange(90).reshape(-1, 3)
    with np.errstate(invalid="raise", divide="raise"):
        for cloud, radius in [
            (src[:4], None),
            (np.zeros((24, 3)), None),
            (line, 50.0),
            (src, 1e-10),
            (src, 10.0),
        ]:
            rotations, translations = local_candidates(cloud, dst, radius=radius)
            assert rotations.shape == (0, 3, 3)
            assert translations.shape == (0, 3)
