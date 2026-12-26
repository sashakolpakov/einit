"""End-to-end registration with unlabelled samples and optional OpenCV."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from einit import register_ellipsoid
from .test_einit import apply_transform, bunny_vertices, random_rigid_transform


def _trimmed_icp(src, dst, transform, iterations=12):
    """Refine a proper pose by fitting the closest 70% of nearest neighbors."""
    tree = cKDTree(dst)
    keep_count = int(0.7 * len(src))
    for _ in range(iterations):
        distances, indices = tree.query(apply_transform(src, transform))
        keep = np.argpartition(distances, keep_count)[:keep_count]
        x, y = src[keep], dst[indices[keep]]
        cx, cy = x.mean(axis=0), y.mean(axis=0)
        u, _, vt = np.linalg.svd((y - cy).T @ (x - cx))
        u[:, -1] *= np.sign(np.linalg.det(u @ vt))
        rotation = u @ vt
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = cy - rotation @ cx
    return transform


def _check_initialization(points, rng):
    """Only the evaluator is allowed to use the true point correspondence."""
    expected = random_rigid_transform(rng)
    clean = apply_transform(points, expected)
    centered = points - points.mean(axis=0)
    radius = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
    src = points[rng.choice(len(points), int(0.8 * len(points)), replace=False)]
    dst = clean[rng.choice(len(points), int(0.85 * len(points)), replace=False)]
    dst += rng.normal(0, 0.002 * radius, dst.shape)

    initial = register_ellipsoid(src, dst, positive_only=True)
    refined = _trimmed_icp(src, dst, initial)

    def relative_error(transform):
        residual = apply_transform(points, transform) - clean
        return np.sqrt(np.mean(np.sum(residual ** 2, axis=1))) / radius

    assert relative_error(initial) < 0.1
    assert relative_error(refined) < relative_error(initial)
    assert relative_error(refined) < 0.005
    np.testing.assert_allclose(np.linalg.det(refined[:3, :3]), 1, atol=1e-12)


@pytest.mark.parametrize("surface", ["ellipsoid", "box"])
def test_synthetic_rigid_icp(surface):
    rng = np.random.default_rng(4000)
    if surface == "ellipsoid":
        points = rng.normal(size=(2000, 3))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
    else:
        points = rng.uniform(-1, 1, size=(2000, 3))
    # Irregular samples make the true pose observable despite surface symmetries.
    _check_initialization(points * [4, 2, 1], rng)


def test_bunny_rigid_icp(bunny_vertices):
    rng = np.random.default_rng(6000)
    points = bunny_vertices[rng.choice(len(bunny_vertices), 2000, replace=False), :3]
    _check_initialization(points, rng)


def test_opencv_compatibility():
    """Pass the returned homogeneous matrix directly to OpenCV."""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(12345)
    src = rng.normal(size=(100, 3))
    dst = apply_transform(src, random_rigid_transform(rng))
    transform = register_ellipsoid(src, rng.permutation(dst), positive_only=True)
    aligned = cv2.perspectiveTransform(src[:, None, :], transform)
    np.testing.assert_allclose(aligned[:, 0, :], dst, atol=1e-10)
