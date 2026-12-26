"""Tests for unlabelled point sets, including noisy and incomplete observations."""

import io
import os
import tarfile
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from einit import register_ellipsoid


def apply_transform(pts, T):
    """Apply a homogeneous transform to rows of points."""
    return pts @ T[:3, :3].T + T[:3, 3]


def random_rigid_transform(rng=None):
    """Sample a uniform rotation and translation, respecting legacy example seeds."""
    rng = np.random if rng is None else rng
    transform = np.eye(4)
    transform[:3, :3] = Rotation.random(random_state=rng).as_matrix()
    transform[:3, 3] = rng.uniform(-10, 10, size=3)
    return transform


def _archive_path():
    override = os.environ.get("EINIT_BUNNY_ARCHIVE")
    if override:
        return Path(override).expanduser()
    cache = Path.home() / ".cache" / "einit" / "bunny.tar.gz"
    return cache if cache.is_file() else None


@lru_cache(maxsize=1)
def _bunny_vertices():
    """Read the reconstructed mesh once per process, excluding triangle rows."""
    path = _archive_path()
    if path:
        archive = tarfile.open(path, "r:gz")
    else:
        url = "https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz"
        with urllib.request.urlopen(url, timeout=30) as response:
            archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    with archive:
        with archive.extractfile("bunny/reconstruction/bun_zipper.ply") as ply:
            vertex_count = None
            for line in ply:
                if line.startswith(b"element vertex "):
                    vertex_count = int(line.split()[2])
                if line.strip() == b"end_header":
                    break
            if vertex_count is None:
                raise ValueError("Stanford Bunny mesh has no vertex count")
            vertices = np.loadtxt(ply, max_rows=vertex_count)
            if vertices.shape != (vertex_count, 5):
                raise ValueError("Expected XYZ, confidence and intensity for every vertex")
            return vertices


def download_stanford_bunny(n_points=50000):
    """Sample coordinates from the Stanford Bunny mesh for the examples."""
    points = _bunny_vertices()[:, :3]
    if len(points) > n_points:
        return points[np.random.choice(len(points), n_points, replace=False)]
    return points.copy()


@pytest.fixture(scope="session")
def bunny_vertices():
    """Allow offline runs while surfacing invalid local files and malformed data."""
    if _archive_path():
        return _bunny_vertices()
    if os.environ.get("EINIT_OFFLINE") == "1":
        pytest.skip("Set EINIT_BUNNY_ARCHIVE to run the Bunny tests offline")
    try:
        return _bunny_vertices()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        pytest.skip(f"Stanford Bunny archive unavailable ({exc})")


def test_basic_functionality():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(100, 3))
    dst = rng.normal(size=(80, 3))
    transform = register_ellipsoid(src, dst)
    assert transform.shape == (4, 4)
    np.testing.assert_array_equal(transform[3], [0, 0, 0, 1])
    rotation = transform[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)


def test_identity_transform():
    src = np.random.default_rng(2).normal(size=(50, 3))
    transform = register_ellipsoid(src, src[::-1])
    np.testing.assert_allclose(transform, np.eye(4), atol=1e-10)


@pytest.mark.parametrize("shape", ["shell", "box"])
def test_synthetic_shapes_statistical(shape):
    """A shared, irregular sample breaks the underlying shape's symmetries."""
    errors = []
    for i in range(100):
        rng = np.random.default_rng(2000 + i)
        expected = random_rigid_transform(rng)
        if shape == "shell":
            phi = rng.uniform(0, np.pi, 1000)
            theta = rng.uniform(0, 2 * np.pi, 1000)
            points = np.column_stack([
                np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)
            ]) * rng.uniform(3, 7, size=(1000, 1))
        else:
            grid = np.linspace(-1, 1, 12)
            points = np.stack(np.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
            points *= [2, 1, 0.5]
            # Exercise the reflection search with a genuinely improper transform.
            expected[:3, 0] *= -1

        src = points[rng.random(len(points)) < 0.8]
        dst = apply_transform(src, expected) + rng.normal(0, 0.02, src.shape)
        estimate = register_ellipsoid(src, rng.permutation(dst))
        delta = apply_transform(points, estimate) - apply_transform(points, expected)
        errors.append((np.linalg.norm(estimate - expected),
                       np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))))

    errors = np.array(errors)
    successes = np.all(errors < 0.05, axis=1)
    assert successes.sum() >= (80 if shape == "shell" else 95)
    assert errors[:, 0].mean() < (0.2 if shape == "shell" else 0.05)


@pytest.mark.parametrize("independent, noise", [(False, 0.02), (True, 0.001)])
def test_bunny_cloud_statistical(bunny_vertices, independent, noise):
    """Stress large noise at full overlap and 1 mm noise on independent views."""
    rng = np.random.default_rng(1000)
    points = bunny_vertices[rng.choice(len(bunny_vertices), 3000, replace=False), :3]
    errors = []
    for _ in range(100):
        expected = random_rigid_transform(rng)
        clean = apply_transform(points, expected)
        source_idx = rng.choice(len(points), 2400, replace=False)
        target_idx = (rng.choice(len(points), 2400, replace=False)
                      if independent else rng.permutation(source_idx))
        src = points[source_idx]
        dst = clean[target_idx]
        dst += rng.normal(0, noise, dst.shape)
        estimate = register_ellipsoid(src, dst, max_correspondence_distance=0.04)
        delta = apply_transform(points, estimate) - clean
        errors.append((np.linalg.norm(estimate - expected),
                       np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))))

    errors = np.array(errors)
    assert np.all(errors < 0.08, axis=1).sum() >= 70
    assert np.median(errors[:, 1]) < 0.005


def test_subsampling_favors_close_matches_over_extra_inliers():
    """A reflection has more inliers here, but aligns shared points poorly."""
    rng = np.random.default_rng(16)
    cloud = rng.normal(size=(150, 3)) * [4, 2, 1]
    src = cloud[rng.choice(150, 120, replace=False)]
    dst = cloud[rng.choice(150, 120, replace=False)]

    transform = register_ellipsoid(src, dst, max_correspondence_distance=2.0)

    np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=0.05)
