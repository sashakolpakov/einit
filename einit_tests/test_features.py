"""Assess alignment against known poses, including geometric symmetries."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from einit import register_ellipsoid
from .test_einit import apply_transform, bunny_vertices, random_rigid_transform


def make_colored_cube(grid_n=15):
    """Paint each opposing pair of faces in a distinct RGB channel."""
    # Base colour (shared background across all faces so off-axis contributions
    # to E_xf cancel cleanly)
    base = np.array([0.5, 0.5, 0.5])

    # Half-contrasts for each channel/axis
    dr, dg, db = 0.40, 0.25, 0.125

    # -X / +X differ in R;  -Y / +Y differ in G;  -Z / +Z differ in B
    face_colors = [
        base + np.array([-dr,   0,   0]),   # -X face
        base + np.array([+dr,   0,   0]),   # +X face
        base + np.array([  0, -dg,   0]),   # -Y face
        base + np.array([  0, +dg,   0]),   # +Y face
        base + np.array([  0,   0, -db]),   # -Z face
        base + np.array([  0,   0, +db]),   # +Z face
    ]

    grid = np.linspace(-1, 1, grid_n)
    face = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T

    faces_xyz, faces_rgb = [], []
    for i, (axis, val) in enumerate(
            [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]):
        f = np.insert(face, axis, val, axis=1)
        faces_xyz.append(f)
        faces_rgb.append(np.tile(face_colors[i], (len(f), 1)))

    return np.vstack(faces_xyz), np.vstack(faces_rgb)


def test_bunny_intensity(bunny_vertices):
    """Guard against weak intensity variation overwhelming a distinctive shape."""
    rng = np.random.default_rng(42)
    points = bunny_vertices[rng.choice(len(bunny_vertices), 2000, replace=False)]
    errors = []
    for _ in range(12):
        expected = random_rigid_transform(rng)
        clean = apply_transform(points[:, :3], expected)
        i, j = (rng.choice(len(points), 1600, replace=False) for _ in range(2))
        dst = clean[j] + rng.normal(0, 0.001, (len(j), 3))
        estimate = register_ellipsoid(
            points[i, :3], dst, src_features=points[i, 4], dst_features=points[j, 4],
            feature_weight=0.3, positive_only=True, max_correspondence_distance=0.02,
        )
        # A geometric nearest-neighbor residual can hide a flipped pose.
        delta = apply_transform(points[:, :3], estimate) - clean
        errors.append(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
    assert np.median(errors) < 0.005
    assert np.max(errors) < 0.015


def test_lidar_sphere_hemisphere_flip():
    """Intensity distinguishes north from south but cannot determine yaw."""
    rng = np.random.default_rng(0)
    north_cosines = []
    for _ in range(20):
        src = rng.normal(size=(900, 3))
        src /= np.linalg.norm(src, axis=1, keepdims=True)
        intensity = np.where(src[:, 2] > 0, 0.8, 0.2)
        intensity += rng.normal(0, 0.03, len(src))

        # Rotate about x so that the bright hemisphere actually points down.
        rotation = Rotation.from_rotvec([np.pi + rng.uniform(-0.2, 0.2), 0, 0]).as_matrix()
        dst = src @ rotation.T + rng.uniform(-0.5, 0.5, 3)
        dst += rng.normal(0, 0.01, dst.shape)
        perm = rng.permutation(len(dst))
        estimate = register_ellipsoid(
            src, dst[perm], src_features=intensity,
            dst_features=intensity[perm] + rng.normal(0, 0.02, len(dst)),
            feature_weight=0.5, positive_only=True,
        )
        north_cosines.append(estimate[:3, 2] @ rotation[:, 2])
    assert np.min(north_cosines) > np.cos(np.deg2rad(5))


@pytest.mark.parametrize("equal_contrast", [False, True])
def test_subsampled_colored_cube(equal_contrast):
    """Equal contrasts preserve directed moments even when C C.T is isotropic."""
    src, rgb = make_colored_cube(grid_n=10)
    if equal_contrast:
        rgb = 0.5 + 0.4 * np.sign(rgb - 0.5)
    rng = np.random.default_rng(1234)
    angles = []
    for _ in range(20):
        rotation = Rotation.random(random_state=rng).as_matrix()
        i, j = (rng.choice(len(src), int(0.8 * len(src)), replace=False) for _ in range(2))
        dst = src[j] @ rotation.T + rng.normal(0, 0.01, (len(j), 3))
        estimate = register_ellipsoid(
            src[i], dst, src_features=rgb[i], dst_features=rgb[j],
            feature_weight=1.0, positive_only=True,
        )
        np.testing.assert_allclose(np.linalg.det(estimate[:3, :3]), 1, atol=1e-10)
        error = estimate[:3, :3] @ rotation.T
        angles.append(np.rad2deg(Rotation.from_matrix(error).magnitude()))
    assert np.max(angles) < 5
    assert np.median(angles) < 3


@pytest.mark.parametrize("weight", [0.05, 0.1, 0.2, 0.4, 0.6, 1.0])
def test_feature_weight_sweep(weight):
    """Compare the same shuffled full cube at each feature weight."""
    rng = np.random.default_rng(99)
    points, rgb = make_colored_cube(grid_n=8)
    expected = random_rigid_transform(rng)
    perm = rng.permutation(len(points))
    dst = apply_transform(points[perm], expected)
    estimate = register_ellipsoid(
        points, dst, src_features=rgb, dst_features=rgb[perm], feature_weight=weight,
    )
    np.testing.assert_allclose(estimate, expected, atol=1e-10)


@pytest.mark.parametrize(
    "src_shape,dst_shape,weight,message",
    [
        ((50, 2), None, 0, "both be provided"),
        (None, (60, 2), 0, "both be provided"),
        ((40, 1), (60, 1), 0, "same number of rows as src"),
        ((50, 1), (55, 1), 0, "same number of rows as dst"),
        ((50, 2), (60, 3), 0, "same number of columns"),
        ((50, 1), (60, 1), -0.1, "non-negative"),
    ],
)
def test_feature_validation(src_shape, dst_shape, weight, message):
    rng = np.random.default_rng(21)
    src, dst = rng.normal(size=(50, 3)), rng.normal(size=(60, 3))
    with pytest.raises(ValueError, match=message):
        register_ellipsoid(
            src, dst,
            src_features=np.ones(src_shape) if src_shape else None,
            dst_features=np.ones(dst_shape) if dst_shape else None,
            feature_weight=weight,
        )


def test_feature_weight_zero_identical_to_no_features():
    rng = np.random.default_rng(123)
    src = rng.standard_normal((200, 3))
    dst = rng.standard_normal((200, 3))
    no_features = register_ellipsoid(src, dst)
    zero_weight = register_ellipsoid(
        src, dst, src_features=rng.random((200, 3)),
        dst_features=rng.random((200, 3)), feature_weight=0.0,
    )
    np.testing.assert_array_equal(no_features, zero_weight)


def test_feature_1d_input_accepted():
    """Vectors and single-column matrices should yield the same pose."""
    rng = np.random.default_rng(123)
    src = rng.normal(size=(80, 3))
    dst = apply_transform(src, random_rigid_transform(rng))
    f = rng.normal(size=80)
    vector = register_ellipsoid(src, dst, f, f, feature_weight=0.3)
    column = register_ellipsoid(src, dst, f[:, None], f[:, None], feature_weight=0.3)
    np.testing.assert_allclose(vector, column, atol=1e-12)
    np.testing.assert_allclose(apply_transform(src, vector), dst, atol=1e-10)


def test_output_shape_unchanged_with_features():
    rng = np.random.default_rng(42)
    src, dst = rng.normal(size=(2, 100, 3))
    features = rng.random((2, 100, 3))
    transform = register_ellipsoid(
        src, dst, src_features=features[0], dst_features=features[1], feature_weight=0.5
    )
    assert transform.shape == (4, 4)
    np.testing.assert_array_equal(transform[3], [0, 0, 0, 1])
