"""Registration by global and local second moments."""
from itertools import product
from typing import NamedTuple, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ._local import default_radius, local_candidates


class RegistrationInfo(NamedTuple):
    """Diagnostics for the selected pose. See the API guide for interpretation."""

    success: bool
    method: str
    inlier_fraction: float
    score: float
    score_margin: Optional[float]
    eigenvalue_gaps: Tuple[np.ndarray, np.ndarray]
    threshold: float
    candidates: int
    local_attempted: bool


class _Pose(NamedTuple):
    rotation: np.ndarray
    translation: np.ndarray
    method: str


class _Fit(NamedTuple):
    pose: _Pose
    fraction: float
    score: float
    passed: bool
    feature_error: float


def barycentered(points):
    """Translate a point cloud to zero mean."""
    return points - np.mean(points, axis=0)


def _cloud(points, name):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError(f"{name} must be (N,3) with at least three points")
    if not np.isfinite(points).all() or not np.any(np.ptp(points, axis=0)):
        raise ValueError(f"{name} must be finite with nonzero spatial extent")
    return points


def _features(values, name, size):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError(f"{name}_features must be a finite vector or matrix")
    if len(values) != size:
        raise ValueError(f"{name}_features must have the same number of rows as {name}_points")
    return values


def _axes(src_cov, dst_cov, positive_only):
    """Try all axis signs allowed by handedness."""
    _, a = np.linalg.eigh(src_cov)
    _, b = np.linalg.eigh(dst_cov)
    for signs in product((1, -1), repeat=3):
        rotation = (b * signs) @ a.T
        if not positive_only or np.linalg.det(rotation) > 0:
            yield rotation


def _augmented(cov, moment, weight):
    extra = moment @ moment.T
    if extra.trace() == 0:
        return cov
    return cov + weight * (cov.trace() / extra.trace()) * extra


def _feature_rotations(x, y, f, g, weight, positive_only):
    a, b = x.T @ barycentered(f), y.T @ barycentered(g)
    # C_dst = R C_src preserves the direction of each invariant channel.
    u, s, vt = np.linalg.svd(b @ a.T)
    if s[1] > 1e-8 * s[0]:
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        yield u @ vt
        if not positive_only:
            u[:, -1] *= -1
            yield u @ vt
    yield from _axes(_augmented(x.T @ x, a, weight),
                     _augmented(y.T @ y, b, weight), positive_only)


def _spacing(points, tree, leafsize):
    """Use distinct vertices without consuming the caller's random state."""
    distances = tree.query(points, k=2)[0][:, 1]
    if np.any(distances == 0):
        unique = np.unique(points, axis=0)
        distances = cKDTree(unique, leafsize=leafsize).query(unique, k=2)[0][:, 1]
    return float(np.median(distances))


class _Matcher:
    """Find correspondences in a shared space and score spatial residuals."""

    def __init__(self, x, y, f, g, weight, leafsize):
        self.x, self.y = x, y
        self.spatial = cKDTree(y, leafsize=leafsize)
        self.query_features = None
        self.tree = self.spatial
        if weight:
            std = g.std(axis=0)
            # Bring both feature blocks into the same spatial units.
            radius = np.median(np.linalg.norm(y, axis=1)) or np.max(abs(y))
            scale = weight * radius / std
            center = g.mean(axis=0)
            self.query_features = (f - center) * scale
            target = np.column_stack((y, (g - center) * scale))
            self.tree = cKDTree(target, leafsize=leafsize)

    def evaluate(self, pose, threshold, min_fraction):
        xyz = self.x @ pose.rotation.T + pose.translation
        feature_error = 0.0
        if self.query_features is None:
            bound = np.nextafter(threshold, np.inf)
            distances = self.tree.query(xyz, distance_upper_bound=bound)[0]
        else:
            query = np.column_stack((xyz, self.query_features))
            idx = self.tree.query(query)[1]
            distances = np.linalg.norm(xyz - self.y[idx], axis=1)
            # On a symmetric object, different poses can map every point
            # exactly while swapping the colors of opposite faces.
            feature_error = float(np.mean((self.query_features - self.tree.data[idx, 3:]) ** 2))
        fraction = float(np.mean(distances <= threshold))
        residual = np.minimum(distances / threshold, 1.0)
        score = float(np.mean(residual ** 2))
        if score < 1e-24:
            score = 0.0
        return _Fit(pose, fraction, score, fraction > 0 and fraction >= min_fraction, feature_error)


def _rank(matcher, poses, threshold, min_fraction):
    fits = [matcher.evaluate(p, threshold, min_fraction) for p in poses]
    fits.sort(key=lambda fit: (not fit.passed, fit.score, fit.feature_error))
    best = fits[0]
    margin = None
    for other in fits[1:]:
        if other.passed != best.passed:
            break
        if (np.linalg.norm(other.pose.rotation - best.pose.rotation) > 1e-6 or
                np.linalg.norm(other.pose.translation - best.pose.translation) > threshold * 1e-6):
            margin = other.score - best.score
            break
    return best, margin


def _gaps(cov):
    values = np.linalg.eigvalsh(cov)
    return np.diff(values) / values[-1]


def register_ellipsoid(src_points, dst_points,
                       src_features=None, dst_features=None,
                       feature_weight=0.0, max_correspondence_distance=None,
                       min_inlier_fraction=0.5, leafsize=16, positive_only=False,
                       *, mode="global", local_radius=None, return_info=False):
    """Estimate an initial source-to-destination pose for rigid registration.

    Parameters
    ----------
    src_points, dst_points : array_like
        Finite arrays of shape (N, 3) and (M, 3), each with at least three
        points and nonzero extent. Order and size may differ.
    src_features, dst_features : array_like, optional
        Invariant channels such as RGB or intensity with one row per point.
        A single channel may be supplied as a vector.
    feature_weight : float, default 0
        Nonnegative weight for feature moments and matching. Zero ignores features.
    max_correspondence_distance : float, optional
        Positive spatial cutoff. Defaults to three times the median spacing
        between distinct target points. When local proposals are available,
        the default for comparing all poses is one fifth of the patch radius.
    min_inlier_fraction : float, default 0.5
        Minimum fraction of source points within the cutoff, in [0, 1].
        A pose needs at least one inlier. If none qualify the best available
        pose is returned with info.success false.
    leafsize : int, default 16
        Positive KD-tree leaf size.
    positive_only : bool, default False
        Restrict all poses to proper rotations. Recommended for physical scans.
        Otherwise global hypotheses may include reflections.
    mode : {'global', 'local', 'auto'}, default 'global'
        Global uses principal axes and optional feature moments. Local adds
        paired surface patches. Auto adds them only for a weak global fit.
    local_radius : float, optional
        Patch radius in coordinate units. Defaults to half the smaller median
        distance to the respective cloud centroid.
    return_info : bool, default False
        Also return diagnostics including eligibility and the winning method.

    Returns
    -------
    T : numpy.ndarray
        Homogeneous 4 by 4 matrix. Apply with ``src @ T[:3, :3].T + T[:3, 3]``.
    info : RegistrationInfo
        Returned as ``(T, info)`` only when ``return_info=True``. Passing the
        inlier threshold does not guarantee a unique or correct pose.

    Raises
    ------
    ValueError
        For invalid data, inconsistent feature dimensions or invalid options.
    """
    src = _cloud(src_points, "src_points")
    dst = _cloud(dst_points, "dst_points")
    if mode not in ("global", "local", "auto"):
        raise ValueError("mode must be 'global', 'local' or 'auto'")
    if not np.isfinite(feature_weight) or feature_weight < 0:
        raise ValueError("feature_weight must be finite and non-negative")
    if not 0 <= min_inlier_fraction <= 1:
        raise ValueError("min_inlier_fraction must be between 0 and 1")
    if not isinstance(leafsize, (int, np.integer)) or leafsize < 1:
        raise ValueError("leafsize must be a positive integer")
    for name, value in (("max_correspondence_distance", max_correspondence_distance),
                        ("local_radius", local_radius)):
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if (src_features is None) != (dst_features is None):
        raise ValueError("src_features and dst_features must both be provided, or neither")
    f = g = None
    if src_features is not None:
        f = _features(src_features, "src", len(src))
        g = _features(dst_features, "dst", len(dst))
        if f.shape[1] != g.shape[1]:
            raise ValueError("src_features and dst_features must have the same number of columns")
    elif feature_weight:
        raise ValueError("feature_weight requires source and destination features")

    # Local translations are offsets from the global centroid alignment.
    cx, cy = src.mean(0), dst.mean(0)
    x, y = src - cx, dst - cy
    a, b = x.T @ x, y.T @ y
    poses = [_Pose(r, np.zeros(3), "global") for r in _axes(a, b, positive_only)]
    if feature_weight:
        # Drop constant channels before centering. Roundoff from subtracting
        # their mean would otherwise be amplified by trace normalization.
        varying = (np.ptp(f, axis=0) > 0) & (np.ptp(g, axis=0) > 0)
        f, g = f[:, varying], g[:, varying]
        if not np.any(varying):
            feature_weight = 0
    if feature_weight:
        poses.extend(_Pose(r, np.zeros(3), "feature")
                     for r in _feature_rotations(x, y, f, g, feature_weight, positive_only))
    matcher = _Matcher(x, y, f, g, feature_weight, leafsize)
    threshold = max_correspondence_distance or 3 * _spacing(y, matcher.spatial, leafsize)
    best, margin = _rank(matcher, poses, threshold, min_inlier_fraction)
    weak = (not best.passed or best.fraction < 0.8 or best.score > 0.25 or
            (margin is not None and margin < 0.05))
    attempt = mode == "local" or (mode == "auto" and weak)
    if attempt:
        radius = local_radius or default_radius(x, y)
        if radius > 0:
            rotations, translations = local_candidates(x, y, radius, leafsize)
            if len(rotations):
                poses.extend(_Pose(r, t, "local") for r, t in zip(rotations, translations))
                threshold = max_correspondence_distance or radius / 5
                best, margin = _rank(matcher, poses, threshold, min_inlier_fraction)

    transform = np.eye(4)
    transform[:3, :3] = best.pose.rotation
    transform[:3, 3] = cy + best.pose.translation - best.pose.rotation @ cx
    if not return_info:
        return transform
    info = RegistrationInfo(best.passed, best.pose.method, best.fraction, best.score,
                            margin, (_gaps(a), _gaps(b)), float(threshold), len(poses), attempt)
    return transform, info


def ellipsoid_init_icp(src_points, dst_points):
    """Compatibility entry point for users of einit 0.1.0."""
    return register_ellipsoid(src_points, dst_points)
