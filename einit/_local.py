"""Initial pose hypotheses from pairs of local surface patches."""

import numpy as np
from scipy.spatial import cKDTree


def default_radius(src, dst):
    """Use half the smaller median distance to the cloud centroid."""
    def extent(points):
        return np.median(np.linalg.norm(points - points.mean(axis=0), axis=1))

    return 0.5 * min(extent(src), extent(dst))


def _anchors(points):
    """Cover the surface by farthest-point sampling, starting at an extremity."""
    offset = points - points.mean(axis=0)
    index = np.argmax(np.einsum("ij,ij->i", offset, offset))
    nearest = np.full(len(points), np.inf)
    indices = []
    for _ in range(min(len(points), 150)):
        indices.append(index)
        delta = points - points[index]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
        index = nearest.argmax()
    return points[indices]


def _patches(points, radius, leafsize):
    """Estimate unoriented surface normals from local second moments."""
    anchors = _anchors(points)
    tree = cKDTree(points, leafsize=leafsize)
    # Bound memory even when a large radius covers a dense scan.
    _, indices = tree.query(anchors, k=min(len(points), 512), distance_upper_bound=radius)
    valid = indices < len(points)
    delta = points[np.where(valid, indices, 0)] - anchors[:, None, :]
    delta[~valid] = 0
    delta /= radius
    values, axes = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
    # Collinear neighborhoods and repeated smallest eigenvalues have no
    # well-defined normal. Discard them before pairing anchors.
    stable = (valid.sum(axis=1) >= 6) & (
        values[:, 1] - values[:, 0] > 1e-6 * values[:, 2]
    )
    return anchors[stable], axes[stable, :, 0]


def _pairs(points, radius, leafsize):
    """Construct a rigid frame and a normal-sign invariant key for each pair."""
    anchors, normals = _patches(points, radius, leafsize)
    i, j = np.triu_indices(len(anchors), 1)
    baseline = anchors[j] - anchors[i]
    distance = np.linalg.norm(baseline, axis=1)
    separated = distance > radius
    i, j = i[separated], j[separated]
    distance = distance[separated]
    direction = baseline[separated] / distance[:, None]
    p = np.sum(normals[i] * direction, axis=1)
    q = np.sum(normals[j] * direction, axis=1)
    z = np.sum(normals[i] * normals[j], axis=1)

    # Put the normal most perpendicular to the baseline first. Reject nearly
    # parallel normals to avoid amplifying noise in the frame construction.
    keep = np.maximum(abs(p), abs(q)) < 0.95
    swap = abs(p) > abs(q)
    first = np.where(swap, j, i)[keep]
    e = (direction * np.where(swap, -1, 1)[:, None])[keep]
    g = np.cross(e, normals[first])
    g /= np.linalg.norm(g, axis=1)[:, None]
    frames = np.stack([e, np.cross(g, e), g], axis=2)
    midpoints = (anchors[i][keep] + anchors[j][keep]) * 0.5
    # Flipping either normal changes two signs in p*q*z, preserving the key.
    keys = np.column_stack((
        distance / radius, np.minimum(abs(p), abs(q)), np.maximum(abs(p), abs(q)),
        abs(z), p * q * z,
    ))
    return midpoints, frames, keys[keep]


def _shortlist(src, dst, rotations, translations, cutoff, leafsize):
    """Screen hypotheses on probes spread over the source radial distribution."""
    radii = np.linalg.norm(src - src.mean(axis=0), axis=1)
    ranks = np.linspace(0, len(src) - 1, min(len(src), 96), dtype=int)
    probes = src[np.argsort(radii)[ranks]]
    transformed = probes @ rotations.transpose(0, 2, 1) + translations[:, None, :]
    tree = cKDTree(dst, leafsize=leafsize)
    distances, _ = tree.query(transformed, distance_upper_bound=cutoff)
    cost = np.sum(np.minimum(distances, cutoff) ** 2, axis=1)
    order = np.argsort(cost)[:20]
    return rotations[order], translations[order]


def local_candidates(src, dst, radius=None, leafsize=16, positive_only=True):
    """Return up to 20 rotations (K,3,3) and translations (K,3) in input units.

    The paired frames are right handed, so even when the global search allows
    reflections (positive_only=False) local proposals are proper rotations.
    Empty arrays signal insufficient surface support for a pair of frames.
    """
    # Canonical order also prevents duplicates from dominating patch normals.
    src = np.unique(np.asarray(src, dtype=float), axis=0)
    dst = np.unique(np.asarray(dst, dtype=float), axis=0)
    empty = np.empty((0, 3, 3)), np.empty((0, 3))
    if radius is not None and (not np.isfinite(radius) or radius <= 0):
        raise ValueError("radius must be positive and finite")
    if min(len(src), len(dst)) < 6:
        return empty
    if radius is None:
        radius = default_radius(src, dst)
        if radius <= 0:
            return empty

    a, src_frames, src_keys = _pairs(src, radius, leafsize)
    b, dst_frames, dst_keys = _pairs(dst, radius, leafsize)
    if src_keys.size == 0 or dst_keys.size == 0:
        return empty
    distances, matches = cKDTree(dst_keys, leafsize=leafsize).query(src_keys)
    i = np.argsort(distances)[:900]
    j = matches[i]
    # The normal of the first patch is unoriented. Both choices preserve
    # handedness, and their translations align the midpoints of each pair.
    signs = np.array([[1, 1, 1], [1, -1, -1]])
    rotations = (dst_frames[j, None] * signs[:, None, :]) @ src_frames[
        i, None
    ].swapaxes(-1, -2)
    translations = b[j, None, :] - (rotations @ a[i, None, :, None])[..., 0]
    return _shortlist(
        src, dst, rotations.reshape(-1, 3, 3), translations.reshape(-1, 3),
        radius / 4, leafsize,
    )
