"""Compare global and automatic registration on independent random samples."""

import os
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation

if not __package__:  # Also support running this file from a source checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from einit import register_ellipsoid
from einit_examples.benchmark_registration import cached_archive, read_vertices, trimmed_icp


def bunny_sample(rng, count=3000):
    """Sample vertices from the Stanford Bunny reconstruction in meters."""
    path = os.environ.get("EINIT_BUNNY_ARCHIVE") or cached_archive()
    with tarfile.open(path, "r:gz") as archive:
        with archive.extractfile("bunny/reconstruction/bun_zipper.ply") as stream:
            points = read_vertices(stream)
    return points[rng.choice(len(points), count, replace=False)]


def compare_views(points, i, j, rng, mode, title):
    """Compare initial poses and rigid ICP on exactly the same source and target."""
    import matplotlib.pyplot as plt

    rotation = Rotation.from_euler("xyz", [12, -15, 32], degrees=True).as_matrix()
    offset = np.array([0.03, -0.04, 0.02])
    src = points[i]
    dst = points[j] @ rotation.T + offset + rng.normal(0, 0.0004, (len(j), 3))
    shared = len(np.intersect1d(i, j))
    print(f"{title}  {len(i)} source, {len(j)} target, {shared} shared vertices")
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    fig.suptitle(f"{title} · {shared / len(i):.1%} of source vertices also in target\n"
                 "Front projection · aligned source in orange, target in blue")
    # Use the known inverse pose only for display, so the Bunny is upright.
    target_view = (dst - offset) @ rotation
    center = src.mean(0)
    for row, requested in enumerate(("global", mode)):
        transform, info = register_ellipsoid(
            src, dst, mode=requested, positive_only=True, return_info=True
        )
        initial = transform[:3, :3], transform[:3, 3]
        refined = trimmed_icp(src, dst, *initial)
        print(f"{requested} selected {info.method}  inliers {info.inlier_fraction:.1%}  "
              f"passed inlier gate {info.success}")
        for col, (r, t) in enumerate((initial, refined)):
            stage = "Initial" if col == 0 else "After 25 ICP steps"
            angle = np.degrees(Rotation.from_matrix(r @ rotation.T).magnitude())
            shift = 1000 * np.linalg.norm((r - rotation) @ center + t - offset)
            print(f"  {stage}  rotation error {angle:.2f}°  centroid error {shift:.2f} mm")
            ax = axes[row, col]
            source_view = (src @ r.T + t - offset) @ rotation
            ax.scatter(*target_view[:, :2].T, color="#1976bc", s=3, alpha=0.6)
            ax.scatter(*source_view[:, :2].T, color="#ed7921", s=3, alpha=0.6)
            ax.set_aspect("equal")
            ax.set_title(f"{requested} · {stage}\n{angle:.2f}° and {shift:.2f} mm error")
            ax.set_axis_off()
    plt.show()


def main():
    rng = np.random.default_rng(42)
    points = bunny_sample(rng)
    i, j = [rng.choice(len(points), int(0.8 * len(points)), replace=False) for _ in range(2)]
    compare_views(points, i, j, rng, "auto", "Independent 80% samples")


if __name__ == "__main__":
    main()
