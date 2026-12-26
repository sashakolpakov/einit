"""Compare geometry and RGB on independent samples of a symmetric cube."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

if not __package__:  # Also support running this file from a source checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from einit import register_ellipsoid


def make_colored_cube(grid_n=14):
    """Color opposite faces with equal contrast in each RGB channel."""
    grid = np.linspace(-0.95, 0.95, grid_n)
    face = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    points, colors = [], []
    for axis in range(3):
        for sign in (-1, 1):
            points.append(np.insert(face, axis, sign, axis=1))
            color = 0.5 + 0.45 * sign * np.eye(3)[axis]
            colors.append(np.tile(color, (len(face), 1)))
    return np.vstack(points), np.vstack(colors)


def main():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    points, rgb = make_colored_cube()
    i, j = [rng.choice(len(points), int(0.8 * len(points)), replace=False) for _ in range(2)]
    rotation = Rotation.from_euler("xyz", [25, -17, 55], degrees=True).as_matrix()
    offset = np.array([0.3, -0.4, 0.2])
    src = points[i]
    dst = points[j] @ rotation.T + offset + rng.normal(0, 0.01, src.shape)

    panels = [("Target", dst, rgb[j])]
    for label, weight in [("Geometry", 0.0), ("Geometry + RGB", 1.0)]:
        transform, info = register_ellipsoid(
            src, dst, src_features=rgb[i], dst_features=rgb[j],
            feature_weight=weight, positive_only=True, return_info=True,
        )
        r, t = transform[:3, :3], transform[:3, 3]
        # The known pose distinguishes rotations that merely swap colored faces.
        angle = np.degrees(Rotation.from_matrix(r @ rotation.T).magnitude())
        shift = np.linalg.norm((r - rotation) @ src.mean(0) + t - offset)
        print(f"{label} ({info.method})  rotation error {angle:.2f}°  "
              f"centroid error {shift:.4f}  inliers {info.inlier_fraction:.1%}")
        panels.append((f"{label}\n{angle:.2f}° rotation error", src @ r.T + t, rgb[i]))

    fig = plt.figure(figsize=(11, 4.5))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.79, bottom=0.02, wspace=0.05)
    fig.suptitle("Compare the face colors across views of a cube")
    for index, (label, cloud, colors) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        ax.scatter(*cloud.T, c=colors, s=14, depthshade=False)
        if hasattr(ax, "set_box_aspect"):
            ax.set_box_aspect((1, 1, 1))
        ax.set(xlim=offset[0] + np.array([-1.8, 1.8]),
               ylim=offset[1] + np.array([-1.8, 1.8]),
               zlim=offset[2] + np.array([-1.8, 1.8]), title=label)
        ax.set_axis_off()
    plt.show()


if __name__ == "__main__":
    main()
