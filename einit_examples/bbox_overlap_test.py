"""Compare global and local registration when two views omit opposite ends."""

from pathlib import Path
import sys

import numpy as np

if not __package__:  # Also support running this file from a source checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from einit_examples.rand_overlap_test import bunny_sample, compare_views


def main():
    rng = np.random.default_rng(42)
    points = bunny_sample(rng)
    # Cut the two views in object coordinates before transforming the target.
    # Their shared middle region leaves the observed centroids offset.
    x = points[:, 0]
    left, right = np.quantile(x, [0.2, 0.8])
    i = rng.permutation(np.flatnonzero(x <= right))
    j = rng.permutation(np.flatnonzero(x >= left))
    compare_views(points, i, j, rng, "local", "Opposite spatial crops")


if __name__ == "__main__":
    main()
