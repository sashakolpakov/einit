Integration and evaluation
==========================

Applying the pose
-----------------

The returned matrix maps the source to the target. With row-major point
arrays, use ``aligned = src @ T[:3, :3].T + T[:3, 3]``. For OpenCV, install
``einit[opencv]`` and pass the matrix directly to ``perspectiveTransform``.

.. code-block:: python

   import cv2
   import numpy as np
   from einit import register_ellipsoid

   rng = np.random.default_rng(8)
   src = rng.normal(size=(500, 3)) * [3, 2, 1]
   dst = rng.permutation(src + [0, 1, 2])
   T = register_ellipsoid(src, dst, positive_only=True)
   aligned = cv2.perspectiveTransform(src[:, None, :], T)[:, 0, :]

For an ICP solver that accepts an initial transform, pass the original
points and ``T``. Alternatively, apply ``T`` once and initialize the solver
at identity. If the solver then estimates an incremental transform
``delta``, the full transformation is ``delta @ T``.

Rigid ICP with partial observations
-----------------------------------

The repository includes a NumPy and SciPy implementation of trimmed ICP
in the `benchmark <https://github.com/sashakolpakov/einit/blob/main/einit_examples/benchmark_registration.py>`_.
It updates nearest neighbors, retains the closest 70% and solves a proper
rotation and translation by SVD at each step. It never uses array indices
as known correspondences.

From the repository root, run

.. code-block:: console

   $ python -m pip install -e ".[test]"
   $ python -m einit_examples.benchmark_registration --seeds 45 46 --csv results.csv
   $ python -m einit_examples.registration_viewer --output viewer.html

The examples use the raw range scans and reference poses in the
`Stanford Bunny archive <https://graphics.stanford.edu/data/3Dscanrep/>`_.
The first run caches the download. Pass ``--archive PATH`` to use a local
copy. Open the generated HTML file to rotate the clouds together and
compare the starting pose with the result after 25 iterations.

The `benchmark protocol <https://github.com/sashakolpakov/einit/blob/main/einit_examples/README.md>`_
reports errors in degrees and millimeters for both directions of each
pair. The two seeds sample the same object, so they measure sensitivity
to sampling. Other objects, levels of noise and sensor densities can
produce different results.
