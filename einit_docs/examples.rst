Choosing a mode
===============

Independent subsampling
-----------------------

When both observations cover similar regions, start with the global path.
Different point counts are fine. Keep source and destination in the same units.

.. doctest::

   >>> import numpy as np
   >>> from einit import register_ellipsoid
   >>> rng = np.random.default_rng(18)
   >>> points = rng.normal(size=(2000, 3)) * [4, 2, 1]
   >>> i = rng.choice(len(points), 1600, replace=False)
   >>> j = rng.choice(len(points), 1700, replace=False)
   >>> src, dst = points[i], points[j] + [1, 2, 3]
   >>> T = register_ellipsoid(src, dst, positive_only=True)
   >>> T.shape
   (4, 4)

Spatial cropping
----------------

In this example, the two views omit opposite ends of a curved surface.
The local initializer estimates a translation independently of the
observed cloud centroids.

.. doctest::

   >>> rng = np.random.default_rng(3)
   >>> x, y = rng.uniform(-1, 1, (1500, 2)).T
   >>> points = np.column_stack((x, y, .5*x**2 - .1*y**2 + .13*np.sin(6*y)))
   >>> src = points[x < .67]
   >>> dst = points[x > -.67][:, [1, 2, 0]] + [.4, .7, -.2]
   >>> T, info = register_ellipsoid(src, dst, mode="local", positive_only=True, return_info=True)
   >>> info.local_attempted
   True
   >>> np.testing.assert_allclose(T[:3, 3], [.4, .7, -.2], atol=.01)

Start with the default radius. Increase it if neighborhoods have too
few points. Decrease it if a neighborhood spans unrelated parts of the
object. Pass ``local_radius`` in the same units as the point coordinates.

Color and intensity
-------------------

Use the same channels for both views. Transformations must preserve
the attribute values up to measurement noise. Raw surface normal
components rotate, so they do not satisfy this assumption.

.. doctest::

   >>> colors = rng.random((len(points), 3))
   >>> order = rng.permutation(len(points))
   >>> dst = points[order] + [2, 1, 0]
   >>> T = register_ellipsoid(points, dst, src_features=colors,
   ...                        dst_features=colors[order], feature_weight=1.0,
   ...                        positive_only=True)
   >>> np.testing.assert_allclose(T[:3, 3], [2, 1, 0], atol=1e-9)

A scalar intensity array may have shape ``(N,)``. Reduce
``feature_weight`` when measurements vary across views. Uninformative
features can harm matching even if the geometric axes are reliable.
