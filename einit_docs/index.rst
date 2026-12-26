einit
=====

Estimate a starting pose for iterative closest point (ICP) registration
from two unlabelled 3D point clouds. The clouds can have different sizes
and point order. The output maps source coordinates into the target frame.

Install
-------

.. code-block:: console

   $ python -m pip install --upgrade einit

Quick start
-----------

.. doctest::

   >>> import numpy as np
   >>> from einit import register_ellipsoid
   >>> rng = np.random.default_rng(42)
   >>> src = rng.normal(size=(500, 3)) * [4, 2, 1]
   >>> dst = rng.permutation(src + [1, 2, 3])
   >>> T, info = register_ellipsoid(src, dst, mode="auto", positive_only=True, return_info=True)
   >>> aligned = src @ T[:3, :3].T + T[:3, 3]
   >>> np.testing.assert_allclose(aligned, src + [1, 2, 3], atol=1e-10)
   >>> info.success
   True

Use ``global`` for two samples covering similar regions. Choose ``local``
when the observations omit different parts of the object. Choose ``auto``
to run local matching only after a weak global result. Use
``positive_only=True`` for physical rotations.

.. toctree::
   :maxdepth: 2

   api
   examples
   algorithm
   integration

Links
-----

* `Source and release notes <https://github.com/sashakolpakov/einit>`_
* `PyPI <https://pypi.org/project/einit/>`_
* `Original paper by Kolpakov and Werman <https://doi.org/10.1109/TPAMI.2023.3287468>`_
