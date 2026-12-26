How the initializer works
=========================

Global poses
------------

Subtract the means of both clouds to obtain matrices :math:`X,Y` with
points stored as rows. Let :math:`U_X,U_Y` be eigenvector matrices of
:math:`X^T X,Y^T Y` in ascending eigenvalue order. For a diagonal
matrix :math:`D` of axis signs the corresponding candidate is

.. math::

   R = U_Y D U_X^T,\qquad t = \bar y - R \bar x.

There are eight sign choices. With ``positive_only=True`` the search keeps
the four with determinant +1, accounting for the handedness of both
eigenvector matrices. Repeated eigenvalues leave a whole subspace without
a unique basis. Sign enumeration alone cannot resolve this ambiguity.

Feature poses
-------------

For clouds with invariant attributes, center the feature columns and compute
:math:`C_X = X^T F_X` and :math:`C_Y = Y^T F_Y`. For the same observations
under a rigid transform, :math:`C_Y = R C_X`. The singular value decomposition

.. math::

   C_Y C_X^T = U \Sigma V^T,\qquad
   R = U\,\mathrm{diag}(1,1,\det(UV^T))\,V^T

gives a directed rotation candidate when the first two singular values
are sufficiently large relative to the largest. If reflections are allowed,
the opposite parity is also tested. One intensity channel alone cannot
supply two independent directions.

For additional axes let :math:`A=X^T X` and :math:`B=C_X C_X^T`. The augmented
source matrix for feature weight :math:`w` is

.. math::

   A + w\,\frac{\mathrm{tr}(A)}{\mathrm{tr}(B)}B.

The target uses the same rule. A zero feature trace leaves the matrix
unchanged. All original geometric hypotheses remain available.

The correspondence search scales each varying target feature channel to
unit standard deviation, then multiplies by the weight and median target
radius. The same transformation applies to the source features. This
keeps the spatial and feature distances comparable after a change of
spatial units. Neighbors are selected in this augmented space, while
eligibility uses only their spatial residuals.

Local poses
-----------

Different views often have different centroids. The local path estimates
translation using patch midpoints. It selects up to 150 spatially dispersed
anchors in each cloud, estimates the least-variance direction of each
neighborhood relative to its anchor, and discards unstable patches.

For two anchors separated by distance :math:`d`, let :math:`e` be their
unit baseline and :math:`n,m` their unoriented normals. Define
:math:`p=n^T e,\ q=m^T e,\ z=n^T m`. With patch radius :math:`r` the key is

.. math::

   (d/r,\ \min(|p|,|q|),\ \max(|p|,|q|),\ |z|,\ pqz).

This key is unchanged by reversing either normal or exchanging the two
anchors. The baseline and a normal define a local frame. Matching keys
gives up to 900 pairs of frames, with two possible proper rotations per
match. A coarse screen on at most 96 probes keeps up to 20 candidates.
They compete against the global proposals. If no usable frames exist,
the global result stands.

The approach is related to
`point pair features <https://campar.in.tum.de/pub/drost2010CVPR/drost2010CVPR.pdf>`_
and `local reference frames <https://doi.org/10.1371/journal.pone.0187943>`_.

Scoring and automatic fallback
------------------------------

For spatial nearest-neighbor residuals :math:`d_i` and cutoff :math:`\tau`,
the normalized cost is

.. math::

   L = \frac{1}{N}\sum_i \min\left((d_i/\tau)^2, 1\right).

A qualifying pose takes priority over one that fails the minimum inlier
requirement. Within each group the lowest cost wins. Feature disagreement
breaks spatial ties. Sampling order never acts as a point correspondence.

The default global cutoff is three times the median nearest-neighbor
spacing between distinct target points. When local hypotheses exist,
all candidates are compared at one fifth of the patch radius. An explicit
``max_correspondence_distance`` overrides both defaults.

Automatic mode requests local proposals if the best global fit fails the
gate, covers less than 80% of the source, costs more than 0.25, or has a
score margin below 0.05. These are heuristics. They can miss an incorrect
but apparently strong global pose. Try ``local`` explicitly for severe crops.
