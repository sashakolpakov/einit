API reference
=============

.. currentmodule:: einit

.. autofunction:: register_ellipsoid

Reading the diagnostics
-----------------------

.. autoclass:: RegistrationInfo
   :no-members:

With ``return_info=True`` the second return value is a named tuple.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Interpretation
   * - ``success``
     - At least one point matched and the selected pose passed the inlier requirement. An incorrect pose can pass this test.
   * - ``method``
     - Source of the selected proposal. One of ``global``, ``feature`` or ``local``. A global candidate may win even when local search was requested.
   * - ``inlier_fraction``
     - Fraction of source points with spatial residual at or below the cutoff.
   * - ``score``
     - Mean capped squared residual divided by the squared cutoff. Lower is better. Values range from zero to one.
   * - ``score_margin``
     - Cost of the next distinct pose with the same eligibility minus the winning cost. ``None`` if there is no such competitor. A small gap can indicate ambiguity or similar proposals.
   * - ``eigenvalue_gaps``
     - Two arrays for source and target. Each contains the two adjacent gaps of the sorted spatial eigenvalues, divided by the largest eigenvalue. Small gaps indicate potentially unstable axes.
   * - ``threshold``
     - Final spatial cutoff in the input coordinate units.
   * - ``candidates``
     - Count of proposals ranked in the final comparison, including any duplicates.
   * - ``local_attempted``
     - Whether the algorithm attempted to add local poses. A sparse surface may produce none.

The result is an initialization estimate. Use independent checks on final alignment
when the object has repeated features, the overlap is small or the score is poor.
A failed gate still returns a pose. Set ``return_info=True`` if your application
must reject these cases.

Other public functions
----------------------

.. autofunction:: barycentered

.. autofunction:: ellipsoid_init_icp
