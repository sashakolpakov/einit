# Release notes

## 0.2.0

### Registration

- Added `register_ellipsoid` with optional paired local patches, automatic fallback, feature channels and pose diagnostics.
- Added support for unequal cloud sizes and shuffled points. Candidate scoring uses capped squared spatial distances to limit the effect of missing points.
- Added directed feature moments alongside principal axes, with spatially scaled feature matching. This helps distinguish objects with symmetric geometry and asymmetric colors.
- Enforced `positive_only=True` even when no candidate meets the inlier requirement. Use `return_info=True` and inspect `info.success` to detect that case.
- Estimated spacing from distinct target vertices without modifying NumPy's random state.

### Upgrading from 0.1.0

Existing calls to `ellipsoid_init_icp(src, dst)` still return a 4×4 matrix. The implementation now finds nearest neighbors, so results can change on noisy or ambiguous inputs. Inputs need at least three finite 3D points and nonzero spatial extent in each cloud. By default the global search can return reflections. Choose `positive_only=True` for proper rotations.

### Evaluation

- Added tests for independent samples, asymmetric crops, unit conversions, geometry and feature ambiguity, and rigid ICP refinement.
- Added a reproducible [raw scan benchmark and HTML viewer](einit_examples/README.md). Corrected notebook timings and removed unsupported speed claims.

## 0.1.0

Initial PyPI release with ellipsoid-based initialization for corresponding point sets.
