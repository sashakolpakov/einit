<p align="center">
  <img src="https://raw.githubusercontent.com/sashakolpakov/einit/main/einit_docs/einit.png" alt="einit" height="200">
</p>

# einit

[![PyPI](https://img.shields.io/pypi/v/einit.svg)](https://pypi.org/project/einit/)
[![CI](https://github.com/sashakolpakov/einit/actions/workflows/pylint.yml/badge.svg)](https://github.com/sashakolpakov/einit/actions/workflows/pylint.yml)
[![MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/sashakolpakov/einit/blob/main/LICENSE)

**einit estimates a starting pose for 3D point cloud registration.** It accepts two unordered point sets, which can differ in size, and returns a 4×4 matrix that maps the source into the target frame. Use it to initialize rigid iterative closest point (ICP) refinement. NumPy and SciPy are the only runtime dependencies.

[API reference](https://sashakolpakov.github.io/einit/api.html) · [Examples and benchmark](https://github.com/sashakolpakov/einit/tree/main/einit_examples) · [Release notes](https://github.com/sashakolpakov/einit/blob/main/CHANGELOG.md)

## Quick start

```sh
python -m pip install --upgrade einit
```

```python
import numpy as np
from einit import register_ellipsoid

rng = np.random.default_rng(42)
src = rng.normal(size=(700, 3)) * [4, 2, 1]
R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
dst = rng.permutation(src @ R.T + [1, 2, 3])

T, info = register_ellipsoid(src, dst, mode="auto", positive_only=True, return_info=True)
aligned = src @ T[:3, :3].T + T[:3, 3]
print(info.method, info.success, info.inlier_fraction)
np.testing.assert_allclose(aligned, src @ R.T + [1, 2, 3], atol=1e-9)
```

For just the matrix, call `T = register_ellipsoid(src, dst)`. The 0.1.0 name `ellipsoid_init_icp(src, dst)` also works. **Set `positive_only=True` for physical camera or scanner poses.** The default allows reflections for compatibility.

## Which mode should I use?

| Mode | Best starting point | How it estimates the pose |
|---|---|---|
| `global` (default) | Two samples covering much the same object | Align principal axes and centroids, then score possible signs |
| `local` | Views with different crops or occlusions | Add poses from pairs of local surface patches and compare them with global poses |
| `auto` | Mixed workloads | Try global first and add local proposals if coverage, score or separation is weak |

For cropped scans, matching the observed centroids can yield a poor translation even at the correct rotation. The local method estimates translation from matched patch midpoints. It costs more and needs enough points to estimate stable surface normals.

```python
# Convert the example clouds from centimeters to meters. Distances below are meters.
T, info = register_ellipsoid(
    src * 0.01, dst * 0.01, mode="local", positive_only=True, local_radius=0.025,
    max_correspondence_distance=0.005, min_inlier_fraction=0.5,
    return_info=True,
)
```

Omit the distances for automatic estimates. Start with the defaults and adjust for the sampling density and scale of your scans. A pose passes the inlier requirement when a sufficient fraction of source points has a nearby target. If none pass, einit returns the lowest-cost available pose and `info.success` is false. Check the diagnostics before using the pose. Repeated structures and symmetric objects can give plausible but incorrect alignments.

## RGB, intensity and other invariant channels

Provide matching feature columns for the two clouds. Keep each feature row attached to its own point when you shuffle or subsample.

```python
colors = rng.random((len(src), 3))
order = rng.permutation(len(src))
target = (src @ R.T + [1, 2, 3])[order]
T = register_ellipsoid(
    src, target, src_features=colors, dst_features=colors[order],
    feature_weight=1.0, positive_only=True,
)
```

The feature path keeps geometry-only candidates and adds orientations from spatial–feature moments. It scales standardized feature coordinates with the target's spatial extent. Raw normal vectors rotate between frames, so avoid passing their XYZ components as invariant channels. Set `feature_weight=0` to ignore features.

## Benchmark and interactive viewer

From a source checkout with Python 3.9 or later, run the following commands. The first run downloads the [Stanford Bunny archive](https://graphics.stanford.edu/data/3Dscanrep/) to `~/.cache/einit`. Use `--archive /path/to/bunny.tar.gz` for an offline run.

```sh
python -m pip install -e ".[test]"
python -m einit_examples.benchmark_registration --seeds 45 46 --csv results.csv
python -m einit_examples.registration_viewer --output viewer.html
```

Open `viewer.html` locally to rotate the scans and compare initial and refined poses. The [notebook](https://colab.research.google.com/github/sashakolpakov/einit/blob/main/einit_examples/visual_tests.ipynb) includes additional visual experiments.

In our 0.2.0 run, 15 pairs of raw scans had at least 50% estimated coverage in each direction. We tested both directions with 3,000 points per scan and 25 trimmed rigid ICP updates. Success required less than 5° of rotation error and less than 5 mm of displacement at the source centroid.

| Initializer | Seed 45 | Seed 46 |
|---|---:|---:|
| Global | 0/30 | 0/30 |
| Local | 23/30 | 25/30 |
| Auto | 23/30 | 25/30 |

Automatic mode chose local proposals in every direction in these two samples. The seeds resample the same object. These results illustrate view-dependent cropping on one dataset. They do not predict accuracy on other shapes. [See the protocol and limitations](https://github.com/sashakolpakov/einit/blob/main/einit_examples/README.md).

## Development

```sh
git clone https://github.com/sashakolpakov/einit.git
cd einit
python -m pip install -e ".[all]"
python -m pytest einit_tests
python -m sphinx -W -b html einit_docs einit_docs/_build/html
```

Set `EINIT_BUNNY_ARCHIVE` to a local archive or `EINIT_OFFLINE=1` to skip dataset tests when no cached archive is available. The OpenCV integration test requires the `opencv`, `test` or `all` extra.

## Authors

- **Alexander Kolpakov** (University of Austin at Texas)
- **Michael Werman** (Hebrew University of Jerusalem)  
- **Judah Levin** (University of Austin at Texas)

## License

MIT License - see [LICENSE](https://github.com/sashakolpakov/einit/blob/main/LICENSE) file for details.

## Acknowledgement

This work is supported by the Google Cloud Research Award number GCP19980904.

## Citation

If you use this work, please cite the paper below.

**BibTeX:**
```bibtex
@article{kolpakov2023approach,
  title={An Approach to Robust ICP Initialization},
  author={Kolpakov, Alexander and Werman, Michael},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={45},
  number={10},
  pages={12685--12691},
  year={2023},
  publisher={IEEE},
  doi={10.1109/TPAMI.2023.3287468},
  url={https://ieeexplore.ieee.org/document/10155262}
}
```

**APA:**
Kolpakov, A., & Werman, M. (2023). An Approach to Robust ICP Initialization. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 45(10), 12685-12691. https://doi.org/10.1109/TPAMI.2023.3287468

[![Paper](https://img.shields.io/badge/arXiv-read%20PDF-b31b1b.svg)](https://arxiv.org/abs/2212.05332)
