# Registration examples

Run these commands from the repository root. Install the package in editable
mode so the examples use your checkout.

```sh
python -m pip install -e .
python -m einit_examples.registration_viewer --output viewer.html
python -m einit_examples.benchmark_registration --seeds 45 46 --csv results.csv
```

## Explore the registration in 3D

Open `viewer.html` in a browser and drag any panel to rotate all three views.
Switch between the starting pose and the result after 25 ICP steps. Try
`bun000 → chin` and then `chin → bun000` to see how changing the direction
can affect the result. The third panel shows Stanford's reference alignment.

The [viewer generator](registration_viewer.py) embeds the sampled points and
results in a single HTML file. It uses the same dataset and measurement code
as the benchmark below. Once generated, the viewer runs offline. By default
it compares global and local modes on four examples using seed 45. To compare
global and automatic modes in every direction with a local copy of the data,
run

```sh
python -m einit_examples.registration_viewer --archive /path/to/bunny.tar.gz \
  --all-pairs --mode auto --seed 46 --output all_views.html
```

## Benchmark on separate scanner views

[`benchmark_registration.py`](benchmark_registration.py) compares the `global`,
`local`, and `auto` initializers using NumPy and SciPy. It runs without a display
or OpenCV. The first run downloads the [Stanford Bunny archive](https://graphics.stanford.edu/data/3Dscanrep/)
to `~/.cache/einit/bunny.tar.gz`. To run offline, supply the original archive.
This example compares the two modes that can use local patches at a fixed
25 mm radius.

```sh
python -m einit_examples.benchmark_registration \
  --archive /path/to/bunny.tar.gz --modes local auto \
  --local-radius 0.025 --points 3000 --seeds 45 46
```

Omit `--local-radius` to use the package default. Use `--help` for all options.
The benchmark also accepts the test suite's `EINIT_BUNNY_ARCHIVE` environment
variable. An explicit `--archive` takes precedence. Set `EINIT_OFFLINE=1` to
prevent downloads if the archive is missing.

### Protocol

1. Read ten raw range scans and the reference poses from `bunny/data/bun.conf`.
   Use the poses only to select pairs and measure errors. Registration receives
   each scan in its own coordinate frame.
2. Estimate coverage in each direction by checking every tenth point against
   the full opposite scan, using a 2 mm tolerance. Keep pairs with at least 50%
   coverage in each direction. This yields 15 pairs and 30 registrations.
3. For each seed, sample 3,000 points per scan without replacement by default.
   All modes use the same samples. The seeds resample the same object.
4. Run `register_ellipsoid` with `positive_only=True`. Refine every returned
   pose with 25 rigid ICP updates. Each update finds fresh nearest neighbors,
   keeps the closest 70% of matches, and fits a rotation and translation by SVD.

### Interpreting the results

- **Gate** counts poses passing the initializer's inlier requirement, recorded
  as `passed_gate` in the CSV. A high inlier fraction can still occur at a wrong
  orientation.
- **Success** requires less than 5° of rotation error and less than 5 mm of
  displacement at the source centroid after ICP. Displacement compares where
  the estimated and reference poses map the same centroid.
- **Median init ms** measures only the call to `register_ellipsoid`. Times
  depend on the machine and software versions.
- The optional CSV records initial and final errors for every direction,
  requested `mode`, selected `method`, inlier fraction, correspondence
  `threshold` in meters, and coverage in `overlap`. A blank `local_radius`
  means the default was used. Check `local_attempted` to see whether auto
  mode tried local patches even when it chose the global pose.

Compare both directions of a pair before drawing conclusions. Different visible
surfaces affect the source and target centroids, and the nearest-neighbor
refinement can converge to different alignments when the scans are swapped.

## More examples

- [Shuffled point order](point_reoder_test.py) demonstrates registration after
  reordering the destination cloud.
- [Colored cube](cube_feature_matching.py) illustrates how color helps resolve
  geometric symmetries.
- [Random subsampling](rand_overlap_test.py) and [spatial cropping](bbox_overlap_test.py)
  illustrate two ways of reducing overlap on a reconstructed mesh.

The cube and reconstructed mesh visualizations use Matplotlib. For example,
run the cube visualization with

```sh
python -m pip install matplotlib
python -m einit_examples.cube_feature_matching
```
