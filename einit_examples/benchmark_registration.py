"""Compare initializers on overlapping raw Stanford Bunny scans with trimmed ICP."""

import argparse
import csv
from itertools import combinations
import os
from pathlib import Path
import sys
import tarfile
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if not __package__:  # Also support running the file directly from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from einit import register_ellipsoid


ARCHIVE_URL = "https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz"
MODES = ("global", "local", "auto")


def cached_archive():
    """Download once, keeping the dataset outside the checkout."""
    path = Path.home() / ".cache" / "einit" / "bunny.tar.gz"
    if not path.exists():
        if os.environ.get("EINIT_OFFLINE") == "1":
            raise FileNotFoundError("Offline mode requires a cached archive or --archive PATH")
        print(f"Downloading {ARCHIVE_URL} to {path}", flush=True)
        with urlopen(ARCHIVE_URL, timeout=60) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def read_vertices(stream):
    """Read only the vertex records of an ASCII Stanford range image."""
    count = None
    for line in stream:
        if line.startswith(b"element vertex "):
            count = int(line.split()[2])
        if line.startswith(b"end_header"):
            break
    if not count:
        raise ValueError("Missing vertex count in the scan header")
    return np.loadtxt(stream, max_rows=count, usecols=(0, 1, 2))


def load_scans(path):
    """Read file coordinates and reference poses without extracting any files."""
    scans = {}
    with tarfile.open(path, "r:gz") as archive:
        with archive.extractfile("bunny/data/bun.conf") as config:
            lines = config.read().decode().splitlines()
        for line in lines:
            if not line.startswith("bmesh "):
                continue
            _, filename, *pose = line.split()
            with archive.extractfile("bunny/data/" + filename) as stream:
                points = read_vertices(stream)
            # Stanford's quaternion has the opposite rotation convention to
            # SciPy's active rotation. In world coordinates p_world = R p + t.
            rotation = Rotation.from_quat(np.array(pose[3:], float)).as_matrix().T
            scans[Path(filename).stem] = points, rotation, np.array(pose[:3], float)
    return scans


def overlapping_pairs(scans):
    """Select both directions of pairs with at least 50% coverage each way."""
    trees = {k: cKDTree(x @ r.T + t) for k, (x, r, t) in scans.items()}

    def coverage(a, b):
        distances, _ = trees[b].query(trees[a].data[::10], distance_upper_bound=0.002)
        return np.mean(distances < 0.002)

    for a, b in combinations(scans, 2):
        overlap = min(coverage(a, b), coverage(b, a))
        if overlap < 0.5:
            continue
        for src, dst in ((a, b), (b, a)):
            _, src_r, src_t = scans[src]
            _, dst_r, dst_t = scans[dst]
            yield src, dst, overlap, dst_r.T @ src_r, dst_r.T @ (src_t - dst_t)


def trimmed_icp(src, dst, rotation, translation):
    """Run 25 rigid fits on the closest 70% of current nearest neighbors."""
    tree = cKDTree(dst)
    keep = int(0.7 * len(src))
    for _ in range(25):
        distances, indices = tree.query(src @ rotation.T + translation)
        selected = np.argpartition(distances, keep)[:keep]
        # Fit directly from the original source points at each step.
        x, y = src[selected], dst[indices[selected]]
        cx, cy = x.mean(0), y.mean(0)
        u, _, vt = np.linalg.svd((y - cy).T @ (x - cx))
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        rotation = u @ vt
        translation = cy - rotation @ cx
    return rotation, translation


def measure(src, dst, mode, ref_r, ref_t, local_radius=None):
    """Return metrics and both poses for the benchmark and interactive viewer."""
    center = src.mean(0)

    def errors(r, t):
        angle = np.degrees(Rotation.from_matrix(r @ ref_r.T).magnitude())
        displacement = 1000 * np.linalg.norm((r - ref_r) @ center + t - ref_t)
        return angle, displacement

    start = perf_counter()
    transform, info = register_ellipsoid(
        src, dst, mode=mode, positive_only=True, return_info=True, local_radius=local_radius
    )
    init_ms = 1000 * (perf_counter() - start)
    rotation, translation = transform[:3, :3], transform[:3, 3]
    if np.linalg.det(rotation) <= 0:
        raise ValueError(f"{mode} returned an improper rotation with positive_only=True")
    initial = rotation, translation
    refined = trimmed_icp(src, dst, *initial)
    initial_deg, initial_mm = errors(*initial)
    final_deg, final_mm = errors(*refined)
    stats = dict(
        method=info.method, passed_gate=int(info.success), inlier_fraction=info.inlier_fraction,
        local_attempted=int(info.local_attempted), threshold=info.threshold,
        init_ms=init_ms, initial_deg=initial_deg, initial_mm=initial_mm,
        final_deg=final_deg, final_mm=final_mm,
        success=int(final_deg < 5 and final_mm < 5),
    )
    return stats, initial, refined


def scan_parser(description):
    """Share the same input options between the two examples."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--archive", type=Path, default=os.environ.get("EINIT_BUNNY_ARCHIVE"),
                        help="existing bunny.tar.gz (defaults to EINIT_BUNNY_ARCHIVE)")
    parser.add_argument("--points", type=int, default=3000, help="points sampled per scan")
    parser.add_argument("--local-radius", type=float, help="local patch radius in meters")
    return parser


def read_dataset(parser, args):
    """Load and validate the scanner views."""
    if args.archive and not args.archive.is_file():
        parser.error(f"File not found: {args.archive}")
    if args.local_radius is not None and not (0 < args.local_radius < np.inf):
        parser.error("Local radius must be finite and positive")
    try:
        scans = load_scans(args.archive or cached_archive())
    except (OSError, KeyError, tarfile.TarError, ValueError) as exc:
        parser.error(f"Could not load Stanford Bunny scans: {exc}")
    if not scans or not 5 <= args.points <= min(len(x) for x, _, _ in scans.values()):
        parser.error("Need at least five sampled points and enough vertices in every scan")
    pairs = list(overlapping_pairs(scans))
    if not pairs:
        parser.error("No qualifying scan pairs")
    return scans, pairs


def sample_scans(scans, points, seed):
    """Sample each view once so every method sees exactly the same points."""
    rng = np.random.default_rng(seed)
    return {k: x[rng.choice(len(x), points, replace=False)] for k, (x, _, _) in scans.items()}


def main():
    parser = scan_parser(__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[45], help="sampling seeds")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--csv", type=Path, help="save per-direction results")
    args = parser.parse_args()
    if min(args.seeds) < 0:
        parser.error("Seeds must be nonnegative")
    scans, pairs = read_dataset(parser, args)
    results = []
    print(f"{len(pairs)} directions, {args.points} points per scan")
    print("seed    mode     gate    success   median init ms   median final deg   median final mm")
    for seed in args.seeds:
        samples = sample_scans(scans, args.points, seed)
        for mode in args.modes:
            rows = []
            for a, b, overlap, ref_r, ref_t in pairs:
                stats, _, _ = measure(samples[a], samples[b], mode, ref_r, ref_t, args.local_radius)
                rows.append(dict(seed=seed, points=args.points, mode=mode,
                                 local_radius=args.local_radius, src=a, dst=b,
                                 overlap=overlap, **stats))
            results.extend(rows)
            wins = sum(row["success"] for row in rows)
            passed = sum(row["passed_gate"] for row in rows)
            medians = [np.median([r[k] for r in rows])
                       for k in ("init_ms", "final_deg", "final_mm")]
            print(f"{seed:<8}{mode:<9}{passed:2}/{len(rows)}   {wins:2}/{len(rows)}"
                  f"{medians[0]:17.2f}{medians[1]:19.2f}{medians[2]:18.2f}", flush=True)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
