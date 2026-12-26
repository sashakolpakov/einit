"""Generate a self-contained HTML comparison of two registration modes."""

import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from einit_examples.benchmark_registration import (
    measure, read_dataset, sample_scans, scan_parser,
)


EXAMPLES = [
    ("bun000", "bun315"), ("bun045", "bun090"),
    ("bun000", "chin"), ("chin", "bun000"),
]


def render_case(pair, scans, samples, args):
    """Express all displayed clouds in the same view, centered on the target."""
    src, dst, overlap, ref_r, ref_t = pair
    x, y = samples[src], samples[dst]
    center = y.mean(0)
    view = scans[dst][1]

    def display(points):
        return ((points - center) @ view.T * 1000).round(2).tolist()

    poses = []
    for mode in ("global", args.mode):
        stats, initial, final = measure(x, y, mode, ref_r, ref_t, args.local_radius)
        stages = []
        for stage, (r, t) in (("initial", initial), ("final", final)):
            stages.append(dict(
                points=display(x @ r.T + t),
                deg=stats[stage + "_deg"], mm=stats[stage + "_mm"],
                method=stats["method"], passed=stats["passed_gate"],
            ))
        poses.append(stages)
    poses.append([dict(points=display(x @ ref_r.T + ref_t), deg=0, mm=0)])
    return dict(name=f"{src} → {dst}", target=display(y), poses=poses, overlap=overlap)


def main():
    parser = scan_parser(__doc__)
    parser.add_argument("--output", type=Path, default=Path("viewer.html"))
    parser.add_argument("--mode", choices=("local", "auto"), default="local")
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--all-pairs", action="store_true", help="include all benchmark directions")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    template = Path(__file__).with_name("viewer_template.html")
    if args.output.resolve() == template.resolve():
        parser.error("Choose an output path different from the viewer template")
    scans, pairs = read_dataset(parser, args)
    samples = sample_scans(scans, args.points, args.seed)
    if not args.all_pairs:
        lookup = {pair[:2]: pair for pair in pairs}
        pairs = [lookup[key] for key in EXAMPLES]
    data = dict(
        seed=args.seed, points=args.points, mode=args.mode,
        cases=[render_case(pair, scans, samples, args) for pair in pairs],
    )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = template.read_text(encoding="utf-8").replace("EXAMPLE_DATA", payload)
    args.output.write_text(html, encoding="utf-8")
    print(f"Saved {len(pairs)} registration comparisons to {args.output.resolve()}")


if __name__ == "__main__":
    main()
