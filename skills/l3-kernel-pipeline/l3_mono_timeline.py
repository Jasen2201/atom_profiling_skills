"""Convert ATOM mono-kernel timeline stamps to Chrome trace JSON for Perfetto UI.

    l3_mono_timeline.py <file.pt>... [--points n0,n1,...]

Each input is a `<prefix>_r<rank>_s<S>_<i>.pt` file that ATOM writes under
`ATOM_MONO_TIMELINE`: an int64 [layer][CTA][point] tensor of `s_memrealtime`
ticks (100 MHz), 0 where a point was never reached. Per layer and CTA, reached
points are ordered by stamp time (kernels stamp out of index order), and each
one after the first becomes one `X` slice from the point stamped before it to
it, named after it (a point stamps the end of its phase), from
`--points` or `p<k>`. pid is one per layer, named `r<rank> L<layer>`; tid is
the CTA. Each file is anchored on its own: its smallest stamp maps to the
file's mtime in epoch microseconds, since ticks are not comparable across
devices. Writes `artifacts/l3_mono_<input stem>.json.gz` under the current
directory and prints each path.
"""

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import torch

TICKS_PER_US = 100  # s_memrealtime runs at 100 MHz
_NAME = re.compile(r"_r(\d+)_s\d+_\d+$")


def convert(path, points=None) -> dict:
    """The Chrome trace of one timeline `.pt` file."""
    path = Path(path)
    match = _NAME.search(path.stem)
    if not match:
        raise ValueError(f"{path}: name does not end in _r<rank>_s<S>_<i>.pt")
    rank = int(match[1])
    stamps = torch.load(path, map_location="cpu").tolist()
    reached = [t for layer in stamps for cta in layer for t in cta if t]
    if not reached:
        raise ValueError(f"{path}: no point reached")
    t0 = min(reached)
    base_us = path.stat().st_mtime_ns / 1000

    def us(tick):
        return base_us + (tick - t0) / TICKS_PER_US

    events = []
    for layer, ctas in enumerate(stamps):
        events.append({"ph": "M", "name": "process_name", "pid": layer,
                       "args": {"name": f"r{rank} L{layer}"}})
        for cta, row in enumerate(ctas):
            hits = sorted(((k, t) for k, t in enumerate(row) if t), key=lambda h: h[1])
            for (_, start), (k, end) in zip(hits, hits[1:]):
                name = points[k] if points and k < len(points) else f"p{k}"
                events.append({"ph": "X", "name": name, "pid": layer, "tid": cta,
                               "ts": us(start), "dur": (end - start) / TICKS_PER_US})
    return {"traceEvents": events}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+", type=Path, help="timeline .pt files")
    parser.add_argument("--points", type=lambda s: s.split(","),
                        help="comma-separated point names, index k names point k")
    args = parser.parse_args(argv)
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    for f in args.files:
        out = out_dir / f"l3_mono_{f.stem}.json.gz"
        with gzip.open(out, "wt") as fh:
            json.dump(convert(f, args.points), fh)
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
