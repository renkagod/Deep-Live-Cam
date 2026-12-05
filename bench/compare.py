"""Compare benchmark runs side by side.

  .venv/Scripts/python bench/compare.py                  # last 5 runs
  .venv/Scripts/python bench/compare.py baseline trt     # runs whose folder contains these labels
  .venv/Scripts/python bench/compare.py -n 10

The first run is the reference; the others show the change against it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"

# (title, path in result.json, higher is better)
ROWS = [
    ("FPS", ("speed", "fps"), True),
    ("frame p50 ms", ("speed", "frame_ms", "p50"), False),
    ("frame p95 ms", ("speed", "frame_ms", "p95"), False),
    ("detect ms", ("speed", "stages_ms", "detect", "mean"), False),
    ("swap model ms", ("speed", "stages_ms", "swap_model", "mean"), False),
    ("swap_face ms", ("speed", "stages_ms", "swap_face", "mean"), False),
    ("paste ms", ("speed", "stages_ms", "paste", "mean"), False),
    ("enhancer ms", ("speed", "stages_ms", "enhancer", "mean"), False),
    ("post ms", ("speed", "stages_ms", "post", "mean"), False),
    ("VRAM peak MB", ("speed", "vram_peak_mb"), False),
    ("GPU util %", ("speed", "gpu_util_mean"), None),
    ("CPU %", ("speed", "cpu_percent"), False),
    ("load s", ("load_s",), False),
    ("coverage", ("quality", "coverage"), True),
    ("identity", ("quality", "identity_mean"), True),
    ("identity p10", ("quality", "identity_p10"), True),
    ("flicker", ("quality", "flicker"), False),
]


def get(d: dict, path: tuple):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def pick(labels: list[str], n: int) -> list[Path]:
    runs = sorted(p for p in RESULTS.glob("*/result.json"))
    if labels:
        chosen = []
        for label in labels:
            hits = [r for r in runs if label in r.parent.name]
            if not hits:
                sys.exit(f"no run matches '{label}'")
            chosen.append(hits[-1])
        return chosen
    return runs[-n:]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("labels", nargs="*")
    p.add_argument("-n", type=int, default=5)
    args = p.parse_args()
    paths = pick(args.labels, args.n)
    if not paths:
        sys.exit(f"no results in {RESULTS}")
    runs = [json.loads(x.read_text(encoding="utf-8")) for x in paths]

    heads = [f"{r['label']} ({r['git']['commit']}{'*' if r['git']['dirty'] else ''})" for r in runs]
    width = max(16, *(len(h) for h in heads)) + 2
    print(f"{'':16s}" + "".join(h.rjust(width) for h in heads))
    for title, path, higher in ROWS:
        values = [get(r, path) for r in runs]
        if all(v is None for v in values):
            continue
        ref = values[0]
        cells = []
        for i, v in enumerate(values):
            if v is None:
                cells.append("-".rjust(width))
                continue
            text = f"{v:g}" if isinstance(v, (int, float)) else str(v)
            if i and isinstance(ref, (int, float)) and isinstance(v, (int, float)) and ref:
                delta = (v - ref) / abs(ref) * 100
                mark = ""
                if higher is not None and abs(delta) >= 2:
                    mark = " +" if (delta > 0) == higher else " -"
                text += f" ({delta:+.0f}%){mark}"
            cells.append(text.rjust(width))
        print(f"{title:16s}" + "".join(cells))

    settings = [r["settings"] for r in runs]
    diff = {k for s in settings for k in s if any(s.get(k) != t.get(k) for t in settings)}
    if diff:
        print("\nsettings differ:", ", ".join(f"{k}=" + "/".join(str(s.get(k)) for s in settings)
                                           for k in sorted(diff)))
    if len({r["video"]["path"] for r in runs}) > 1 or len({r["source"] for r in runs}) > 1:
        print("warning: runs use different clips or sources, quality numbers are not comparable")


if __name__ == "__main__":
    main()
