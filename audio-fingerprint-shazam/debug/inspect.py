"""Dump-inspection helper: load and summarize artifacts written by
``debug_helpers.dump_pipeline_state`` or ``python -m debug.recognize``.

Usage::

    python -m debug.inspect debug_dumps/<name> [--plot]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m debug.inspect")
    parser.add_argument("dump_dir", help="Directory written by dump_pipeline_state()")
    parser.add_argument("--plot", action="store_true", help="Render saved stages")
    args = parser.parse_args(argv)

    dump = Path(args.dump_dir)
    if not dump.is_dir():
        print(f"error: not a directory: {dump}", file=sys.stderr)
        return 2

    meta_path = dump / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    print(f"dump: {dump}")
    print(f"meta: {json.dumps(meta, indent=2)}")

    arrays = {}
    for key in ("samples", "spectrogram", "peaks", "hashes"):
        path = dump / f"{key}.npy"
        if path.exists():
            arr = np.load(path)
            arrays[key] = arr
            print(f"{key:>12}: shape={arr.shape} dtype={arr.dtype} "
                  f"min={arr.min():.4g} max={arr.max():.4g}")

    if args.plot and "spectrogram" in arrays and "peaks" in arrays:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
        from tests.utils import debug_helpers as dbg

        arrays["spectrogram"]
        peaks = arrays["peaks"]
        dbg.plot_constellation(peaks, title=f"constellation: {dump.name}", show=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
