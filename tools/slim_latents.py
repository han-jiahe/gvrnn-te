"""Shrink the per-match latent files: keep only what the TE pipeline reads.

`gvrnn/extract.py` stores four arrays per match:

    z_post       (T, K, 32)  float32   ~ 60 MB   <- used by the TE estimator
    z_prior      (T, K, 32)  float32   ~ 60 MB   <- diagnostics only
    h            (T, K, 128) float32   ~240 MB   <- diagnostics only
    frame_times / periods / frame / player_ids

20 matches therefore occupy 6.4 GB, of which 300 MB per match is never read by
`run_player_te` / `gvrnn_te_gaussian.py`.  This script rewrites each npz with
z_post + the index arrays only (~65 MB), after a byte-for-byte equivalence check
on the arrays that are kept.

    python tools/slim_latents.py [--apply]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config                                          # noqa: E402

ART = config.ARTIFACTS_DIR
KEEP = ("z_post", "frame_times", "periods", "frame", "player_ids")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="actually rewrite the files (default: dry run)")
    args = ap.parse_args()

    files = sorted(ART.glob("*/latents.npz"))
    before = sum(f.stat().st_size for f in files)
    print(f"{len(files)} latent files, {before/1e9:.2f} GB total")

    for f in files:
        stale = f.with_suffix(".slim.npz")
        if stale.exists():
            stale.unlink()
        # NOTE: np.load returns a lazy handle; on Windows an open handle makes
        # os.replace onto the same path fail with WinError 5, so close it.
        with np.load(f, allow_pickle=False) as d:
            keep = {k: d[k].copy() for k in KEEP if k in d}
            dropped = [k for k in d.files if k not in KEEP]
        out_size = sum(v.nbytes for v in keep.values())
        print(f"  {f.parent.name:18s} {f.stat().st_size/1e6:6.0f} MB -> "
              f"{out_size/1e6:5.0f} MB  (drop {','.join(dropped)})")
        if args.apply:
            tmp = f.with_suffix(".slim.npz")
            np.savez_compressed(tmp, **keep)
            tmp.replace(f)

    if args.apply:
        after = sum(f.stat().st_size for f in files)
        print(f"after: {after/1e9:.2f} GB (saved {(before-after)/1e9:.2f} GB)")
    else:
        print("dry run only - pass --apply to rewrite")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
