"""Train GVRNN for every exported tracking npz, N models at a time.

The npz files must already exist (see scripts/gvrnn_run.py or the
data_loading CLI).  Each worker runs `python -m gvrnn.train` with
OMP_NUM_THREADS fixed so that N models share the CPU predictably.
Workers run with cwd = the repository root.

NOTE (measured): on a GPU box the queue is serialized by CUDA anyway, so
--workers 1 is fastest (56 s/epoch vs 180 s/epoch each with 2 workers).

    python scripts/gvrnn_train_batch.py --workers 4 --threads 5 --epochs 30
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config                                          # noqa: E402

REPO = ROOT                                              # repo root = cwd for subprocesses
ART = config.ARTIFACTS_DIR
LOG = config.RESULTS_DIR / "train_batch.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--only", default=None, help="comma separated artifact tags")
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    args = ap.parse_args()

    tags = sorted(p.name for p in ART.iterdir()
                  if p.is_dir() and (p / "tracking.npz").exists())
    if args.only:
        wanted = set(args.only.split(","))
        tags = [t for t in tags if t in wanted]

    todo = [t for t in tags if not (ART / t / "model" / "best_model.pt").exists()]
    log(f"queue: {len(todo)} models to train (of {len(tags)}), "
        f"workers={args.workers} threads={args.threads} epochs={args.epochs}")
    print("  " + ", ".join(todo))

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["MKL_NUM_THREADS"] = str(args.threads)
    env["PYTHONIOENCODING"] = "utf-8"

    running: list[tuple[str, subprocess.Popen, float]] = []
    queue = list(todo)
    failed: list[str] = []

    while queue or running:
        while queue and len(running) < args.workers:
            tag = queue.pop(0)
            adir = ART / tag
            out = open(adir / "train.out", "w", encoding="utf-8")
            err = open(adir / "train.err", "w", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, "-m", "gvrnn.train",
                 "--npz", str(adir / "tracking.npz"),
                 "--out-dir", str(adir / "model"),
                 "--device", args.device, "--epochs", str(args.epochs)],
                cwd=REPO, stdout=out, stderr=err, env=env)
            running.append((tag, proc, time.time()))
            log(f"start {tag}")

        time.sleep(20)
        still = []
        for tag, proc, t0 in running:
            rc = proc.poll()
            if rc is None:
                still.append((tag, proc, t0))
            elif rc == 0:
                log(f"done  {tag}  ({time.time() - t0:.0f}s)")
            else:
                log(f"FAIL  {tag}  rc={rc}")
                failed.append(tag)
        running = still

    log(f"finished; failed={failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
