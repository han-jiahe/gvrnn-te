"""One-shot driver: train (GPU) -> extract -> Gaussian TE -> analyse -> report.

Each stage is idempotent and wrapped in try/except, so a failure in one match
is logged and the run continues.  Designed to be started once in the
background and left alone.  Subprocesses run with cwd = the repository root
so `python -m gvrnn.train` / `-m data_loading` import the repo modules.

    python scripts/gvrnn_full_pipeline.py --epochs 30 --device cuda
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config                                          # noqa: E402

REPO = ROOT                                              # repo root = cwd for subprocesses
ART = config.ARTIFACTS_DIR
RES = config.RESULTS_DIR / "te_json"
LOG = config.RESULTS_DIR / "pipeline.log"
PY = sys.executable


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def call(cmd: list[str], cwd: Path | None = None) -> bool:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=str(cwd or REPO), capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
    except Exception:
        log("EXC while launching: " + " ".join(cmd))
        log(traceback.format_exc()[-1500:])
        return False
    if p.returncode != 0:
        log(f"FAILED rc={p.returncode}: {' '.join(cmd[:6])} ...")
        log((p.stderr or "")[-1200:])
        return False
    tail = [l for l in (p.stdout or "").splitlines() if l.strip()][-1:]
    for l in tail:
        log("    " + l[:150])
    log(f"    ok ({time.time() - t0:.0f}s)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-surrogates", type=int, default=200)
    args = ap.parse_args()

    if not ART.exists():
        raise SystemExit(f"no artifacts dir at {ART} - export tracking npz "
                         f"first (python -m data_loading ...)")
    tags = sorted(p.name for p in ART.iterdir()
                  if p.is_dir() and (p / "tracking.npz").exists())
    log(f"=== pipeline start: {len(tags)} matches, device={args.device} ===")

    # ---------------------------------------------------------------- train
    for tag in tags:
        adir = ART / tag
        if (adir / "model" / "best_model.pt").exists():
            log(f"train  {tag}: exists, skip")
            continue
        log(f"train  {tag}: starting")
        call([PY, "-m", "gvrnn.train", "--npz", str(adir / "tracking.npz"),
              "--out-dir", str(adir / "model"), "--device", args.device,
              "--epochs", str(args.epochs)])

    # --------------------------------------------------------------- extract
    for tag in tags:
        adir = ART / tag
        model = adir / "model" / "best_model.pt"
        lat = adir / "latents.npz"
        if lat.exists():
            log(f"extract {tag}: exists, skip")
            continue
        if not model.exists():
            log(f"extract {tag}: no model, skip")
            continue
        log(f"extract {tag}: starting")
        call([PY, "-m", "gvrnn.extract", "--npz", str(adir / "tracking.npz"),
              "--model", str(model), "--out", str(lat),
              "--device", args.device])

    # -------------------------------------------------------------------- TE
    RES.mkdir(parents=True, exist_ok=True)
    script = ROOT / "scripts" / "gvrnn_te_gaussian.py"
    for tag in tags:
        lat = ART / tag / "latents.npz"
        out = RES / f"{tag}_te.json"
        if out.exists():
            log(f"te     {tag}: exists, skip")
            continue
        if not lat.exists():
            log(f"te     {tag}: no latents, skip")
            continue
        log(f"te     {tag}: starting")
        call([PY, str(script), "--latents", str(lat),
              "--pca-dims", "1", "2", "--stride", "10",
              "--n-surrogates", str(args.n_surrogates),
              "--out", str(out)], cwd=ROOT)

    # ------------------------------------------------------- analyse + report
    log("analyse: starting")
    call([PY, str(ROOT / "scripts" / "gvrnn_analyze.py")], cwd=ROOT)
    log("report: starting")
    call([PY, str(ROOT / "scripts" / "gvrnn_report.py")], cwd=ROOT)
    log("=== pipeline done ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
