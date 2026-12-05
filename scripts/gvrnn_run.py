"""Orchestrate the gvrnn-te pipeline over the local SkillCorner matches.

Runs, for every (match, team):
    1. data_loading  -> artifacts/<match>_<team>/tracking.npz
    2. gvrnn.train   -> artifacts/<match>_<team>/model/best_model.pt
    3. gvrnn.extract -> artifacts/<match>_<team>/latents.npz
    4. run_player_te -> results/te_json/<match>_<team>_te.json (player->player)

Every step is skipped when its output already exists, so the driver can be
re-run after an interruption.  All subprocesses run with cwd = the repository
root so the repository's modules import correctly.  Note this runs the FULL
3-estimator grid via run_player_te (KSG is ~300x the Gaussian cost); for the
fast Gaussian-only route use scripts/gvrnn_full_pipeline.py.

Usage
-----
    python scripts/gvrnn_run.py --teams home --epochs 30
    python scripts/gvrnn_run.py --matches 1886347 --teams both --epochs 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config                                          # noqa: E402

REPO = ROOT                                              # repo root = cwd for subprocesses
DATA = config.SKILLCORNER_DATA_DIR
ART = config.ARTIFACTS_DIR
RES = config.RESULTS_DIR / "te_json"
LOG = config.RESULTS_DIR / "run.log"


def log(msg: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list[str]) -> None:
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        log(f"FAILED ({proc.returncode}): {' '.join(cmd)}")
        log((proc.stdout or "")[-2000:])
        log((proc.stderr or "")[-2000:])
        raise SystemExit(1)
    tail = [l for l in (proc.stdout or "").splitlines() if l.strip()][-2:]
    for l in tail:
        log("    " + l[:180])
    log(f"    ({time.time() - t0:.0f}s)")


def main() -> int:
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default="all")
    ap.add_argument("--teams", default="home", choices=["home", "away", "both"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--players", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--pca-dims", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--k", nargs="+", type=int, default=[3, 5, 8])
    ap.add_argument("--n-clusters", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--n-surrogates", type=int, default=200)
    ap.add_argument("--skip-te", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-dir", default=None,
                    help="SkillCorner opendata checkout root (default: "
                         "config.SKILLCORNER_DATA_DIR)")
    args = ap.parse_args()
    if args.data_dir:
        DATA = Path(args.data_dir)

    index = json.loads((DATA / "matches.json").read_text(encoding="utf-8"))
    if args.matches != "all":
        wanted = {int(x) for x in args.matches.split(",")}
        index = [m for m in index if int(m["id"]) in wanted]

    sides = ["home", "away"] if args.teams == "both" else [args.teams]
    for m in index:
        mid = int(m["id"])
        for side in sides:
            team = int(m[f"{side}_team"]["id"])
            tag = f"{mid}_{team}"
            adir = ART / tag
            npz = adir / "tracking.npz"
            model = adir / "model" / "best_model.pt"
            latents = adir / "latents.npz"
            te_out = RES / f"{tag}_te.json"

            log(f"=== {mid} {side} team={team} ===")
            if not npz.exists():
                run([sys.executable, "-m", "data_loading", "--data-dir", str(DATA),
                     "--match", str(mid), "--team", str(team), "--out", str(npz)])
            else:
                log("    npz exists, skip export")

            if not model.exists() and not args.skip_train:
                run([sys.executable, "-m", "gvrnn.train", "--npz", str(npz),
                     "--out-dir", str(adir / "model"), "--device", args.device,
                     "--epochs", str(args.epochs)])
            else:
                log("    model exists, skip train")

            if not latents.exists() and model.exists():
                run([sys.executable, "-m", "gvrnn.extract", "--npz", str(npz),
                     "--model", str(model), "--out", str(latents),
                 "--device", args.device])
            else:
                log("    latents exist, skip extract")

            if args.skip_te:
                continue
            if te_out.exists():
                log("    TE json exists, skip")
                continue
            run([sys.executable, "-m", "run_player_te", "--latents", str(latents),
                 "--players", args.players,
                 "--pca-dims", *map(str, args.pca_dims),
                 "--k", *map(str, args.k),
                 "--n-clusters", *map(str, args.n_clusters),
                 "--stride", str(args.stride),
                 "--n-surrogates", str(args.n_surrogates),
                 "--out", str(te_out)])

    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
