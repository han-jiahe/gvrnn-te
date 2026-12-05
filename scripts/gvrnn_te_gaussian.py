"""Gaussian-only player->player TE, byte-compatible with run_player_te.

The repository's `run_player_te` always evaluates all three estimators
(Gaussian / KSG / discrete); KSG costs ~124 ms per estimate, so the full grid
is ~3.7 h per match.  This script reproduces the **Gaussian branch exactly**
(same PCA fit, same standardisation, same block-shuffle surrogates, same
effective_te), writing the same JSON schema (plus the BH-FDR annotation that
run_player_te also emits) so `gvrnn_analyze.py` and `gvrnn_report.py` work
unchanged.

    python scripts/gvrnn_te_gaussian.py --latents ... --players 0,...,9 \\
        --pca-dims 1 2 --stride 10 --n-surrogates 200 --out ...json

Ported from the 20-match A-League experiment delivery package (2026-11);
originally bundled as a separate repo_gvrnn/ clone, here it runs against the
repository itself.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                          # repo root (config, mte, ...)

import config                                        # noqa: E402
from mte import (conditional_gaussian_mte, effective_te, gaussian_mte_pvalue,
                 pca_fit, pca_transform, standardize, surrogate_mte)
from mte.significance import bh_fdr_adjusted          # noqa: E402
from run_player_te import _triples, frame_numbers, mask_and_stride  # noqa: E402


def run_pair_gaussian(A_ch, B_ch, cfg, pm, opts):
    """The gaussian branch of run_player_te._run_pair, verbatim."""
    out = {}
    for d in opts["pca_dims"]:
        pcaA = pca_fit(A_ch, d)
        pcaB = pca_fit(B_ch, d)
        tA = standardize(pca_transform(pcaA, A_ch))
        tB = standardize(pca_transform(pcaB, B_ch))
        trA = (pcaA, tA[1], tA[2])
        trB = (pcaB, tB[1], tB[2])

        def prep(A_, B_, _trA=trA, _trB=trB):
            return (standardize(pca_transform(_trA[0], A_), _trA[1], _trA[2])[0],
                    standardize(pca_transform(_trB[0], B_), _trB[1], _trB[2])[0])

        def gauss_fn(A_, B_, *_, _prep=prep):
            A_t, B_t = _prep(A_, B_)
            X, Y, Z = _triples(A_t, B_t, pm)
            return conditional_gaussian_mte(X, Y, Z, ridge=cfg.gaussian_ridge)

        raw = gauss_fn(A_ch, B_ch)
        surr = surrogate_mte(gauss_fn, A_ch, B_ch, [],
                             block_len=opts["block_len"],
                             n_surrogates=opts["n_surrogates"],
                             seed=opts["seed"])
        eff, p = effective_te(raw, surr)
        n = int(pm.sum())
        out[f"pca={d}"] = {
            "raw": float(raw), "eff": float(eff), "p": float(p),
            "chi2_p": float(gaussian_mte_pvalue(raw, n, d, d)),
            "surrogates": np.asarray(surr, dtype=float).tolist(),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", required=True)
    ap.add_argument("--players", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--pca-dims", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--n-surrogates", type=int, default=200)
    ap.add_argument("--block-len", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mask-gaps", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    latent = dict(np.load(config.abs_path(args.latents), allow_pickle=False))
    z = np.asarray(latent["z_post"], dtype=np.float32)
    periods = np.asarray(latent["periods"], dtype=int)
    T, K, L = z.shape
    players = [int(x) for x in args.players.split(",")]
    frame = frame_numbers(latent)
    ft = np.asarray(latent["frame_times"], dtype=float)

    z, periods, ft, frame, pm = mask_and_stride(
        z, periods, ft, frame, frame_range=None,
        stride=args.stride, mask_gaps=args.mask_gaps)
    n = int(pm.sum())

    cfg = config.DEFAULT_TE_CONFIG
    opts = dict(pca_dims=args.pca_dims, block_len=args.block_len,
                n_surrogates=args.n_surrogates, seed=args.seed)

    results, matrices = {}, {}
    Np = len(players)
    channels = [z[:, i] for i in players]
    t0 = time.time()
    for ai, A in enumerate(players):
        for bi, B in enumerate(players):
            if A == B:
                continue
            res = run_pair_gaussian(channels[ai], channels[bi], cfg, pm, opts)
            results[f"{A}->{B}"] = {"gaussian": res}
            for pkey, vals in res.items():
                matrices.setdefault("gaussian", {}).setdefault(pkey, {})
                for field in ("raw", "eff", "p"):
                    mat = matrices["gaussian"][pkey].setdefault(
                        field, [[None] * Np for _ in range(Np)])
                    mat[ai][bi] = vals[field]
            print(f"[gaussian-te] {A}->{B} done "
                  f"({time.time() - t0:.0f}s)", flush=True)

    # BH-FDR (q=alpha) over the whole (pair x param) family (PROTOCOL.md
    # sec. 8) - same annotation as run_player_te.
    p_records = []
    for pair_key, methods in results.items():
        for method, params in methods.items():
            for pkey, vals in params.items():
                p_records.append((pair_key, method, pkey, vals["p"]))
    if p_records:
        adj, sig = bh_fdr_adjusted([r[3] for r in p_records], cfg.alpha)
        for (pair_key, method, pkey, _), p_bh, bh_sig in zip(
                p_records, adj, sig):
            results[pair_key][method][pkey]["p_bh"] = float(p_bh)
            results[pair_key][method][pkey]["bh_sig"] = bool(bh_sig)
        print(f"[gaussian-te] BH-FDR q={cfg.alpha}: "
              f"{int(sig.sum())}/{len(p_records)} estimates significant",
              flush=True)

    out = {
        "config": {"pca_dims": args.pca_dims, "stride": args.stride,
                   "n_surrogates": args.n_surrogates,
                   "block_len": args.block_len, "seed": args.seed,
                   "mask_gaps": args.mask_gaps,
                   "gaussian_ridge": cfg.gaussian_ridge, "base": cfg.base,
                   "estimators": ["gaussian"],
                   "bh_fdr": {"q": cfg.alpha, "family": "pair x param"}},
        "input": {"latents": args.latents, "players": players,
                  "T_frames": T, "latent_dim": L,
                  "n_transitions": n, "stride": args.stride},
        "results": results, "skipped": [], "matrices": matrices,
    }
    p = config.abs_path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out), encoding="utf-8")
    print(f"[gaussian-te] wrote {p} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
