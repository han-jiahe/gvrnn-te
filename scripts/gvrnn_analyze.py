"""Analyse the gvrnn-te player->player TE results and draw the figures.

Inputs   results/te_json/*_te.json                  (run_player_te output)
         <data-dir>/matches/<id>/<id>_match.json    (shirt number + role;
         config.SKILLCORNER_DATA_DIR, override with --data-dir)
         artifacts/<tag>/tracking.meta.json         (player ids / playing frames)
Outputs  results/player_te_20/tables/*.csv
         results/player_te_20/figures/*.png

The canonical parameter set used for the headline figures is
gaussian / pca=1 / stride=10 (the repository's order-1 closed-form TE);
every other method x parameter combination is kept in the long table so the
estimator-agreement section can use it.  BH-FDR is applied per
match x method x param over the 90 off-diagonal pairs (q=0.05).

Ported from the 20-match A-League experiment delivery package (2026-11) and
adapted to the repository layout (config.py paths).

    python scripts/gvrnn_analyze.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config                                          # noqa: E402

RES = config.RESULTS_DIR / "te_json"
ART = config.ARTIFACTS_DIR
TAB = config.RESULTS_DIR / "player_te_20" / "tables"
FIG = config.RESULTS_DIR / "player_te_20" / "figures"
RAW = config.SKILLCORNER_DATA_DIR / "matches"

MAIN_METHOD = "gaussian"
MAIN_PARAM = "pca=1"


# --------------------------------------------------------------------- utils
def bh_fdr(p: np.ndarray, q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg adjusted p-values and the reject mask."""
    p = np.asarray(p, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out, out <= q


def player_table(match_id: str, team_id: int, player_ids: list[int]) -> pd.DataFrame:
    meta = json.loads((RAW / match_id / f"{match_id}_match.json").read_text(encoding="utf-8"))
    by_id = {int(p["id"]): p for p in meta["players"]}
    rows = []
    for node, pid in enumerate(player_ids):
        p = by_id.get(int(pid), {})
        role = p.get("player_role", {}) or {}
        rows.append({
            "node": node,
            "player_id": int(pid),
            "number": p.get("number"),
            "role": role.get("acronym") or role.get("name") or "?",
            "position_group": role.get("position_group") or "?",
            "minutes": ((p.get("playing_time") or {}).get("total") or {}).get("minutes_played"),
        })
    return pd.DataFrame(rows)


def load_one(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    tag = path.stem.replace("_te", "")
    match_id, team_id = tag.split("_")
    # player ids: prefer latents.npz (the TE input), fall back to the
    # export sidecar tracking.meta.json (latents are not always shipped).
    players = None
    lat = ART / tag / "latents.npz"
    if lat.exists():
        with np.load(lat, allow_pickle=False) as lz:
            players = [int(x) for x in lz["player_ids"]]
    if players is None:
        meta = ART / tag / "tracking.meta.json"
        if meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            players = [int(p["id"]) for p in m.get("players", [])]
    if players is None:
        n = len(d["input"].get("players", []))
        players = list(range(n))
    return {"path": path, "tag": tag, "match_id": match_id,
            "team_id": int(team_id), "data": d, "player_ids": players}


# ------------------------------------------------------------------- tables
def build_long(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        mats = r["data"].get("matrices", {})
        n = len(r["player_ids"])
        for method, params in mats.items():
            for pkey, fields in params.items():
                pmat = np.array(fields["p"], dtype=float)
                pvals = pmat[~np.isnan(pmat)]
                if pvals.size == 0:
                    continue
                padj, rej = bh_fdr(pvals)
                padj_mat = np.full_like(pmat, np.nan)
                padj_mat[~np.isnan(pmat)] = padj
                for i in range(n):
                    for j in range(n):
                        if i == j:
                            continue
                        rows.append({
                            "match_id": r["match_id"], "team_id": r["team_id"],
                            "tag": r["tag"], "method": method, "param": pkey,
                            "src": i, "dst": j,
                            "raw": fields["raw"][i][j],
                            "eff": fields["eff"][i][j],
                            "p": pmat[i, j],
                            "p_bh": padj_mat[i, j],
                            "sig": bool(fields["p"][i][j] is not None
                                        and padj_mat[i, j] <= 0.05),
                        })
    return pd.DataFrame(rows)


def by_match(df: pd.DataFrame) -> pd.DataFrame:
    main = df[(df.method == MAIN_METHOD) & (df.param == MAIN_PARAM)]
    g = main.groupby(["match_id", "team_id", "tag"])
    out = g.agg(mean_raw=("raw", "mean"), mean_eff=("eff", "mean"),
                med_eff=("eff", "median"), n_pairs=("eff", "size"),
                n_sig=("sig", "sum")).reset_index()
    out["frac_sig"] = out.n_sig / out.n_pairs
    return out


def asymmetry(df: pd.DataFrame) -> pd.DataFrame:
    main = df[(df.method == MAIN_METHOD) & (df.param == MAIN_PARAM)]
    a = main.set_index(["tag", "src", "dst"])["eff"]
    rows = []
    for (tag, i, j), v in a.items():
        if i >= j:
            continue
        rev = a.get((tag, j, i), np.nan)
        rows.append({"tag": tag, "i": i, "j": j, "te_ij": v, "te_ji": rev,
                     "net": v - rev})
    return pd.DataFrame(rows)


def role_tables(df: pd.DataFrame, runs: list[dict]) -> pd.DataFrame:
    """Mean outgoing / incoming TE by position role, averaged over matches."""
    main = df[(df.method == MAIN_METHOD) & (df.param == MAIN_PARAM)]
    rows = []
    for r in runs:
        try:
            pt = player_table(r["match_id"], r["team_id"], r["player_ids"])
        except Exception:
            continue
        role = dict(zip(pt.node, pt.role))
        sub = main[main.tag == r["tag"]]
        out = sub.groupby("src").eff.mean()
        inc = sub.groupby("dst").eff.mean()
        for node in out.index:
            rows.append({"tag": r["tag"], "node": int(node),
                         "role": role.get(int(node), "?"),
                         "te_out": float(out[node]),
                         "te_in": float(inc.get(node, np.nan))})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    agg = (d.groupby("role")
           .agg(n=("tag", "size"), te_out=("te_out", "mean"),
                te_in=("te_in", "mean"))
           .reset_index()
           .sort_values("te_out", ascending=False))
    return agg


# ------------------------------------------------------------------ figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    return plt


def fig_heatmap(df, runs, ax=None):
    plt = _style()
    run = runs[0]
    tag = run["tag"]
    main = df[(df.tag == tag) & (df.method == MAIN_METHOD) & (df.param == MAIN_PARAM)]
    n = len(run["player_ids"])
    mat = np.full((n, n), np.nan)
    sig = np.zeros((n, n), dtype=bool)
    for _, row in main.iterrows():
        mat[row.src, row.dst] = row.eff
        sig[row.src, row.dst] = row.sig
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    vmax = np.nanmax(np.abs(mat)) or 1.0
    im = ax.imshow(mat, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([str(i) for i in range(n)])
    ax.set_yticklabels([str(i) for i in range(n)])
    ax.set_xlabel("目标球员（接收方）"); ax.set_ylabel("源球员（发送方）")
    for i in range(n):
        for j in range(n):
            if i == j or np.isnan(mat[i, j]):
                continue
            txt = f"{mat[i, j] * 1000:.2f}"
            ax.text(j, i, txt + ("*" if sig[i, j] else ""), ha="center",
                    va="center", fontsize=6,
                    color="white" if abs(mat[i, j]) > vmax * 0.6 else "black")
    fig.colorbar(im, ax=ax, label="TE_eff (×10^-3 bit)")
    ax.set_title(f"{tag}：球员间传输熵（高斯闭式, pca=1, 1 Hz；单位 10^-3 bit）\n"
                 f"* = BH-FDR q<0.05（{int(sig.sum())}/{n*(n-1)} 条）")
    fig.tight_layout()
    fig.savefig(FIG / f"fig1_te_heatmap_{tag}.png")
    plt.close(fig)


def fig_network(df, runs):
    """Top-15 directed edges as a labelled bar chart.

    A spatial graph layout was tried first: a team's *mean* position over a
    whole match collapses towards the centre circle (the side attacks and
    defends in both halves), so the players overlap in the middle of the pitch
    and the picture says nothing.  Ranking the edges and labelling each with
    the player's role acronym is far more readable.
    """
    plt = _style()
    run = runs[0]
    tag = run["tag"]
    main = df[(df.tag == tag) & (df.method == MAIN_METHOD) & (df.param == MAIN_PARAM)]

    try:
        pt = player_table(run["match_id"], run["team_id"], run["player_ids"])
        role = dict(zip(pt.node, pt.role))
        num = dict(zip(pt.node, pt.number))
    except Exception:
        role, num = {}, {}

    def label(k):
        r = role.get(k)
        n = num.get(k)
        return f"{k}·{r}" if r else str(k)

    top = main.sort_values("eff", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ypos = np.arange(len(top))
    colors = ["#2a7ab9" if s else "#b0b0b0" for s in top.sig]
    ax.barh(ypos, top.eff * 1000, color=colors)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{label(r.src)} → {label(r.dst)}" for _, r in top.iterrows()],
                       fontsize=8)
    ax.set_xlabel("TE_eff (×10^-3 bit)")
    ax.set_title(f"{tag}：最强的 15 条有向 TE 边（蓝=BH-FDR 显著）\n"
                 f"全部 90 条中 {int(main.sig.sum())} 条显著；标注为 节点·位置")
    fig.tight_layout()
    fig.savefig(FIG / f"fig2_te_network_{tag}.png")
    plt.close(fig)


def fig_asym(asym: pd.DataFrame):
    plt = _style()
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    lim = np.nanmax(np.abs(np.r_[asym.te_ij, asym.te_ji])) * 1.05 or 0.01
    ax.plot([-lim, lim], [-lim, lim], ls="--", lw=0.8, color="grey")
    ax.scatter(asym.te_ij, asym.te_ji, s=14, alpha=0.6,
               c=pd.factorize(asym.tag)[0], cmap="tab10")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("TE(A → B)  (bit)")
    ax.set_ylabel("TE(B → A)  (bit)")
    ax.set_title("有向非对称性：点偏离对角线即两个方向的信息流不等")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_asymmetry.png")
    plt.close(fig)


def fig_dist(df: pd.DataFrame):
    plt = _style()
    main = df[(df.method == MAIN_METHOD) & (df.param == MAIN_PARAM)]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
    axs[0].hist(main.raw, bins=50, color="#888", alpha=0.8)
    axs[0].set_title("原始 TE 估计"); axs[0].set_xlabel("TE (bit)"); axs[0].set_ylabel("对数")
    axs[1].hist(main.eff, bins=50, color="#2a7ab9", alpha=0.85)
    axs[1].axvline(0, color="k", lw=0.8)
    axs[1].set_title("块置换校正后的 TE_eff"); axs[1].set_xlabel("TE_eff (bit)")
    fig.suptitle("全部比赛 / 全部有序对的 TE 分布", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_te_distribution.png")
    plt.close(fig)


def fig_by_match(summ: pd.DataFrame):
    plt = _style()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    s = summ.sort_values("tag")
    axs[0].bar(range(len(s)), s.mean_eff, color="#2a7ab9")
    axs[0].set_xticks(range(len(s)))
    axs[0].set_xticklabels(s.tag, rotation=60, ha="right", fontsize=7)
    axs[0].set_ylabel("平均 TE_eff (bit)")
    axs[0].set_title("每场平均 TE")
    axs[1].bar(range(len(s)), s.frac_sig, color="#d1495b")
    axs[1].set_xticks(range(len(s)))
    axs[1].set_xticklabels(s.tag, rotation=60, ha="right", fontsize=7)
    axs[1].set_ylabel("显著边比例")
    axs[1].set_ylim(0, 1)
    axs[1].set_title("显著有向边占比（BH-FDR q<0.05）")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_by_match.png")
    plt.close(fig)


def fig_estimators(df: pd.DataFrame):
    """Estimator / PCA-dimension sensitivity.

    With alternative estimators present (ksg / discrete) we compare each of
    them against the Gaussian baseline; otherwise we fall back to comparing
    the 1-D and 2-D PCA projections of the same Gaussian estimator, which is
    itself a useful sensitivity check.
    """
    plt = _style()
    main = df[(df.method == MAIN_METHOD) & (df.param == MAIN_PARAM)]
    alts = sorted(m for m in df.method.unique() if m != MAIN_METHOD)

    if not alts:
        alt_df = df[(df.method == MAIN_METHOD) & (df.param == "pca=2")]
        if alt_df.empty:
            return
        m = main.merge(alt_df, on=["tag", "src", "dst"], suffixes=("_1", "_2"))
        if m.empty:
            return
        fig, ax = plt.subplots(figsize=(4.8, 4.4))
        ax.scatter(m.eff_1, m.eff_2, s=8, alpha=0.5)
        lim = max(m.eff_1.abs().max(), m.eff_2.abs().max()) * 1.05
        ax.plot([-lim, lim], [-lim, lim], ls="--", lw=0.8, color="grey")
        rho = m[["eff_1", "eff_2"]].corr(method="spearman").iloc[0, 1]
        ax.set_xlabel("TE_eff, pca=1 (bit)")
        ax.set_ylabel("TE_eff, pca=2 (bit)")
        ax.set_title(f"PCA 维度敏感性  Spearman ρ={rho:.2f}")
        fig.tight_layout()
        fig.savefig(FIG / "fig6_estimator_agreement.png")
        plt.close(fig)
        return

    fig, axs = plt.subplots(1, len(alts), figsize=(4.6 * len(alts), 4.0),
                            squeeze=False)
    for ax, alt in zip(axs[0], alts):
        sub = df[(df.method == alt) & (df.param == MAIN_PARAM)]
        if sub.empty:
            sub = df[df.method == alt]
            sub = sub[sub.param == sorted(sub.param.unique())[0]]
        m = main.merge(sub, on=["tag", "src", "dst"], suffixes=("_g", "_a"))
        if m.empty:
            continue
        ax.scatter(m.eff_g, m.eff_a, s=8, alpha=0.5)
        rho = m[["eff_g", "eff_a"]].corr(method="spearman").iloc[0, 1]
        ax.set_xlabel("高斯 TE_eff (bit)")
        ax.set_ylabel(f"{alt} TE_eff (bit)")
        ax.set_title(f"{alt}  Spearman ρ={rho:.2f}")
    fig.tight_layout()
    fig.savefig(FIG / "fig6_estimator_agreement.png")
    plt.close(fig)


def fig_playing_time(df: pd.DataFrame, runs: list[dict]):
    """Outgoing TE vs minutes played (a confound check)."""
    plt = _style()
    main = df[(df.method == MAIN_METHOD) & (df.param == MAIN_PARAM)]
    rows = []
    for r in runs:
        pt = player_table(r["match_id"], r["team_id"], r["player_ids"])
        out = main[main.tag == r["tag"]].groupby("src").eff.mean()
        for node, v in out.items():
            m = pt[pt.node == node]
            if not m.empty and pd.notna(m.minutes.iloc[0]):
                rows.append({"tag": r["tag"], "node": node,
                             "minutes": float(m.minutes.iloc[0]), "te_out": v})
    d = pd.DataFrame(rows)
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(d.minutes, d.te_out, s=18, alpha=0.6)
    rho = d[["minutes", "te_out"]].corr(method="spearman").iloc[0, 1]
    ax.set_xlabel("出场分钟"); ax.set_ylabel("平均输出 TE_eff (bit)")
    ax.set_title(f"出场时间与输出 TE（Spearman ρ={rho:.2f}）")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_playing_time.png")
    plt.close(fig)


# --------------------------------------------------------------------- main
def main() -> int:
    global RAW
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None,
                    help="SkillCorner opendata checkout root (default: "
                         "config.SKILLCORNER_DATA_DIR)")
    args = ap.parse_args()
    if args.data_dir:
        RAW = Path(args.data_dir) / "matches"

    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in RES.glob("*_te.json")
                   if re.fullmatch(r"\d+_\d+_te", p.stem))
    if not paths:
        raise SystemExit("no TE results yet - run scripts/gvrnn_run.py first")
    runs = [load_one(p) for p in paths]
    print(f"loaded {len(runs)} TE result files")

    df = build_long(runs)
    df.to_csv(TAB / "te_long.csv", index=False, encoding="utf-8-sig")
    print(f"long table: {len(df)} rows")

    summ = by_match(df)
    summ.to_csv(TAB / "te_by_match.csv", index=False, encoding="utf-8-sig")
    print(summ.to_string(index=False))

    asym = asymmetry(df)
    asym.to_csv(TAB / "te_asymmetry.csv", index=False, encoding="utf-8-sig")

    # per-pair average across matches (main parameter set)
    main_df = df[(df.method == MAIN_METHOD) & (df.param == MAIN_PARAM)]
    pair_avg = (main_df.groupby(["src", "dst"])
                .agg(mean_eff=("eff", "mean"), mean_raw=("raw", "mean"),
                     frac_sig=("sig", "mean"), n=("eff", "size"))
                .reset_index())
    pair_avg.to_csv(TAB / "te_pair_average.csv", index=False, encoding="utf-8-sig")

    roles = role_tables(df, runs)
    if not roles.empty:
        roles.to_csv(TAB / "te_roles.csv", index=False, encoding="utf-8-sig")
        print(roles.to_string(index=False))

    fig_heatmap(df, runs)
    fig_network(df, runs)
    fig_asym(asym)
    fig_dist(df)
    fig_by_match(summ)
    fig_estimators(df)
    fig_playing_time(df, runs)
    print("figures written to", FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
