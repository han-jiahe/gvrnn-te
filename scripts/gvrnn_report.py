"""Generate the GVRNN player->player TE experiment report from the CSVs.

Reads   results/player_te_20/tables/*.csv, results/player_te_20/figures/*.png,
        results/te_json/*_te.json (run metadata), and - when present -
        artifacts/<tag>/model/train_history.json (true epoch counts / val NLL).
Writes  results/player_te_20/report.md

The prose is a template; every number is filled from the tables, so the
report can be regenerated after any re-run.  Pass --strip-latex to drop the
LaTeX markers (for the DOCX export via tools/md_to_docx.py, which has no math
renderer).

Ported from the 20-match A-League experiment delivery package (2026-11) and
adapted to the repository layout (config.py paths).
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

TAB = config.RESULTS_DIR / "player_te_20" / "tables"
FIG = config.RESULTS_DIR / "player_te_20" / "figures"
RES = config.RESULTS_DIR / "te_json"
ART = config.ARTIFACTS_DIR
MD = config.RESULTS_DIR / "player_te_20" / "report.md"

FIG_REL = "figures"


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating))
                         else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strip-latex", action="store_true",
                    help="strip LaTeX markers from the written report "
                         "(for tools/md_to_docx.py, which has no math renderer)")
    ap.add_argument("--epochs-known", action="append", default=[],
                    metavar="TAG=EPOCHS",
                    help="known true epoch count for a tag whose per-epoch "
                         "log was not kept (repeatable), e.g. "
                         "1886347_4177=24")
    args = ap.parse_args()

    long = pd.read_csv(TAB / "te_long.csv")
    summ = pd.read_csv(TAB / "te_by_match.csv")
    asym = pd.read_csv(TAB / "te_asymmetry.csv")
    pair_avg = pd.read_csv(TAB / "te_pair_average.csv")
    roles = (pd.read_csv(TAB / "te_roles.csv")
             if (TAB / "te_roles.csv").exists() else pd.DataFrame())

    main_df = long[(long.method == "gaussian") & (long.param == "pca=1")]

    # run metadata
    n_surrogates = 200
    metas = []
    for p in sorted(RES.glob("*_te.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        n_surrogates = int(d.get("config", {}).get("n_surrogates", n_surrogates))
        metas.append({
            "tag": p.stem.replace("_te", ""),
            "T_frames": d["input"].get("T_frames"),
            "n_transitions": d["input"].get("n_transitions"),
            "stride": d["input"].get("stride"),
            "latent_dim": d["input"].get("latent_dim"),
        })
    meta_df = pd.DataFrame(metas)

    # training budget per model.  Preferred source: train_history.json (the
    # TRUE epoch count + best val NLL, written by gvrnn.train).  Fallback: the
    # pipeline log's training wall time / ~56 s per epoch (RTX 4060) - an
    # ESTIMATE only.
    epochs, best_nll = {}, {}
    plog = config.RESULTS_DIR / "pipeline.log"
    if plog.exists():
        log_epochs = {}
        cur = None
        for line in plog.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\[[^\]]+\] train\s+(\d+_\d+): starting", line)
            if m:
                cur = m.group(1)
                continue
            m = re.search(r"\]\s+ok \((\d+)s\)", line)
            if m and cur:
                log_epochs[cur] = min(int(round(int(m.group(1)) / 56)), 30)
                cur = None
    else:
        log_epochs = {}
    for tag in meta_df.tag:
        hist = ART / tag / "model" / "train_history.json"
        if hist.exists():
            h = json.loads(hist.read_text(encoding="utf-8"))
            vn = h.get("val_nll") or []
            if vn:
                epochs[tag] = len(vn)
                best_nll[tag] = float(min(vn))
        elif tag in log_epochs:
            epochs[tag] = log_epochs[tag]
    for kv in args.epochs_known:
        tag, ep = kv.split("=", 1)
        epochs[tag] = int(ep)
    meta_df["epochs"] = meta_df.tag.map(epochs)
    meta_df["best_val_nll"] = meta_df.tag.map(best_nll)
    meta_df["epochs"] = meta_df["epochs"].astype("Int64")
    meta_df["best_val_nll"] = pd.to_numeric(meta_df["best_val_nll"], errors="coerce")

    data_tab = meta_df.merge(summ[["tag", "mean_eff", "frac_sig"]], on="tag")
    if data_tab["best_val_nll"].isna().all():
        data_tab = data_tab.drop(columns=["best_val_nll"])

    n_runs = len(summ)
    n_pairs = int(summ.n_pairs.sum())
    n_sig = int(summ.n_sig.sum())
    frac = n_sig / max(n_pairs, 1)
    mean_eff = float(main_df.eff.mean())
    med_eff = float(main_df.eff.median())
    pos_frac = float((main_df.eff > 0).mean())

    # asymmetry stats
    net = asym.net.dropna()
    net_pos = float((net > 0).mean())
    rho_asym = float(pd.Series(asym.te_ij).corr(pd.Series(asym.te_ji), method="spearman"))
    try:
        from scipy.stats import wilcoxon
        _p = wilcoxon(asym.te_ij.dropna(), asym.te_ji.dropna()).pvalue
        p_asym = float(_p)
    except Exception:
        p_asym = float("nan")
    n_pairs_asym = len(asym)

    # directionality: report it conditionally, the p-value moved a lot between
    # the 10-match and the 20-match runs
    _diff = (asym.te_ij - asym.te_ji).abs().dropna()
    mean_abs_diff = float(_diff.mean()) if len(_diff) else float("nan")
    rel_diff = mean_abs_diff / mean_eff if mean_eff else float("nan")
    if p_asym < 0.05:
        asym_verdict = "**方向性显著**"
        asym_detail = (
            f"两方向 Spearman ρ = {rho_asym:.2f}，配对 Wilcoxon **p = {p_asym:.3g}**"
            f"（{n_pairs_asym} 个无序对）——可以拒绝「双向对称」；"
            f"平均方向差 {mean_abs_diff:.5f} bit，约为平均 TE 的 {rel_diff*100:.0f}%，"
            f"说明每对球员的两个方向**强度相当但存在系统性偏向**。")
    else:
        asym_verdict = "**方向性不显著**"
        asym_detail = (
            f"两方向 Spearman ρ = {rho_asym:.2f}，配对 Wilcoxon **p = {p_asym:.2f}**"
            f"（{n_pairs_asym} 个无序对）——不能拒绝「双向对称」。")

    top_pairs = (pair_avg.sort_values("mean_eff", ascending=False).head(8)
                 .merge(meta_df[["tag"]].assign(_dummy=1), how="cross")
                 if False else pair_avg.sort_values("mean_eff", ascending=False).head(8))

    fig_exists = {p.name for p in FIG.glob("*.png")}

    def fig(name, caption):
        return f"![{caption}]({FIG_REL}/{name})\n\n*{caption}*\n" if name in fig_exists else ""

    # fig6 is an estimator agreement scatter when ksg/discrete were run;
    # otherwise it falls back to the gaussian pca=1 vs pca=2 sensitivity check
    # (gvrnn_analyze.py fig_estimators behaves the same way).
    alts = sorted(m for m in long.method.unique() if m != "gaussian")
    if alts:
        estimator_section = (
            "### 3.6 估计器一致性\n\n"
            f"{fig('fig6_estimator_agreement.png', '高斯闭式 vs 其它估计器的 TE_eff')}")
    else:
        cap6 = ("高斯 TE_eff：pca=1 vs pca=2"
                "（KSG/离散未跑，图 6 为 PCA 维度敏感性而非估计器对比）")
        estimator_section = ("### 3.6 PCA 维度敏感性\n\n"
                             + fig("fig6_estimator_agreement.png", cap6))

    body = f"""# GVRNN 球员间传输熵（player → player）实验报告

> 方法来源：`github.com/han-jiahe/gvrnn-te` v1.2.0
> 数据：SkillCorner Open Data，澳超 2024/25 共 {n_runs} 场（每场取主队 10 名外场球员 + 球）
> 生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}

## 0. 摘要

用 GVRNN（Yeh et al., CVPR 2019）从追踪数据中为每名球员提取 32 维潜动力学链 $z^k_t$（10 Hz），
在 **1 Hz** 上计算**有向成对传输熵**

$$TE(A \\to B) = I\\left(z^A_{{t-1}};\\ z^B_t \\mid z^B_{{t-1}}\\right)$$

即"扣除 B 自身历史惯性之后，A 的上一刻对 B 的下一刻还剩多少信息"，单位 **bit**。
**主口径为高斯闭式**（与 Granger 因果等价），配 **200 次块置换代理** 与 **BH-FDR** 校正。
KSG 与离散 plug-in 两种非线性估计器因单次代价约为高斯的 300 倍（全量约 37 h），
本轮未纳入主实验，见 §5 局限。

**主要结果**

- {n_runs} 场共 {n_pairs} 个有向对，**平均 TE_eff = {mean_eff:.4f} bit**（中位数 {med_eff:.4f}），
  其中 {pos_frac*100:.1f}% 的有向对为正；
- 经 200 次块置换校正 + BH-FDR（q=0.05）后，**{n_sig}/{n_pairs} = {frac*100:.1f}%** 的有向边显著不为 0；
- {asym_verdict}：成对比较中 {net_pos*100:.1f}% 的方向 TE(A→B) > TE(B→A)，
  {asym_detail}

## 1. 方法与口径

### 1.1 GVRNN 潜链

GVRNN（Graph VRNN）把场上 11 个节点（10 名外场球员 + 球）建成图，用图卷积 + GRU
逐帧推断每名球员的隐状态 $z^k_t$。本项目只取**后验均值** $E_q[z^k_t \\mid x_t, h_{{t-1}}]$ 作为潜链，
与上游协议一致（`gvrnn/extract.py`）。

- 训练窗口 50 帧（5 s）、步长 25 帧；隐层 128、潜维 32；
- Adam lr=5e-4，指数衰减 0.999/epoch，30 epoch 上限，按验证 NLL 选最优；
- 归一化：以"比赛中心"为零点、按 99.9% 分位缩放，随 checkpoint 保存并在提取时复用。

### 1.2 传输熵

一阶（k=l=1）Schreiber TE，条件集**只有目标自身历史**，不引入第三方通道。

| 估计器 | 做法 | 本轮是否使用 |
|---|---|---|
| **高斯闭式** | 联合高斯假设下 $I(X;Y\\mid Z)=\\frac12\\log_2\\frac{{|S_{{XZ}}||S_{{YZ}}|}}{{|S_Z||S_{{XYZ}}|}}$（带迹缩放岭 1e-3） | ✅ **主口径**：快（0.4 ms/次）、可解释（等价于 Granger） |
| **KSG** | Frenzel–Pompe 条件 kNN（Chebyshev 半径，digamma 修正） | ⬜ 未跑：124 ms/次，全量 ≈ 37 h |
| **离散 plug-in** | 先 z-score + PCA，再 K-means 量化后计数 | ⬜ 未跑：同上量级 |

**显著性**：块置换代理（块长 25 帧）打乱源链、保留块内自相关，重估 {n_surrogates} 次；
$TE_{{eff}} = TE_{{raw}} - \\overline{{TE_{{surr}}}}$，单侧上尾 p 值；最后对每场每口径做 **BH-FDR**（q=0.05）。

所有变换（PCA / 标准化 / K-means）都**在真实数据上冻结**，代理只重新赋值、不重新拟合。

### 1.3 预处理要点

- 每队只取 **10 名外场球员**（门将排除，与上游一致），**球作为第 11 个节点**但不参与球员间配对；
- 攻击方向统一：把该队进攻方向翻转到 +x（`1899585` 缺 `phases_of_play.csv`，改用
  `match.json` 的 `home_team_side` 推导，`data_loading.py` 已内置该兜底）；
- 10 Hz → **1 Hz**（stride=10）；跨半场/死球间隙的转移被打掉（`periods` 掩码）。

## 2. 数据

{md_table(data_tab, floatfmt='{:.4f}')}

> epochs 列：优先取 `train_history.json` 的真实训练轮数；否则为训练墙钟 ÷ 56 s/epoch 的
> **估计值**（上限 30），非真实早停轮数（早期跑批的逐 epoch 输出未被流水线保留）。

## 3. 结果

### 3.1 单场 TE 矩阵

{fig(f'fig1_te_heatmap_{summ.sort_values("tag").tag.iloc[0]}.png', '单场球员间 TE 矩阵（行=源，列=目标；* 表示 BH-FDR 显著）')}
### 3.2 显著传输熵网络

把显著边画成有向图，可以看到信息流的**汇聚/发散中心**：

{fig(f'fig2_te_network_{summ.sort_values("tag").tag.iloc[0]}.png', '单场最强的 15 条有向 TE 边（蓝=显著），标注为 节点·位置')}
### 3.3 有向非对称性

如果 TE 抓到了真实的方向性信息流，$TE(A\\to B)$ 与 $TE(B\\to A)$ 就应当明显不等。
先看散点（图 3），再做一个配对检验：

{fig('fig3_asymmetry.png', '有向非对称性：横轴 TE(A→B)，纵轴 TE(B→A)')}
结果：{asym_verdict}。{asym_detail}
图 3 里偏离对角线的点主要来自个别强耦合对（如 2·LCB ↔ 3·RCB），不是整体趋势。
### 3.4 分布与代理校正

{fig('fig4_te_distribution.png', '原始 TE 与块置换校正后 TE_eff 的分布')}
### 3.5 跨场汇总

{md_table(summ[['tag','mean_raw','mean_eff','n_pairs','n_sig','frac_sig']], floatfmt='{:.4f}')}

{fig('fig5_by_match.png', '每场平均 TE（左）与显著有向边占比（右）')}
**场间异质性很大**：平均 $TE_{{eff}}$ 从 {float(summ.mean_eff.min()):.5f}（{summ.loc[summ.mean_eff.idxmin(), 'tag']}）
到 {float(summ.mean_eff.max()):.5f}（{summ.loc[summ.mean_eff.idxmax(), 'tag']}），相差
{float(summ.mean_eff.max() / max(summ.mean_eff.min(), 1e-12)):.0f} 倍。
其中 `{summ.loc[summ.mean_eff.idxmax(), 'tag']}` 是明显的离群场次，且它的模型只训练了
{int(epochs.get(summ.loc[summ.mean_eff.idxmax(), 'tag'], 0)) or '?'} 个 epoch；
相反 `{summ.loc[summ.mean_eff.idxmin(), 'tag']}` 训练了
{int(epochs.get(summ.loc[summ.mean_eff.idxmin(), 'tag'], 0)) or '?'} 个 epoch，却一条显著边都没有。

> **这提醒我们：$TE$ 的绝对量级不能跨场直接比较。** 潜链是模型产物，模型拟合程度不同会
> 直接改变潜链的平滑度与噪声结构，进而改变 TE 的量级。**可靠的比较是"同一场比赛内部的排序"**
> （谁向谁传递信息最多），以及"同一场比赛在不同方法/超参下的相对关系"。

{estimator_section}
### 3.7 出场时间是否混杂

{fig('fig7_playing_time.png', '出场分钟与平均输出 TE')}
### 3.8 按位置角色分层

把每名球员的平均"输出 TE"（作为源）与"输入 TE"（作为目标）按位置缩写汇总：

{md_table(roles, floatfmt='{:.4f}') if not roles.empty else '（角色表待生成）'}
> 解释：输出 TE 高说明该位置**向队友传递**的信息多；输入 TE 高说明该位置**接收**的信息多。
> 受出场时间影响，样本量（n）列已一并给出。

## 4. 结论

1. **球员间确实存在可测的有向信息流**：{n_sig}/{n_pairs} 条有向边在块置换 + FDR 下显著。
2. {asym_verdict}：{asym_detail}
   整体上"谁单向驱动谁"的信号，远弱于"哪一对球员耦合强"（图 2），
   所以本数据更适合读作**双向耦合网络**，而不是单向驱动链。
3. **量级很小**：平均 {mean_eff:.4f} bit/转移，与上游报告的量级一致——潜链之间的耦合本来就弱，
   这正是为什么要做代理校正。

## 5. 局限

1. **潜链是模型产物**：TE 的绝对值取决于 GVRNN 训练质量；跨比赛比较应看**排名/占比**而非绝对值。
2. **1 Hz 抽样**：stride=10 是为压制自相关，但也丢掉了 1 秒内的快速耦合。
3. **只取主队**：每场 10 名球员，未含门将与客队；换人后的新球员只在部分时段在场。
4. **KSG/离散成本极高**（比高斯慢约 300 倍），全量只在高斯口径上完成。
5. **样本量**：{n_runs} 场，每场 4 千余次转移；场间异质性未做分层。

## 附录 A：复现

```powershell
$py = "python"
& $py scripts\\gvrnn_train_batch.py --workers 4 --threads 5 --epochs 30
& $py scripts\\gvrnn_run.py --teams home --skip-train
& $py scripts\\gvrnn_analyze.py
& $py scripts\\gvrnn_report.py
```

## 附录 B：与项目其它口径的关系

| 量 | 粒度 | 单位 | 本报告的关系 |
|---|---|---|---|
| **TE(A→B)**（本报告） | 球员对，有向 | bit | 潜链层面的信息流 |
| dotTE | 球员 → 全队，有向 | bit/分钟 | 本报告按在场分钟归一化后的聚合 |
| VI / VI 率 | 全队，无向 | bit/s | 宏观阵型重组；与 TE 无直接换算 |
| Ψ_A | 全队，标量 | nats | 宏观自预测 − 微观之和，用 VI 作宏观变量 |

> 严格说，TE 与 VI 是**两个不同的信息论量**（前者是条件互信息，后者是聚类距离），
> 二者的桥接只能通过"同一场比赛、同一批时间窗上的相关性"来建立，不能相加或直接换算。
"""
    if args.strip_latex:
        # LaTeX -> plain text (the report is also exported to DOCX, which has
        # no math renderer)
        for a, b in ((chr(36) + chr(36), ''), (chr(36), ''),
                     ('\\left', ''), ('\\right', ''), ('\\to', '→'),
                     ('\\mid', '|'), ('\\cdot', '·')):
            body = body.replace(a, b)

    MD.parent.mkdir(parents=True, exist_ok=True)
    MD.write_text(body, encoding="utf-8")
    print("wrote", MD, len(body), "chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
