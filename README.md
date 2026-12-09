<div align="center">

<h1>⚽ gvrnn-te —— 基于GVRNN映射HMM面向替补/被替补球员的信息增益研究及其与宏观动态程度的因果涌现验证</h1>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-blue" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-orange" alt="PyTorch 2.0+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT"></a>
  <a href="https://github.com/SkillCorner/opendata"><img src="https://img.shields.io/badge/Data-SkillCorner%20opendata-lightgrey" alt="Data: SkillCorner opendata"></a>
</p>

</div>

> **Version**: 1.3.0

> **Goal**: 从 SkillCorner 足球轨迹中提取 GVRNN 球员潜链，计算替补/被替补球员的
> 带权成对传输熵（记为 $\dot{TE}$ ），并桥接信息变差率 $\dot{VI}$ 因果涌现的 $\Psi_A(\dot{VI})$ 下行指标——形成「潜链 → 信息流 → 宏观涌现」的完整管线。

## 📖 Introduction

1. **潜链提取**：GVRNN（Yeh et al., CVPR 2019）逐球员潜动力学 $z_t$ （32 维 · 10 Hz），  
单模型单潜空间保证跨球员可比（`gvrnn/`、`data_loading.py`）。

2. **成对传输熵**（由左向右推演）：

| 显示概率展开形式 | 简化为1阶形式 | 条件互信息形式 | 面向源历史的成对形式 |
|---|---|---|---|
| $TE(J \to I) = \sum_{i_{n+1}, i_n^{(k)}, j_n^{(l)}} p(i_{n+1}, i_n^{(k)}, j_n^{(l)}) \log \frac{p(i_{n+1} \mid i_n^{(k)}, j_n^{(l)})}{p(i_{n+1} \mid i_n^{(k)})}$ | $TE(J \to I) = \sum_{i_{n+1}, i_n, j_n} p(i_{n+1}, i_n, j_n) \log \frac{p(i_{n+1} \mid i_n, j_n)}{p(i_{n+1} \mid i_n)}$ | $TE(J \to I) = \sum_{i_{n+1}, i_n, j_n} I(j_n;\, i_{n+1} \mid i_n) $ | $TE(A \to B) = \sum_{z^A_{t-1}, z^B_t, z^B_{t-1}} I(z^A_{t-1};\, z^B_t \mid z^B_{t-1}) = \sum_{z^A_{t-1}, z^B_t, z^B_{t-1}} p(z^A_{t-1}, z^B_t, z^B_{t-1}) \log \frac{p(z^B_t \mid z^A_{t-1}, z^B_{t-1})}{p(z^B_t \mid z^B_{t-1})}$ |

如上最右侧公式表示，在给定 $z^B_{t-1}$ 的条件下， $z^A_{t-1}$ 与 $z^B_t$ 之间的条件互信息（潜链为连续变量，公式中的求和应理解为积分，三种估计器即其数值实现）；其实现采用高斯闭式解、KSG、离散 plug-in 三种估计器，并结合 200 次块置换代理检验与 BH-FDR 校正（`mte/`、`run_player_te.py`，输出含每个估计的 `p_bh` / `bh_sig`）。**20 场正式实验结果**见 `results/player_te_20/`（平均 TE_eff = 0.0046 bit，1472/1800 = 81.8% 显著，方向性 ρ=0.67 · Wilcoxon p=0.0069）。
> 注：本项目中部分文件会把“传输熵”写成“转移熵”方便理解，含义相同

3. **带权成对传输熵**（记为 $\dot{TE}$ ，代码标识 `dotTE`）：

$$\dot{TE}(p) = \frac{1}{t_p}\sum_{q \in \mathcal{T}(p)} TE_{\mathrm{eff}}(p \to q), \qquad S = \left\lbrace\ \text{sub}\ p : \dot{TE}(p) > \dot{TE}(\text{starter}(p))\ \right\rbrace$$

其中 $\mathcal{T}(p)$ 为 p 的共同在场队友（排除自己与换人伙伴）， $t_p$ 为 p 的在场跟踪分钟，`sub` / `starter` 分别指替补与被其替换的首发（协议 §15，`run_subs_te.py`）。

4. **Ψ_A 桥接**（宏观变量为信息变差率 $\dot{VI}$ ）：

$$\Psi_A(\dot{VI}) = I\left(\dot{VI}_t;\, \dot{VI}_{t'}\right) - \sum_{i \in S} I\left(A^i_t;\, \dot{VI}_{t'}\right)$$

其中信息变差率 $\dot{VI}$ 即逐样本 Variation of Information（Pereira et al. 2021）；MI 直接取自 vi-te 产出，本仓库只做减法（`te_emergence/sub_gain.py`）。

5. **研究产出**：
   - **20 场球员间 TE**（澳超 2024/25 官方全部场次，高斯闭式主口径 + 200 块置换 +
     BH-FDR）：`results/player_te_20/`（report.md + 5 表 + 7 图，协议 §16）；
   - **m2 实验**（比赛 1886347 · Auckland 主队，单场探索性）——`dot_te.csv`、
     `dot_te_report.md`、`sub_gain_report.md`、4 张管线结果图
     （`results/subs_te/figures/`）、协议流程图（PROTOCOL.md §15）。

- 方法学协议见 [PROTOCOL.md](PROTOCOL.md)（估计器、代理检验、守卫，含 $\dot{TE}$ 与 $\Psi_A(\dot{VI})$ 的定义与 20 场正式口径 §16）
- 高斯 TE 闭式推导见 [docs/te_gaussian_explained.md](docs/te_gaussian_explained.md)
- 20 场球员间 TE 实验报告见 [results/player_te_20/report.md](results/player_te_20/report.md)
- VI 桥接成果报告由 `te_emergence/report.py` 生成（`results/vi_te_report.md`；数据为官方 opendata 的 20 场，其中 10 场已完成 vi-te 口径）


## 仓库布局

| 路径 | 内容 |
|---|---|
| `gvrnn/` | GVRNN 模型（train / extract / model） |
| `mte/` | 成对 TE 估计器栈（gaussian 闭式 / KSG / 离散 + 代理显著性 + BH-FDR） |
| `te_emergence/` | 因果涌现计算与应用层（pool / figures / diagrams / latent / report / sub_gain / sub_figures） |
| `config.py` | 全部可调参数（潜维度、stride、k、代理数等）的唯一事实源 |
| `data_loading.py` | SkillCorner 轨迹 → GVRNN npz 导出（含 `--player-ids` 定制节点集；缺 `phases_of_play.csv` 时用 `home_team_side` 兜底攻向） |
| `run_player_mte.py` | 球员间成对 TE 全量计算（`run_player_te.py` 的旧别名） |
| `run_player_te.py` | 底层 TE 运行器（窗口/掩码/冻结变换/代理；输出含 BH-FDR 的 `p_bh`/`bh_sig`） |
| `run_subs_te.py` | 替补/被替补球员的带权成对传输熵（代码标识 `dotTE`，GVRNN 计算协议，§15） |
| `scripts/` | 20 场批量流水线（`gvrnn_run.py` 全网格 / `gvrnn_te_gaussian.py` 高斯快路径 / `gvrnn_full_pipeline.py` 一键 / `gvrnn_analyze.py`、`gvrnn_report.py` 分析与报告，协议 §16） |
| `tools/` | 数据下载 `fetch_match.py`（sha256 校验+断点续传）、`slim_latents.py`、`md_to_docx.py`、`verify_pdf.py` |
| `latent_phase.py` | 潜状态 × 比赛阶段联合概率（离散计数，含 live/dead 与 live_only 口径） |
| `phase_te.py` | 球员潜链 ↔ 比赛阶段链双向 TE（离散 plug-in + 块置换代理 + BH-FDR） |
| `latent_pair_te.py` | 10 Hz 同协议球员↔球员潜链 TE（量级对照） |
| `te_scale_compare.py` | 三族 TE（潜链↔潜链 / 潜链↔阶段 / VI↔球员）统一尺度对照报告 |
| `results/player_te_20/` | **20 场球员间 TE 正式实验结果**（report.md、5 张表、7 张图，随仓库发布，协议 §16） |
| `results/subs_te/` | **带权成对传输熵 / Ψ_A 管线实验的结果与分析（单场探索性）**（`pipeline_report.md` 汇总四图、`dot_te_report.md`、`sub_gain_report.md`、`dot_te.csv`、`subs_te_summary.json`、`figures/` 4 张管线结果图，随仓库发布） |
| `tests/` | pytest 用例（全部合成数据，`python -m pytest tests/ -q`） |
| `docs/` | 方法学文档与图 |

## 安装

```bash
git clone https://github.com/han-jiahe/gvrnn-te.git
cd gvrnn-te
pip install -e .
```

依赖：`numpy scipy scikit-learn pandas torch matplotlib`（见
[requirements.txt](requirements.txt)）。计算依赖（VI 桥接）：
[vi-te](https://github.com/han-jiahe/vi-te)（`vi_bridge.vi_te` 提供变换函数与
`mte.*` 估计器，随 `pip install -e .` 自动安装）。

## 快速开始（工作流）

> 数据说明：默认使用 **SkillCorner opendata** 的比赛轨迹
> （`matches/<id>/<id>_match.json` 与 `<id>_tracking_extrapolated.jsonl`）。
> 任何使用须注明来源并通知 SkillCorner，见下方「数据许可」。

```bash
# 0. 数据：下载 SkillCorner opendata（见下）并解压到本地，例如 D:/FootaballDB/SkillCorner/opendata/data

# 1. 导出 GVRNN 训练数据（默认 10 外场球员 + 球；--player-ids 可定制节点集，
#    节点序 = CLI 顺序，球自动末位）
python -m data_loading --data-dir D:/FootaballDB/SkillCorner/opendata/data \
    --match 1886347 --team 4177 --out artifacts/m1/tracking.npz

# 2. 训练 GVRNN（约 6–8 分钟/GPU；val NLL ≈ −10.4 为 m1 健康参考值，
#    m2 实测 −9.95；早停轮数因数据而异）
python -m gvrnn.train --npz artifacts/m1/tracking.npz \
    --out-dir artifacts/m1/model --device auto

# 3. 提取潜链 latents.npz（z_post (T, K, 32) + player_ids + frame）
python -m gvrnn.extract --npz artifacts/m1/tracking.npz \
    --model artifacts/m1/model/best_model.pt --out artifacts/m1/latents.npz

# 4. 球员间成对 TE（gaussian/ksg/discrete，200 块置换代理）
python -m run_player_mte --latents artifacts/m1/latents.npz \
    --players 0,1,2,3,4,5,6,7,8,9 --out results/m1_te.json

# 5. 替补/被替补的带权成对传输熵（代码标识 dotTE；需一个含 6 名轮换球员的定制模型，如 m2）
python -m run_subs_te --latents artifacts/m2/latents.npz \
    --live artifacts/m2/tracking_m2.npz \
    --swap-pairs 43829,133501;163972,50951;31147,38673 \
    --k 8 --out-dir results/subs_te

# 6. VI 桥接（输入由 vi-te 的 run_all 产出）→ 汇总/检验/报告/图
python -m te_emergence.pool        # 汇总表 + 统计检验（默认读 results/）
python -m te_emergence.report      # vi_te_report.md 成果报告

# 7. 替补信息增益 → Ψ_A(V̇I)（GVRNN 计算协议）
python -m te_emergence.sub_gain \
    --vi-json results/vi_te_1886347.json \
    --subs-summary results/subs_te/subs_te_summary.json \
    --out results/subs_te/sub_gain_report.md

# 8. 管线结果图（sub1–sub4，输出 results/subs_te/figures/）
python -m te_emergence.sub_figures \
    --dot-te results/subs_te/dot_te.csv \
    --summary results/subs_te/subs_te_summary.json \
    --vi-json results/vi_te_1886347.json \
    --out-dir results/subs_te/figures
```

**20 场批量流水线**（协议 §16，适合重跑正式实验；各步可断点续）：

```bash
# 数据下载（sha256 校验 + 断点续传；20 个 match_id 见 PROTOCOL.md §16）
python tools/fetch_match.py 1874553 1886347 ... 2017461

# 导出 → 训练 → 提取 → TE 全网格（或高斯快路径一键全流程）
python scripts/gvrnn_run.py --teams home --epochs 30            # 全网格（KSG 约 300 倍耗时）
python scripts/gvrnn_full_pipeline.py --epochs 30 --device cuda # 高斯主口径一键
python scripts/gvrnn_analyze.py                                 # te_json → tables + figures
python scripts/gvrnn_report.py                                  # → report.md
```

产出物中，模型与中间数据（`artifacts/`、`results/` 其余部分）已加入 `.gitignore`，
不上传仓库；**随仓库发布的实验产出**：
- `results/player_te_20/`：20 场球员间 TE 正式实验（report.md、5 表、7 图）；
- `results/subs_te/`：dotTE/Ψ_A 管线实验（单场探索性，显著性仅参考）——
  `pipeline_report.md`、`dot_te_report.md`、`sub_gain_report.md`、`dot_te.csv`、
  `subs_te_summary.json`、`figures/` 4 张图。

## 测试

```bash
python -m pytest tests/ -q     # 全部合成数据，无外部依赖
```

## 数据许可（SkillCorner opendata）

- 数据来源：**[SkillCorner / opendata](https://github.com/SkillCorner/opendata)**（MIT License，© SkillCorner）。
- 本仓库**不包含任何比赛数据**；请自行从 SkillCorner opendata 下载（`tools/fetch_match.py`
  提供 sha256 校验 + 断点续传下载）。
- **使用该数据须注明来源**（"Data: SkillCorner Open Data, MIT licensed, © SkillCorner"），
  并在发布时**通知 SkillCorner**（见其仓库说明）。
- 仓库发布的 `results/player_te_20/` 与 `results/subs_te/` 均为该数据的衍生结果，
  同样受上述许可约束。
- 本仓库代码以 MIT 许可发布（见 [LICENSE](LICENSE)），与数据许可相互独立。

## 关联仓库

- [vi-te](https://github.com/han-jiahe/vi-te) —— VI 空间主链提取与 TE 计算（数据口径为
  VI 链；本仓库 `te_emergence` 的计算依赖）

## 引用

- Yeh et al. 2019, "Diverse Generation for Multi-Agent Sports Games", CVPR（GVRNN）
- Schreiber 2000, "Measuring Information Transfer", PRL 85:461（传输熵 TE）
- Kraskov et al. 2004, PRE 69:066138 / Frenzel & Pompe 2007, PRL 99:204101（KSG）
- Rosas et al. 2020, PLoS Comput Biol 16(12):e1008289（因果涌现框架 $\Psi_A$）
- Pereira et al. 2021, "The Soccer Game, Bit by Bit: An Information-Theoretic Analysis", Chaos, Solitons & Fractals 152:111356, DOI: [10.1016/j.chaos.2021.111356](https://doi.org/10.1016/j.chaos.2021.111356)（信息变差率 $\dot{VI}$）
