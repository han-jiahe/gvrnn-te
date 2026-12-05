# player_te_20 —— 20 场球员间传输熵（player → player）实验结果

> 来源：20 场 SkillCorner Open Data（澳超 2024/25 全部场次）GVRNN 球员间 TE 实验交付包
> （2026-11-26），方法代码为 `gvrnn-te` v1.2.0（与本仓库代码逐字节一致）。
> 本目录为交付包的**随仓库发布子集**：5 张汇总表 + 7 张图 + 主报告。

## 内容

| 路径 | 说明 |
|---|---|
| `report.md` | 主实验报告（由 `scripts/gvrnn_report.py` 从表格重新生成，数值全部来自数据） |
| `tables/te_long.csv` | 长表：3600 行（20 场 × 90 有向对 × 2 个 PCA 维度），含 raw / eff / p / p_bh / sig |
| `tables/te_by_match.csv` | 每场汇总（mean_raw / mean_eff / n_sig / frac_sig） |
| `tables/te_asymmetry.csv` | 900 个无序对的两个方向 TE 与非对称量 |
| `tables/te_pair_average.csv` | 每对球员跨 20 场的平均 TE_eff / 显著比例 |
| `tables/te_roles.csv` | 按位置角色分层的平均输出/输入 TE |
| `figures/` | 7 张图（热图、最强边、非对称散点、分布、跨场、PCA 敏感性、出场时间） |

## 关键结果

- 1800 个有向对，**平均 TE_eff = 0.0046 bit**（95.1% 为正）；
- 200 次块置换代理 + BH-FDR（q=0.05，逐场×方法×参数）后 **1472/1800 = 81.8%** 显著；
- **方向性显著但弱**：Spearman ρ = 0.67，配对 Wilcoxon p = 0.0069（900 无序对），
  平均方向差 0.00269 bit ≈ 平均 TE 的 58%——适合读作「双向耦合网络」而非单向驱动链；
- **TE 绝对量级不可跨场比较**（潜链是模型拟合产物，场间差可达 188×）；可靠的比较是
  「同一场比赛内部的排序」；
- 10 场版方向性 p = 0.37（不显著）→ 20 场版 p = 0.0069：弱效应需要足够样本。

## 复现

本目录的表格与图可由仓库脚本从原始 TE JSON 重新生成（原始 JSON 在
`results/te_json/`，不入库；训练好的 20 个模型与 tracking npz 见交付包）：

```powershell
python scripts/gvrnn_analyze.py            # te_json -> tables/ + figures/
python scripts/gvrnn_report.py             # tables/ -> report.md
# 或一键全流程（需先导出 tracking npz，见 scripts/gvrnn_run.py）
python scripts/gvrnn_full_pipeline.py --epochs 30 --device cuda
```

> 注：报告 §2 的 epochs 列优先读 `artifacts/<tag>/model/train_history.json` 的真实轮数，
> 否则为训练墙钟 ÷ 56 s/epoch 的估计值（交付包早期跑批的逐 epoch 输出未保留）。

## 数据许可

- 数据来源：**SkillCorner / opendata**（MIT License，© SkillCorner）。本目录所有表格、
  图与报告均为该数据的衍生结果，使用须注明来源，发布时通知 SkillCorner。
- 方法代码：`gvrnn-te`（MIT）。
