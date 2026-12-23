# ARMORNET 候选 crop 四角点退化 — 鲁棒性实验报告（阶段 8）

- 日期：2026-12-18
- 起点：阶段 6 端到端漏斗发现 `candidate-hit` 的 crop 把 CornerNet 的 mean corner error 从 GT-box crop 的
  **5.95px / PCK5 81.0%** 恶化到 **13.07px / PCK5 7.7%**。用户要求“找办法修复这个问题”。
- 结论：**本轮 5 种修法全部没有带来可用的改善**。候选 crop 退化仍是整个流水线最大断点。

## 基线（739 个 top-20 first-candidate hit，val）

- `candidate crop`（peak centre + predicted size）：mean **13.0745px**, median 10.4780, PCK2 0.00%,
  PCK5 **7.71%**, PCK10 45.47%
- 同模型 GT crop（oracle）：mean **5.9479px**, median 4.8243, PCK5 51.40%, PCK10 84.22%
- 误差分布（n=739，normalized）：center_frac mean .1181 / median .1034 / p90 .2338；
  size_ratio mean 1.2509 / median 1.1142 / p10 .7399 / p90 1.9151。
  中心误差 mean 7.605px, median 6.894px, p90 12.176px。
- 已知消融：gt center+gt size 4.00px/PCK5 74.4%；gt center+pred size 10.21/32.2%；
  cand center+gt size 9.06/20.8%；cand center+pred size 13.07/7.7%。

## 修法尝试（按时间）

| # | 方法 | 文件/证据 | best candidate mean | candidate PCK5 | oracle mean | 判定 |
|---|---|---:|---:|---:|---:|---|
| 0 | training-free 迭代 recenter（用预测四角均值当新中心） | `/tmp/probe_recenter.py` | 13.0745 → 13.0702 (iter3) | — | — | 无任何变化；pred span 当 side 12.78 也无效 |
| 1 | candidate-distribution jitter, on-the-fly（`JitterCornerDataset`，r1） | `experiments/armor_corner_robust/r1_jitter/` | 12.7195 (ep2) | 7.85% | 6.33 | DataLoader worker 崩溃，未跑完；轻微改善但不显著、oracle降 |
| 2 | 同上，预计算 3 个 jitter bank（`JitterBankDataset`，r2） | `experiments/armor_corner_robust/r2_bank/` | **12.4315** (ep5) | 7.98% | 7.18 | 全场最好但只 -4.9%、oracle 5.95→7.18 明显变差，不可用；到 ep6 被 600s 超时杀 |
| 3 | 用 ProposalNet 在 TRAIN split 的实际 candidate crop（r3，9698 hits=86.3% recall） | `experiments/armor_corner_robust/r3_cand/` | 12.7907 (ep4) | 7.85% | 6.36 | 与 jitter 同样只剩微弱；oracle降 |
| 4 | CoordConv：+2 个 x/y 坐标通道（`CoordCornerNet`，r4） | `experiments/armor_corner_robust/r4_coord/` | 12.7104 (ep1) | 7.58% | 6.49 | 无改善；1ep后 oracle 5.95→6.49 |

### 实验细节

- **r1** `armor_corner_robust_train.py --epochs 6 --batch 256 --lr 1e-4 --p-jitter 0.5 --workers 4`:
  ep1 12.87 (oracle6.12) → ep2 12.72 (6.33)，之后 DataLoader worker exited unexpectedly
  (`DataLoader worker (pid(s) 2265516) exited unexpectedly`)；原因是 on-the-fly `JitterCornerDataset`
  的 4 worker 各缓存 1.3GB 原图 OOM。教训：改预计算。
- **jitter bank**：`armor_corner_robust_cache.py` 预生成 3 个/类
  `jitter_bank_0..2.npy` 11236×128×128×3 uint8 + targets；`JitterBankDataset` 用它。
  分布从 val 739 hit 的 `jitter_stats.json` 采样（center_frac, size_ratio 同分布）。
- **r2** `--epochs 8 --batch 256 --lr 3e-4 --p-jitter 0.5 --workers4 --use-bank`: 历次 cand
  14.46→12.70→12.77→12.79→12.43→12.59；epoch6 后 job 600s 超时被杀。best.pt ep5。
- **r3**：`armor_corner_robust_candidates.py` 用 ProposalNet 在 train 得到 9698 hit crops →
  `cand_train.pt` (9698×3×128×128, gt, meta; center mean 8.41px, md7.26, p90 15.79)；
  `CandidateTrainDataset`。`--cand-train --epochs4 --batch256 --lr1e-4` 史: ep1 14.41→ep2 12.89→
  ep3 13.04→ep4 12.79，oracle 6.09~7.75。亦失败。
- **r4**：`armor_corner_coord_train.py` 的 `CoordCornerNet` 在第一个 conv 加 2 个 normalized
  x/y channel（初始 weight 复制 baseline，新通道 0）→ baseline 完全复现 13.0745。epoch1 12.71，
  ep2 12.84, ep3 12.98, ep4 12.87; oracle6.49→6.2。说明 global avg pool 丢位置信息并非唯一
  解释，加坐标通道也不解决问题。
- **已试但无效（训练数据/脚本细节）**：对所有候选采样做随机 centre offset 的 `JitterCornerDataset`
  smoke（limit512）ep1 cand12.35/oracle7.61；smoke 并不代表全量。
- 运行总表：`experiments/armor_corner_robust/results_summary.json`。
- 所有实验基于 CPU（GPU 此时不可用：nvidia-smi No devices；CPU 14 核），`torch.set_num_threads(14)`。

## 建议

- 不要再继续“只改训练数据增广/坐标输入”路线：五种都不成（最好只有 -0.64px、oracle 反而更差）。
- 候选阶段本身的中心误差（median 6.89px）与 top20 recall 71.13% 的短腿仍未解；
  下一优先：候选中心亚像素定位（热图局部 centroid/偏移回归）或让 CornerNet 从完整候选区域学习
  （而不是 crop centre 当作绝对中心）。在未解决前，端到端仍只有 4.52%。
