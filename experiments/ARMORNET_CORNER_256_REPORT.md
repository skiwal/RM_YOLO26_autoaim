# 阶段 10 报告：256×256 ProposalNet 候选 + CornerNet 微调 (2026-12-18)

## 做了什么

1. 用 Stage9 的 256×256 ProposalNet（best.pt, recall@20=0.9663）在 val 上生成 top-20 候选：
   - `armor_256_candidates.py` → `experiments/armor_corner_256/cand_val.pt` (1004 hit)、`cand_train.pt` (10937 hit)、`stats.json`
   - 候选中心误差 (px)：mean 4.279，median 3.767，p90 6.479（128 旧候选：mean 7.605，median 6.894，p90 12.176）→ 几乎腰斩。
   - 候选 size_ratio：mean 1.334，median 1.167（旧 1.251）。
2. 以 256 候选 crop 微调 `armor_corner/best.pt`：`armor_corner_256_train.py`，6 epochs，batch 128，lr 1e-4，AdamW+cos，smooth_l1，init=旧 corner best。每个 epoch 用 1004 个 hit 候选评估（mean corner err over 原图像素）。
3. 又跑 `armor_256_funnel_eval.py --corner experiments/armor_corner_256/corner_256_ft1/best.pt` 全漏斗。

## 结果（all rates vs 1039 val instances）

模型：CornerNet 结构未变（791,848 参数 / 0.5002 GFLOPs / 3.183 MB / GPU .376 ms / CPU8 1.268 ms）。

| pipeline | 候选 hit | corner mean err | corner PCK5@hit | success PCK5 n (/1039) | success PCK10 n (/1039) |
|---|---:|---:|---:|---:|---:|
| Stage6 128 候选 + 旧 corner | 739 (71.13%) | 13.075 | 7.71% | 47 (4.52%) | 261 (25.12%) |
| 256 候选 + 旧 corner | 1004 (96.63%) | 10.427 | 21.61% | 187 (18.00%) | 511 (49.18%) |
| 256 候选 + corner 微调 best.pt | 1004 (96.63%) | 9.319 | 23.21% | 196 (18.86%) | 544 (52.36%) |

注：`funnel_oldcorner.json` / `funnel_ft1_best.json` 里的 `final_success_pck5_rate` 是 /1004（candidate hit），如 0.1952 = 196/1004；本表统一除以 1039 得 18.86%。百分比按 /1039 计。

## 微调训练历史 (candidate mean px / oracle mean px)

ep1: 9.319 / 8.431 ← best (saved `corner_256_ft1/best.pt`); ep2: 9.810 / 6.643; ep3: 9.734 / 6.884; ep4: 9.752 / 6.834; ep5: 9.863 / 6.583; ep6: 9.668 / 7.074。
- best 由 candidate mean 选出：epoch1。elapsed 1864.8s (6 epochs, ~310.8s/epoch)。
- oracle (GT-centered crop) 从 5.948 → 8.431，oracle PCK5 .514 → .012：微调把「只在完美居中 crop 上好」的能力几乎忘掉（预期 tradeoff）。
- 微调相对 256 旧 corner：mean 10.427→9.319（−1.108px / −10.6%），PCK5 21.61→23.21 (+1.59pp)，PCK10 65.64→71.31 (+5.68pp)，最终成功 187→196 (+9, +0.87pp)。
- 相对 Stage6 128 pipeline：最终成功 4.52%→18.86% (×4.17)，主收益来自 256 ProposalNet 的候选召回（71.13%→96.63%）；corner 微调只是小 gain。

## 结论

- 256 候选把端到端 PCK5 从 4.52% 提到 18.86%（其中旧 corner 18.00%），PCK10 25.12%→52.36%。
- 微调 CornerNet 有一点帮助但小（+0.87pp）；训练 1 epoch 后就停住（best ep1），仍远未解决：77% 的候选仍过不了 PCK5，corner mean 9.32px。
- 仍建议下一步解决候选中心误差下的 corner 泛化（不能靠 GT-centered 训练数据）。

文件：`experiments/armor_corner_256/{funnel_oldcorner.json,funnel_ft1_best.json,stats.json}`, `experiments/armor_corner_256/corner_256_ft1/train_results.json`。
