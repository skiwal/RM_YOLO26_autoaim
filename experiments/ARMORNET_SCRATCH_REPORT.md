# 阶段 11 — 256 候选 CornerNet 从随机初始化全量重训（2026-12-18）

问题（用户 m04032）：Stage10 的 CornerNet 是从旧模型微调的，如果从随机初始化全量重训，会不会更好？
同数据、同模型、同评估：256 候选 hit 1004 / 1039，CornerNet 791,848 参数，评估 1004 个候选上的原图像素角点误差。

## 设置
- 初始化：`experiments/armor_corner_256/random_init.pt`（torch.manual_seed(0) 的 CornerNet）。
- 全量训练：`armor_corner_256_train.py --init random_init.pt --epochs 30 --batch 128 --lr 1e-3 --out experiments/armor_corner_256/corner_256_scratch`
  - 前 18 epoch 完成（随后服务器被要求暂停重启，日志 `corner_256_scratch.log`，best = epoch18）。
  - 重启后从 `corner_256_scratch/best.pt` 续训 12 epoch：lr 3e-4，`--out experiments/armor_corner_256/corner_256_scratch_resume`，713.2s。
- 评估：`armor_256_funnel_eval.py` → `funnel_scratch_ep18.json`, `funnel_scratch_resume_best.json`。

## 结果（all rates vs 1039 val instances）

| pipeline | corner mean err | corner PCK5@hit | corner PCK10@hit | success PCK5 | success PCK10 |
|---|---:|---:|---:|---:|---:|
| Stage10 微调 best | 9.319 | 23.21% | 71.31% | 196 (18.86%) | 544 (52.36%) |
| 全量重训 ep18 | 9.185 | 23.21% | 71.81% | 189 (18.19%) | 530 (51.01%) |
| 全量重训 续训后 best | 9.185 | 22.91% | 72.11% | 187 (18.00%) | 527 (50.72%) |

Classifier joint top1 (all hit): Stage10 72.31% → 全量ep18 71.91% → 续训best 70.52%。

## 训练历史（candidate mean px）
- 全量30 epoch：1 9.37 → ... → 8 9.21 → 14 9.22 → 17 9.20 → 18 9.18 (best) → 19 9.26
  （5 13.14, 6 11.34, 9 11.33, 12 12.04 — 训练剧烈波动）
- 重启后续训12 epoch：1 9.26, 2 9.52, 3 9.19, 4 9.85, 5 9.27, 6 9.73, 7 9.20, 8 9.18 (best), 9 9.72, 10 9.29, 11 9.62, 12 9.29

## 结论
- 全量从随机初始化重训没有更好：corner mean 9.185 vs 微调 9.319（仅 −0.134px, −1.4%），
  PCK5@hit 持平 23.21%，端到端 success PCK5 18.19% vs 18.86%（−0.67pp）、PCK10 51.01% vs 52.36%（−1.35pp）。
- 续训 12 epoch 后 best 仍停在 9.185px，没有再提升（end-to-end 18.00%）。
- 结论：Stage10 的微调不是问题所在，从零全量重训同样卡在 ~9.18px / 18.2% 端到端，**没有超过微调**。
