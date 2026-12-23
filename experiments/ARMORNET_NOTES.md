# ArmorNet 实验记录（阶段 3：专用轻量模型 + 蒸馏）

用户需求（2026-12-17）：放弃通用 YOLO 的继续剪枝，改做任务专用轻量模型
（B+C：专用关键点网络 + YOLO26n-pose 教师蒸馏），面向 RK3576 级 CPU；
每步记录模型大小、参数量、推理时间、准确率。

## 设计

- `armornet_model.py` — ArmorNet：depthwise-separable CNN（width=1.0 时 126,553 参数），
  320×320 输入 stride 8 输出 40×40，CenterNet 风格 anchor-free、无 NMS 中心热图头：
  hm(1)+off(2)+wh(2)+kpt(8)+faction(3, 蓝/红/其他)+type(9) = 25 通道。
  `decode_armornet()` 输出 xyxy box、4 角点、conf、cls。
- `armornet_data.py` — ArmorDataset: 读 datasets/armor26 的 YOLO-pose 标签,
  转 320 letterbox 的 (cx,cy,w,h,kx1..ky4,fac,typ) N×14。
- `armornet_train.py` — 训练/评估: CenterNet Gaussian focal hm loss + L1 off/wh/kpt + CE faction/type;
  `evaluate()` = box mAP50-95 + pose OKS mAP50-95 (sigma=.25, ap_per_class)。
- `armornet_distill.py` — 教师知识: `gen_soft` 读取 YOLO26n-pose 的 one2one 36 类分数 →
  每个 GT 中心最近 anchor 的 softmax 软标签 `distill/teacher_soft.pt`
  (11,236 GT × 36, top1 与 GT 类一致 7,575/11,236=67.4%, maxprob mean .84);
  `gen_preds` 生成 teacher 预测 `distill/teacher_preds.pt`。
- `armornet_kd.py` — a02 KD 微调: `ArmorDatasetKD` 叠加 teacher soft label;
  `kd_loss` = KL(student faction || teacher faction 边际) + KL(student type || teacher type 边际)。

## 已作废的调试运行（保留档案）

- `armornet_a01_failed_lossbug/`：初始 a01，hm neg-loss 写成 (1-p)^2（应为 p^2）→ 热图饱和
  (hm mean .517, >.99 816/1600), mAP=0；ep20 杀掉。已修：neg_loss 用 p.pow(2)*log(1-p)。
- `armornet_a01_failed_evalbug/`：修 loss 后运行，但 `evaluate()` 把 GT (cx,cy,w,h) 当 xyxy 算 IoU
  → map50 恒 0；修 `evaluate`（转为 xyxy），该 run ep14 重评后 map50 .0803/map50-95 .0141/
  pose50 .2240/pose50-95 .1068（100 张 val 子集）。已弃用并从零重跑。
- 两个 bug 均已修复；当前有效训练 = `experiments/armornet_a01`。


## 最终结果（有效）

| 实验 | 模型大小(MB) | 参数量 | GFLOPs | GPU延迟(ms,中位) | CPU 8线程(ms) | mAP50 | mAP50-95 | Pose mAP50 | Pose mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| armornet_a01 (60ep, best25) | 0.562 | 126,553 | 0.251 | 0.542 | 2.47 | 0.0555 | 0.0142 | 0.1014 | 0.0673 |
| armornet_a02_kd (30ep KD, best30) | 0.562 | 126,553 | 0.251 | 0.540 | 2.03 | 0.1491 | 0.0678 | 0.1508 | 0.0963 |

- 完整报告: `experiments/ARMORNET_REPORT.md`; 全部延迟: `experiments/armornet_benchmark.json`, `experiments/armornet_results.json`.
- a02_kd 相对 a01: mAP50 2.7×, mAP50-95 4.8×；但仍只有 YOLO 基线 mAP50 0.7973 的 18.7%。体积/速度有巨大优势（-90% 大小，CPU 8线程快 13×），准确率仍是瓶颈。
- 额外已修 bug: DataLoader shared-memory `Too many open files (24)` -> 软标签改 np 存储；device mismatch -> 张量 `.to(device)`；`gen_preds` 全量生成拖慢训练(ep18 83.8s vs16s) 已终止。


## 阶段 4 — 解耦流水线：颜色/灯条先验 → 四角点模型 → 阵营/类型分类 (2026-12-17)

- 用户新方向：单模型同时学定位+阵营+类型太吃力，拆成至少两个专用模型（四角点专用 / 标号阵营专用），并利用颜色、灯条信息：颜色分析→范围框定→精确四角点。
- `armor_color_prior.py`：颜色能量先验。val 灯条带覆盖率 mean .3428（99.9%实例>2%命中），但阈值 mask 占全图 28.1%，top-100 peak recall 仅 73.05% → 只能当软先验，不能单独当候选；颜色信号可用。
- `armor_corner_model.py`：128×128 crop 四角点回归，791,848 params / 0.5002 GF / 3.183MB / GPU .376ms / CPU8 1.268ms；best ep20，原图 mean err 3.29px，PCK<2 53.1% / <5 81.0% / <10 93.7%。
- `armor_classifier.py`：96×64 矫正 crop 的 faction3+type9 双头 CNN，792,364 params / .1876 GF / 3.185MB；GT角点 joint 96.82%，预测角点 joint 90.86%。
- 合计 1,584,212 params / .6878 GF / 6.368MB / GPU .754ms / CPU8 1.769ms。
- ⚠ 端到端数字均用 GT box oracle 候选范围（候选阶段未做）；颜色 top100 召回 73.1% 不够。
- 完整报告: `experiments/ARMORNET_V2_REPORT.md`；数据: `experiments/color_prior_results.json`, `experiments/armor_pipeline_results.json`, `experiments/armor_decoupled_benchmark.json`。


## 阶段 5 — 学习式候选 proposal + 四角点 heatmap/refine 尝试 (2026-12-17)

- 用户要求（m02402）：把颜色能量图作为输入学习 candidate/proposal；heatmap 或 refine 压四角点误差。
- `armor_proposal_model.py`: ProposalNet 444,451 params/.3765 GF/1.806MB/GPU .470ms/CPU8 1.220ms，输入 4ch( BGR+colour_energy) 128, out 32×32 heatmap+size。20ep best ep12: recall@1 .4418, @5 .6920, @20 **.7113**, @50 .7151, @100 .7295 vs 颜色先验 @20 .4264/@50 .5871/@100 .7305 → 小K 1.67× 改善, top100 持平, ceiling 72.9% (27% 漏) → 部分成功。
  - 调试: `armor_proposal_failed_indexbug`（files=byfile 605 与 arr 607 错位，改成 all glob + setdefault）；smoke dirs `armor_proposal_smoke`, `armor_proposal_smoke128` 均为调试（勿引用）。
- `armor_corner_heatmap.py`: 1,307,684 params/3.4045 GF/5.264MB/GPU .825ms/CPU8 5.643ms; 15ep loss2.269→2.099, best ep2 mean crop err 11.83 (median10.31), orig 6.39px, PCK5 61.6%, PCK10 81.5% → 失败（阶段4 5.95 crop px / PCK5 81.0%）。预测退化成平均角点 local optimum。档案 `experiments/armor_corner_heatmap/`。
- `armor_corner_refine.py`: 24×24 patch 回归残差 137,754 params/.0068GF/.564MB/GPU .166ms/CPU8 .118ms; 20ep loss4.69→4.67, best ep8 mean 5.9479→5.9497px 无改善 → 失败。档案 `experiments/armor_corner_refine/`。
- 汇总: `experiments/ARMORNET_V3_REPORT.md`; `experiments/stage5_benchmark.json`, `experiments/armor_proposal/eval_results.json`。
- 阶段4 仍是最好：四角点 3.29px/PCK5 81.0%。两个局限仍未解决。


## 阶段 6 — 端到端漏斗评估 (2026-12-17)

- 用户（m02663）要求先补端到端漏斗评估。`armor_funnel_eval.py` → `experiments/armor_funnel_results.json`；报告 `experiments/ARMORNET_FUNNEL_REPORT.md`。
- 主漏斗 top20 (分母 1039 val 实例): 1039 → candidate hit 739 (71.13%) → corner PCK5 57 (5.49%) → 分类联合正确 47 (4.52%)。最大断点：candidate-hit 的 crop 把 CornerNet mean err 3.29→13.07px、PCK5 81.0→7.7%（682/739 失败），候选漏仅 300 (30.2% of losses)。
- 候选 precision@K: 75.6/24.0/6.18/2.82/2.13% (K=1/5/20/50/100)；K20 后加候选无收益，recall ceiling 72.95%。
- 消融(739 hit): gt center+gt size 4.00px/PCK5 74.4%；gt+pred 10.21/32.2%；cand+gt 9.06/20.8%；cand+pred 13.07/7.7%。center_err median6.89px, p90 12.18。
- Oracle 对照: GT-box 3.29px/PCK5 81.0%/joint 90.86%/success 75.55%（PCK10 86.33%）；实际 4.52%。


## 阶段 7 — 颜色软标记可行性实验 (2026-12-18)

- 用户提出：不硬裁剪、保留全图，把颜色作为“记号”给候选加权。
- `armor_color_marker.py`：冻结 ProposalNet，`logit' = logit + λ·E32`（E32=4×4 avgpool 的 color energy 通道），λ 扫描；不裁剪、不重训。结果 `experiments/color_marker/color_marker_results.json`，报告 `experiments/ARMORNET_COLOR_MARKER_REPORT.md`。
- λ=2.0 best: recall@20 .7113→.7209 (+0.96pp, 净+10: +11/−1)，@5 .6920→.6949，@50 .7151→.7228，@100 .7295→.7363，但 @1 .4418→.4350。multi 图 .6950→.7095 (+1.45pp)，single .7544→.7509 (−0.35pp)。split-half 选出 λ=2/3、读另一半 .7197/.7221 vs baseline .7102/.7123。
- 颜色通道推理零化对照: recall@20 .7113→.6227 (−8.86pp) → existing 4ch early-fusion already uses color heavily. 结论：方向可行但只靠 1 标量偏置收益很小（+0.96pp），不能解决 28.9% 候选漏检；下一优先仍是修候选 crop 的四角点退化。


## 阶段 8 — 候选 crop 四角点退化鲁棒性实验 (2026-12-18)

- 用户（m02974）：“找办法修复” candidate-crop CornerNet 退化（13.07px/PCK5 7.7% vs GT crop 5.95px/81.0%）。
- `experiments/ARMORNET_ROBUST_REPORT.md`, `experiments/armor_corner_robust/results_summary.json`。
- 5 条路全失败：training-free recenter（13.0745→13.0702）；jitter on-the-fly r1 best 12.72/ oracle6.33（worker OOM）；jitter bank r2 best 12.43/ oracle7.18；真实 train candidate crops r3 best 12.79/ oracle6.36；CoordConv r4 best 12.71/ oracle6.49。
- 结论：只改数据增广/坐标输入无解，候选阶段中心误差仍 6.89px median。


## 阶段 9 — ProposalNet 三项提升实验 (2026-12-18)

- 用户 m03324 要求：1) 放大分辨率；2) 增加数据增广；3) 联网找更多数据（原始未标定可用已有 YOLOv5 权重处理）。
- 报告：`experiments/PROPOSAL_IMPROVE_REPORT.md`；汇总：`experiments/proposal_improve_results.json`；CPU 基准：`experiments/proposal_improve_benchmark.json`。
- Baseline 128 ProposalNet: best ep12, recall@1 .4418 / @5 .6920 / @20 .7113 / @50 .7151 / @100 .7295；444,451 params, 1.80MB, CPU8 1.275ms。
- 放大分辨率 192: best ep8, recall@20 .9018 (+19.06pp, +26.8%), 720.9s, CPU8 2.375ms；256: best ep4, recall@20 .9663 (+25.51pp, +35.9%), 1532.9s, CPU8 4.117ms → 成功，主收益。
- 数据增广 128 (flip/scale/shift/colour/noise): best ep20, recall@20 .6102 (−10.11pp) → 负收益。外部数据 TAber +128 (1264图, 8025训练图): best ep18, .7218 (+1.06pp) → 几乎无效（Kaggle 1.61GB 数据集仅拿到标签和文件清单，图像未下）。
- CPU 延迟: baseline 1.275, res192 2.375, res256 4.117, aug128 1.310, extra128 1.300 ms (batch1/8线程, torch)。


## 阶段 10 — 256 候选 + CornerNet 微调 (2026-12-18)

- 用户 m03812：开始用 256 候选继续训练四角点。
- `experiments/ARMORNET_CORNER_256_REPORT.md`；`experiments/armor_corner_256/stage10_results.json`。
- 256 候选 val: hit 1004/1039 (96.63%), center mean 4.279 vs 7.605 (旧128), size_ratio 1.334; train hit 10937/11236 (97.34%).
- 256 候选 + 旧 corner: corner mean 10.427 / pck5 21.61%; funnel PCK5 187/1039=18.00%, PCK10 511=49.18% (Stage6 128: 4.52%/25.12%) → 候选分辨率是主要增益。
- CornerNet 微调 (init armor_corner/best.pt, 6ep, b128, lr1e-4, best ep1): cand mean 9.319, pck5 23.21%, PCK10 71.31%; funnel PCK5 196/1039=18.86% (+0.87pp vs 旧corner), PCK10 544=52.36% (+3.18pp). oracle 5.948→8.431 / pck5 .514→.012 (忘掉居中先验)。
- 结论: 256 候选把端到端 4.52%→18.86% (×4.17), 但 corner 微调增益很小、epoch1后即停；77% 候选仍过不了 PCK5，corner mean 9.32px 仍是主要瓶颈。

## 阶段 11 — 256 候选 CornerNet 从随机初始化全量重训 (2026-12-18)

- 用户 m04032 问：全量从随机初始化重训是否比 Stage10 微调更好？goal-c278...；报告 `experiments/ARMORNET_SCRATCH_REPORT.md`；`experiments/armor_corner_256/stage11_results.json`。
- 全量 30ep: random_init.pt (seed0) → 前18ep 至服务器重启（best ep18 9.185px/23.21%），续训12ep lr3e-4（best 9.1846px，713.2s）。
- 全量 ep18: mean 9.185, pck5 23.21, pck10 71.81, success 189/1039=18.19%, pck10 530=51.01%; 续训best: mean9.185, pck5 22.91, success 187=18.00% → 均不如 Stage10 微调（9.319/23.21/18.86%/52.36%）。
- 结论：从零全量重训没有更好（−1.4% mean 但 pck5 持平，端到端18.19 vs18.86 −0.67pp），说明 Stage10 微调不是限制因素；同样卡在 ~9.18px。
