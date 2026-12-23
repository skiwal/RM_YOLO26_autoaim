# YOLO26n-Pose 装甲板检测/关键点模型 — 实验记录

> 目标:训练 YOLO26n-pose 基线模型 (RoboMaster 26 赛季老装甲板),随后做模型瘦身/剪枝对比,
> 每一步记录 **模型大小、参数量/计算量、推理时间、准确率** 等指标。
> 数据集: `datasets/armor26` (train 6761 / val 607 张, nc=36, kpt_shape=[4,2])。
> 硬件: NVIDIA RTX 2080 Ti 22G。训练: 150 epochs, AdamW, lr0=1e-3, cos_lr, batch=32, imgsz=640, seed=0。

## 实验对比表

| 实验 | 类型 | 宽度系数 | 模型大小(MB) | 参数量(fused) | GFLOPs(fused) | GPU延迟(ms,单张) | mAP50 | mAP50-95 | Pose mAP50 | Pose mAP50-95 |
|------|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| b01_yolo26n_pose_baseline | 基线 | 1.0 | 5.893 | 2,453,784 | 5.6 | 2.684 | 0.7973 | 0.6647 | 0.7977 | 0.7923 |
| p_w75 | 宽度裁剪 | 0.75 | 3.693 | 1,416,310 | 3.4 | 2.335 | 0.8269 | 0.6115 | 0.8284 | 0.8068 |
| p_w50 | 宽度裁剪 | 0.50 | 2.096 | 664,964 | 1.6 | 2.203 | 0.6768 | 0.4951 | 0.6783 | 0.6611 |

- **GPU 延迟**: 2080 Ti, fused (Conv+BN 融合) 模型, batch=1, 640×640, 20 warmup + 100 iters, 取 median。
- **参数量/GFLOPs**: `model.fuse().info(imgsz=640)` 融合后统计 (部署形态)。
- 结构化数据见 `experiments/final_results.json`; 原始延迟见 `experiments/results_table.json`。

## 关键结论

1. **p_w75 (75% 宽度) 是最佳权衡**: 相比基线 **体积 -37%** (5.89→3.69 MB)、**参数 -42%**、**计算量 -39%**、
   **延迟 -13%** (2.68→2.34 ms),而 **mAP50 +2.9%** (0.797→0.827)、**Pose mAP50 +3.1%** (0.798→0.828)。
   定位/关键点 mAP50-95 也持平或略升 (Pose 0.792→0.807)。说明基线宽度存在冗余,裁剪后泛化反而更好。
2. **p_w50 (50% 宽度) 过度裁剪**: 体积/计算量进一步下降 (-64%/-71%),但 **mAP50 -15%** (0.797→0.677),
   精度明显损失。50% 宽度不可取。
3. **下一步**: 以 p_w75 为新的优化起点,继续尝试更精细的结构化剪枝 / 通道裁剪 / 量化 / TensorRT 部署,
   并持续按本表格式记录指标。

## 实验产物

- `b01_yolo26n_pose_baseline/` — 基线, best.pt / last.pt, results.csv, PR/F1 曲线等。
- `p_w75/`, `p_w50/` — 宽度裁剪变体, 由 `prune_width.py` 从头训练。
- `prune_width.py` — 按比例缩放 YAML `scales['n'][1]` (宽度) 生成变体并训练。
- `collect_metrics.py` — 统一采集各实验的大小/延迟/精度。
- `make_report.py` — 生成对比表与 `final_results.json`。
- `cpu_benchmark.json` — 基线的 CPU / ONNXRuntime 延迟基准。


---

## 阶段 3: ArmorNet 专用轻量模型 + 教师蒸馏（2026-12-17）

用户随后放弃继续剪枝，改为专用轻量模型（B+C 路线）。详见 `experiments/ARMORNET_REPORT.md`。

| 实验 | 方法 | 模型大小(MB) | 参数量 | GFLOPs | GPU延迟(ms,中位) | mAP50 | mAP50-95 | Pose mAP50 | Pose mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| armornet_a01 | ArmorNet 从零训练 60ep | 0.562 | 126,553 | 0.251 | 0.542 | 0.0555 | 0.0142 | 0.1014 | 0.0673 |
| armornet_a02_kd | ArmorNet + 教师 soft 蒸馏 30ep | 0.562 | 126,553 | 0.251 | 0.540 | 0.1491 | 0.0678 | 0.1508 | 0.0963 |

- ArmorNet 输入 320×320；CPU 8线程延迟 2.03–2.47ms（基线 26.56ms）。准确率仍远低于基线 0.7973 — 尚不可用。
- 结构文件: `armornet_model.py`, `armornet_data.py`, `armornet_train.py`, `armornet_kd.py`, `armornet_distill.py`, `benchmark_armornet.py`
- 数据: `experiments/armornet_benchmark.json`, `experiments/armornet_results.json`, `experiments/ARMORNET_NOTES.md`


---

## 阶段 4: ArmorNet 解耦流水线（2026-12-17）

用户新方向：拆四角点专用模型 + 阵营/类型分类器，加上颜色/灯条先验。详见 `experiments/ARMORNET_V2_REPORT.md`。

| 组件 | 参数量 | GFLOPs | 大小(MB) | GPU(ms) | CPU8(ms) | 准确率 |
|---|---:|---:|---:|---:|---:|---|
| 四角点模型 | 791,848 | .5002 | 3.183 | .376 | 1.268 | mean err 3.29px; PCK<5px 81.0% |
| 阵营/类型分类器 | 792,364 | .1876 | 3.185 | .378 | .505 | joint 96.82% / 90.86% (预测角点) |
| 合计 | 1,584,212 | .6878 | 6.368 | .754 | 1.769 | — |

颜色先验 top-100 peak recall 73.05%，mask 占 28.1% → 仅软先验；端到端数字用 GT box oracle 候选范围。
