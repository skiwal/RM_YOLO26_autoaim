# ArmorNet 实验报告 — 阶段 3: 任务专用轻量模型 + 教师蒸馏

本阶段按用户要求，在“直接剪枝已完成”后换思路：不再剪通用 YOLO，
而是做一个针对 RoboMaster 装甲板任务的小型专用模型（B+C：专用关键点网络 + YOLO26n-pose 教师蒸馏）。
指标口径与此前一致：模型大小、参数量/计算量、推理时间、准确率。

## 设计（ArmorNet v1）

- `/home/ubuntu/code/RM_YOLO26_autoaim/armornet_model.py` — `ArmorNet(width=1.0)`:
  depthwise-separable CNN（无 ImageNet 预训练），输入 320×320，stride 8 → 40×40 特征图。
  CenterNet 风格 anchor-free、无 NMS 的 center-heatmap 头 — 每格 25 通道:
  hm(1) + off(2) + wh(2) + kpt(8) + faction(3: 蓝/红/其他) + type(9: 共 9 类).
  `decode_armornet(out, stride=8, topk=100, conf_thr=.01)` → boxes xyxy/kpts/conf/faction/type.
- `/home/ubuntu/code/RM_YOLO26_autoaim/armornet_data.py` — `ArmorDataset`: 读 datasets/armor26 的
  YOLO-pose 标签, 320 letterbox; 归一化 N×14 = [cx,cy,w,h,kx1,ky1..kx4,ky4,faction,type]。
- `/home/ubuntu/code/RM_YOLO26_autoaim/armornet_train.py` — Gaussian focal heatmap loss +
  L1 off/wh/kpt + CE faction/type; `evaluate()` = box mAP50/50-95 + pose OKS mAP (sigma=.25).
- `/home/ubuntu/code/RM_YOLO26_autoaim/armornet_distill.py` — teacher 软标签:
  YOLO26n-pose `one2one` 的 36 类 logits → 每个 GT 中心最近 anchor 的 softmax 软标签
  `distill/teacher_soft.pt`（11,236 GT×36, top1 与 GT 类一致 7,575/11,236=67.4%, maxprob mean .84）;
  `gen_preds` 为预测蒸馏（未完成：会拖慢训练，已终止）。
- `/home/ubuntu/code/RM_YOLO26_autoaim/armornet_kd.py` — `ArmorDatasetKD` + `kd_loss`:
  KL(student faction 边际 || teacher faction 边际) + KL(student type 边际 || teacher type 边际), w_kd=0.5.

## 对比表（同口径）

| 实验 | 方法 | 模型大小(MB) | 参数量 | GFLOPs | GPU延迟(ms,中位) | CPU 8线程(ms) | mAP50 | mAP50-95 | Pose mAP50 | Pose mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b01_yolo26n_pose_baseline | YOLO26n-pose 基线 | 5.893 | 2,453,784 | 5.6 | 2.684 | 26.56 | 0.7973 | 0.6647 | 0.7977 | 0.7923 |
| p_w75 | 宽度剪枝 0.75 | 3.693 | 1,416,310 | 3.4 | 2.335 | — | 0.8269 | 0.6115 | 0.8284 | 0.8068 |
| armornet_a01 | ArmorNet 从零训练 60ep | 0.562 | 126,553 | 0.251 | 0.542 | 2.47 | 0.0555 | 0.0142 | 0.1014 | 0.0673 |
| armornet_a02_kd | ArmorNet + 教师 soft 蒸馏 30ep | 0.562 | 126,553 | 0.251 | 0.540 | 2.03 | 0.1491 | 0.0678 | 0.1508 | 0.0963 |

注: ArmorNet 输入 320×320（基线/剪枝 640×640）; GFLOPs 为 `torch.utils.flop_counter.FlopCounterMode` 的 1 张量输入测量的 FLOPs (250,745,600 =0.251 GFLOPs)。
CPU 为 PyTorch cpu fp32 forward、batch=1 的 mean ms（baseline 来自 `experiments/cpu_benchmark.json` 的 8 线程数,
ArmorNet 来自 `experiments/armornet_benchmark.json` 的 8 线程数）。GPU 为 2080 Ti、fp32、batch=1、median。
完整延迟/各线程数据见 `experiments/armornet_benchmark.json`; 汇总 `experiments/armornet_results.json`。

## 关键结论

1. **a01（从零训练 60 epoch, best=epoch25）**：mAP50 0.0555、mAP50-95 0.0142、Pose mAP50 0.1014 —
   **远低于 YOLO26n-pose 基线 0.7973**（只有 7%），从零的小 CNN + 6.7K 训练图不够。但模型极小：0.562MB
   (−90.5% vs 5.893MB)、126,553 参数 (−94.8%)、0.251 GFLOPs (−95.5%)、GPU 0.542ms (~5×快)、CPU 8线程 2.47ms (~10.8×快)。
2. **a02_kd（加载 a01 best 继续 30 epoch, 教师软标签, w_kd=.5, best=epoch30）**：mAP50 0.1491、
   mAP50-95 0.0678、Pose mAP50 0.1508、Pose mAP50-95 0.0963 → 相对 a01 **2.7× mAP50 / 4.8× mAP50-95**；
   loss 3.228 (base 2.382 + kd 1.693)。**蒸馏有效但总体仍只有基线 18.7% 的 mAP50，暂不可用**。
3. 速度/体积已满足 RK3576 级 CPU 的想象（CPU 1线程 3.7-4.4ms, 8线程 2.0-2.5ms），但准确率是瓶颈：
   下一步应做教师特征蒸馏 / 更多数据或更强结构 / 更长训练，而不是继续堆速度指标。
4. 已作废的调试运行（勿引用）：`armornet_a01_failed_lossbug`（heatmap 负项写 (1-p)^2 应 p^2 → 热图饱和）、
   `armornet_a01_failed_evalbug`（evaluate 把 (cx,cy,w,h) 当 xyxy → mAP 恒 0）。另有 DataLoader
   shared-memory “Too many open files (24)”、device 不匹配两个已修 bug，详见 ARMORNET_NOTES.md。

## 产物

- `armornet_model.py`, `armornet_data.py`, `armornet_train.py`, `armornet_kd.py`, `armornet_distill.py`, `benchmark_armornet.py`
- `experiments/armornet_a01/`, `experiments/armornet_a02_kd/` (weights/best.pt, results.csv, config.json)
- `experiments/armornet_benchmark.json`, `experiments/armornet_results.json`
- `experiments/ARMORNET_NOTES.md`（设计+调试档案）, `experiments/ARMORNET_REPORT.md`（本报告）


---

## 阶段 4 — 解耦流水线（用户新方向，2026-12-17）

用户认为单模型太吃力，要求拆成四角点专用模型 + 阵营/类型专用模型，并利用颜色/灯条先验做范围框定。
详见 `experiments/ARMORNET_V2_REPORT.md`。

| 子模型 | 参数量 | GFLOPs | 大小(MB) | GPU(ms) | CPU8(ms) | 准确率 |
|---|---:|---:|---:|---:|---:|---|
| 四角点模型 | 791,848 | .5002 | 3.183 | .376 | 1.268 | mean err 3.29px; PCK<5px 81.0% |
| 阵营/类型分类器 | 792,364 | .1876 | 3.185 | .378 | .505 | joint 96.82% (GT角点) / 90.86% (预测角点) |
| 合计 | 1,584,212 | .6878 | 6.368 | .754 | 1.769 | — |

颜色先验：灯条带覆盖率 .3428，99.9%实例>2%命中；mask 占全图 28.1%；top-100 peak recall 73.05% → 只能软先验。
⚠ 所有端到端数字用 GT box oracle 候选范围，未做真正的候选阶段。
