# ArmorNet 阶段 4 报告 — 解耦流水线：颜色/灯条先验 → 四角点模型 → 阵营/类型分类

用户新方向：单模型同时学定位+阵营+类型太吃力，拆成至少两个专用模型：一个只输出四角点，一个分析敌人标号/阵营；并把颜色、灯条信息利用起来（分析颜色 → 颜色做范围框定 → 精确四角点）。
本阶段按此把单模型 ArmorNet 改为三段式流水线，并单独测了颜色先验的可行性。

## 1. 颜色/灯条先验可行性（`armor_color_prior.py`）

对每张图计算无参数的颜色响应：
`excess = max(R - max(G,B), B - max(R,G))`，再乘饱和度/亮度门控。
用 GT 四角点的左右灯条边（kpt 0-1 和 3-2）生成灯条带，在 607 张 val / 1039 个实例上统计：

- 灯条带像素平均覆盖率 **0.3428**（median 0.3279，p10 0.1339）；**99.9% 的实例**其灯条带上有 >2% 像素被颜色能量命中 → 颜色信号确实稳定存在。
- 但阈值 mask 平均占全图 28.1%，很宽 → 只能当**软先验**；不能单独当精确候选。
- 用高斯模糊色能图的 local peak 做候选中心：recall@K = **42.6% (K=20) / 58.7% (K=50) / 73.1% (K=100)**（峰值落入 GT 框）。

结论：颜色灯条是可靠先验，但阈值法 coverage 高、精确候选不足，后续需要学习式 candidate/attention；本阶段以下均用 **GT box 作为 oracle 候选范围**（这一点必须注明）。

## 2. 四角点专用模型（`armor_corner_model.py`）

- 输入：以候选中心为中心、side=1.6×max(bbox_w,bbox_h) 的方形 crop → resize 128×128。
- 输出：8 个 sigmoid 归一化坐标（TL,BL,BR,TR）。
- 结构：5 层 3×3 Conv-BN-ReLU 3→32→64→128→192→256，GAP→FC128→8；**791,848 参数**，0.5002 GFLOPs，3.183 MB。
- 训练：30 epoch，AdamW lr1e-3，batch128, cosine；val best **epoch 20**。
- 验证集（1039 实例）：平均角点误差 **3.29 px 原图**（median 1.82 px），mean crop px 5.95；**PCK<2px 53.1%、<5px 81.0%、<10px 93.7%**；crop 口径 pck5 51.4%、pck10 84.2%。
- 推理延迟：GPU 0.376 ms（median），CPU 8线程 1.268 ms；CPU 1线程 4.754 ms。

## 3. 阵营/类型分类器（`armor_classifier.py`）

- 用四角点做透视变换到 96×64 的矫正 crop；CNN 双头输出 faction 3（0 蓝/1 红/2 其他） + type 9（G,1,2,3,4,5,O,Bs,Bb）。
- **792,364 参数**，0.1876 GFLOPs，3.185 MB；GPU 0.378 ms；CPU8 0.505 ms；CPU1 1.573 ms。
- 25 epoch，best epoch 18。
- 用 **GT 四角点** 矫正：faction top1 **99.13%**，type top1 **97.59%**，joint **96.82%**（other class 76.2%，其余 >99%）。
- 用 **预测四角点** 矫正（端到端）：faction 99.04%，type 91.53%，joint **90.86%**。
- 说明：分类器很强，端到端的损失主要来自四角点误差传播（joint 96.8→90.9%）。

## 4. 汇总

| 模型 | 参数量 | GFLOPs | 大小(MB) | GPU(ms) | CPU8(ms) | 准确率 |
|---|---:|---:|---:|---:|---:|---:|
| 四角点模型 | 791,848 | 0.5002 | 3.183 | 0.376 | 1.268 | mean err 3.29px; PCK<5px 81.0% |
| 阵营/类型分类器 | 792,364 | 0.1876 | 3.185 | 0.378 | 0.505 | joint 96.82% (GT角点) / 90.86% (预测角点) |
| 合计 | 1,584,212 | 0.6878 | 6.368 | 0.754 | 1.769 | — |

对比旧单模型 a02_kd（126,553 参数, 0.251 GFLOPs, 0.562MB, mAP50 .1491）：解耦版总参数 12.5×、GFLOPs 2.7×，但突破了单模型把三类任务混在一起精度低的瓶颈：在 oracle 候选范围下角点 5px 内 81%、分类 joint 90.9%。相对 YOLO26n-pose 基线 2.45M 参数/5.6 GFLOPs 仍小 35%/88%。

## 5. 已有局限 / 下一步

1. 当前全部端到端数字都用了 **GT box (oracle) 候选范围**；颜色先验 top-100 候选中心 recall 只有 73.1%，真正的全自动 candidate 还没做出来 → 下一步学一个 region proposal / 把颜色能量当输入通道，**不能把 oracle 数字当最终系统**。
2. 四角点模型平均误差 3.29px、PCK5 81% 还不是 PnP 级精度，可用 sub-pixel heatmap、refine 或更大 crop/输入。
3. 分类器 other 类 76.2% 偏低（N/P 只有 3.5%）；val 缺 type 6/7，type top1 只覆盖 7 个 type。
4. 与旧单模型 mAP 不同口径：本阶段没有再算 box/pose mAP（无候选框），只报告角点误差和分类 top1；口径需注明。

## 产物

`armor_color_prior.py`, `armor_corner_model.py`, `armor_classifier.py`, `armor_pipeline_eval.py`, `benchmark_decoupled.py`；
`experiments/color_prior_results.json`, `experiments/armor_pipeline_results.json`, `experiments/armor_decoupled_benchmark.json`；
`experiments/armor_corner/{best.pt,train_results.json,train.log}`, `experiments/armor_cls/{best.pt,train_results.json,train.log}`。
