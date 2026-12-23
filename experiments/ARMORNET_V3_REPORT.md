# ArmorNet 阶段 5 报告 — 学习式候选 proposal + 四角点 heatmap/refine 尝试（2026-12-17）

用户要求（m02402）：把颜色能量图作为输入，学习 candidate/proposal；并用 heatmap 或 refine 继续压低四角点误差。
目标：解决阶段 4 最大的两个局限（oracle 候选、角点 3.29px 未到 PnP 精度）。

## 1. 学习式候选 proposal（`armor_proposal_model.py`）

输入 128×128×4（BGR + 第 4 通道为缩放后的 colour_energy），mini U-Net 输出 32×32 中心热图 + 2 通道 size 图。
`ProposalNet` 444,451 参数 / 0.3765 GFLOPs / 1.806 MB；GPU 0.470 ms，CPU 8 线程 1.220 ms。
`build_cache()` → `experiments/armor_proposal/proposal_imgs_{train,val}.npy`（6761/607 × 4×128×128）。
20 epoch，best epoch 12，elapsed 150.5s（`experiments/armor_proposal/{best.pt,train_results.json}`）。

| 方法 | recall@1 | recall@5 | recall@20 | recall@50 | recall@100 |
|---|---:|---:|---:|---:|---:|
| 颜色先验 local peak（阶段4） | — | — | 0.4264 | 0.5871 | 0.7305 |
| 学习式 ProposalNet（best ep12） | 0.4418 | 0.6920 | **0.7113** | 0.7151 | 0.7295 |

结论：**小 K 大幅改善**（top-20 42.6→71.1% = 1.67×；top-50 58.7→71.5%），但 top-100 持平、整体天花板 ~72.9%，
仍有约 27% 对象无 peak → 只解决了一半，不能当完整候选阶段。诊断：训练 loss 降到 .012 后过拟合，val 不再涨。

## 2. 四角点 heatmap 模型（`armor_corner_heatmap.py`）— 失败

CornerHeatmapNet（U-Net，1,307,684 参数 / 3.4045 GFLOPs / 5.264 MB / GPU .825 ms / CPU8 5.643 ms），
128×128 → 4×64×64 heatmap + sub-cell offset；`build_heat_targets` σ=1.5，CenterNet focal + smooth-L1 offset。
15 epoch，训练 485.5s，loss 2.269→2.099 几乎不动；**best epoch 2：mean_corner_err_crop_px 11.83（median 10.31），
mean_orig 6.39px，PCK<5px 61.6%，PCK<10px 81.5%** —— 对比阶段4直接回归 5.95 crop px / 3.29 原图 px / PCK5 81.0% 反而差约 2 倍。
诊断：预测对所有图基本是同一个平均角点（argmax 位置相同），网络停在平均形状的 local optimum（热图负样本极多、损失失衡）。
→ 失败，不采用。档案 `experiments/armor_corner_heatmap/`（best.pt 是 ep2）。

## 3. 四角点局部 patch refine（`armor_corner_refine.py`）— 失败

对阶段4 CornerNet 的每个预测角点取 24×24 patch，CNN 回归 (dx,dy) 残差（±16px tanh），137,754 参数 / 0.0068 GFLOPs /
0.564 MB / GPU .166 ms / CPU8 .118 ms（单 patch）。20 epoch，130.2s，loss 4.69→4.67。
best（ep8）：before mean 5.9479 px → after 5.9497 px（无改善），PCK5 51.40→51.40%。→ 失败，不采用。
数据 `experiments/armor_corner_refine/{preds_{train,val}.npy,train_results.json,best.pt}`。

## 4. 汇总

| 尝试 | 参数量 | GFLOPs | 大小(MB) | GPU(ms) | CPU8(ms) | 结果 |
|---|---:|---:|---:|---:|---:|---|
| learned proposal | 444,451 | .3765 | 1.806 | .470 | 1.220 | recall@20 .7113 (baseline .4264) 但 ceiling 72.9% |
| heatmap corner | 1,307,684 | 3.4045 | 5.264 | .825 | 5.643 | mean err 11.83 crop px（阶段4 5.95）失败 |
| patch refine | 137,754 | .0068 | .564 | .166 | .118 | 5.9479→5.9497 px 无改善 |

**阶段 4 四角点模型（mean 3.29px, PCK5 81.0%）仍是最佳。本轮没有达到精度/召回目标，阶段4 的两个局限仍在。**
下一步建议：把 learned proposal 与颜色先验的候选 union（互补）后再量 recall；heatmap 需更长训练/损失重加权；或训练在 128 crop 上的检测器。

产物: `armor_proposal_model.py`, `armor_corner_heatmap.py`, `armor_corner_refine.py`, `benchmark_stage5.py`,
`experiments/stage5_benchmark.json`, `experiments/armor_proposal/eval_results.json`.
