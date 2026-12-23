# 当前 ArmorNet 架构展示与问题分析（2026-12-17）

当前采用的仍是 **阶段 4 三段式解耦流水线**。阶段 3 的单模型 ArmorNet（a02_kd mAP50 .1491）已弃用；
阶段 5 的 heatmap 四角点、patch refine 均失败，未进入主流程。

## 1. 实际数据流

```text
BGR 图像
  │
  ├─[A 候选生成] 颜色能量 E = max(R−max(G,B), B−max(R,G)) → 阈值 mask → 高斯 blur → local peaks → top-K 中心
  │      颜色先验: recall@20 .4264 | @50 .5871 | @100 .7305 (K=100 时每图 100 个 peak ≈ 58 个候选/GT)
  │      学习式 ProposalNet（阶段5）: recall@20 .7113 | @50 .7151 | @100 .7295，天花板仍 72.9%
  │
  │  ⚠ 以下是 oracle 路径：crop 直接由 GT bbox 中心 + side=1.6×max(w,h) 得到，不经过 A
  ▼
[B 四角点 CornerNet] 128×128 crop → Conv 3→32→64→128→192→256 → GAP → FC128 → 8 sigmoid (TL,BL,BR,TR)
   791,848 params | .5002 GFLOPs | 3.183 MB | GPU .376ms | CPU8 1.268ms
   mean 3.29px(原图) median 1.82 | PCK2 53.1% | PCK5 81.0% | PCK10 93.7% (crop mean 5.95px)
  ▼ 预测四角点（不再用 GT 角点）
[C 阵营/类型分类器] 按四角点透视矫正到 96×64 → 双头 CNN → faction 3(蓝/红/其他) + type 9
   792,364 params | .1876 GFLOPs | 3.185 MB | GPU .378ms | CPU8 .505ms
   GT角点 joint 96.82% → 预测角点 joint 90.86% (faction 99.04%, type 91.53%)
```

总：1,584,212 params | .6878 GFLOPs | 6.368 MB | GPU .754ms | CPU8 1.769ms（不含候选阶段）。

## 2. 阶段 5 的失败记录（未采用）

- 四角点 heatmap 模型 `armor_corner_heatmap.py`: 1,307,684 params / 3.4045 GF / 5.264 MB, 15ep，best ep2 mean 11.83 crop px（阶段4 5.95）→ 差 2×，预测塌缩成同一平均角点。
- 局部 patch refine `armor_corner_refine.py`: 137,754 params, 20ep，5.9479→5.9497px，无改善。
- 学习式 proposal 是部分成功：低 K 大幅改善（top20 42.6→71.1%），但 top100 仍 72.95%（无提升）。

## 3. 问题（按影响排序）

1. **候选阶段没闭环（最大问题）**：阶段4所有准确率全部是 **GT box oracle 候选范围** 下的结果——不是端到端。
   颜色先验 top100 的实例级 recall 只有 73.05% → 即使后面全对，召回上限也只有 73%，其余 27% 完全进不了后两段；
   而且只有中心、没有预测的 crop size（stage4 crop 的 side 来自 GT bbox 的 max(w,h)），无法直接接 CornerNet。
   学习式 proposal 只把 top20 从 42.6→71.1%，top100 不升，约 27% 漏检天花板没破（且未计 false positive、未量 size）。
   乐观上限：0.731 × 0.909（预测角点分类 joint）≈ **66% 端到端**，实际会更低。
2. **四角点误差是第二瓶颈**：mean 3.29px、median 1.82，但 PCK2 只有 53.1%、PCK5 81.0% → 还不到 PnP 级；
   分类器 GT角点 96.82% → 预测角点 90.86% 的 −5.96pp 就是四角点误差传导的代价。分类器本身不是瓶颈。
3. **阶段5的两个失败都像训练/优化问题而不是容量问题**：heatmap loss 2.269→2.099 几乎不动、所有图输出同一组平均角点（local optimum）；
   patch refine loss 4.69→4.67，输出不动 → 局部残差没学出来（或输入/尺度不对）。
4. **数据与评测口径**：数据集 6761 train/607 val, 11236 instances；阵营 B6070 R4769 N368 P29 → 蓝红96.5%、其他3.5%；
   val 缺 type6/7；分类 other 类仅76.2%。另外没有统一端到端成功阈值/端到端测试，stage4 是像素/分类两种口径、无 mAP。

**建议讨论顺序**：先补端到端评估（候选 recall × 四角点 × 分类 的漏斗），再决定是攻候选召回（27% 漏）还是四角点 5px 的 19% 尾巴。
