# RoboMaster 2026 装甲板视觉识别项目 — 交接文档

> 文档日期：2026-12-23
> 适用对象：接手本项目的下一位开发者
> 一句话现状：已建立 2026 赛季老式装甲板四角点数据集与完整评测链路，验证了 YOLO26n-pose 端到端基线（mAP50 ≈ 0.798）与宽度缩放轻量化（0.75 宽更优），并系统探索了「轻量级级联流水线」路线；级联路线端到端成功率最高仅 **18.86%（PCK5）/ 52.36%（PCK10）**，瓶颈锁定在候选 crop 与角点定位的耦合误差。下一步建议回到端到端直接输出四角点的轻量架构。

---

## 0. 任务背景与约束

- 目标场景：RoboMaster 2026 赛季真实图传视角下的**装甲板检测 + 四角点定位**，用于后续 PnP 解算与自瞄。
- **装甲板样式**：必须是 2026 赛季及之前的「老式装甲板」（2027 赛季装甲板外观改变，且 2027 尚未开赛、无真实数据，故不采集/不使用 2027 数据）。
- 硬件目标：嵌入式 CPU 实时推理（RK3576 类平台），因此关注参数量、GFLOPs、ONNX/CPU 延迟，而不仅是 GPU mAP。
- 起点说明：项目最初计划使用「已训练好的 YOLO5 权重」迁移到 YOLO26n；实际执行中采用的是 Ultralytics 官方 **COCO 预训练 `yolo26n-pose.pt`**，并以此作为所有端到端基线的起点。若手头确有 YOLO5 装甲板权重，可在本项目的 `data/` + `datasets/armor26/data.yaml` 上按第 6 节流程重新微调迁移。
- 论文阅读（关键点回归 5 篇清单）已列出但**尚未开始精读**，见 `experiments/ARCHITECTURE_REVIEW.md` 与第 7 节。

---

## 1. 数据来源、许可与下载方式

所有数据均为公开真实比赛/训练视角数据，下载于 2026-12-17。

| 数据集 | 本地路径 | 内容 | 来源与下载 |
|---|---|---|---|
| **TAber-W / RobomasterDataset** | `data/yolo_四点格式/`（115 MB） | 2026 赛季真实视角，inside_record_group_1/2、outside_record_group_1，四点标注（类别 + 左上/左下/右下/右上归一化坐标），36 类 | GitHub `TAber-W/RobomasterDataset`，仓库更新 2026-11-20；下载 `https://codeload.github.com/TAber-W/RobomasterDataset/tar.gz/refs/heads/main`（经 `gh-proxy.com` 加速） |
| **HaoqinHong / GKD-RoboMaster-Five-Point-Dataset** | `data/GKD_FivePoint/`（1.4 GB） | 2023 赛季西南大学 GKD 战队真实比赛视角，**6104 图 + 6104 标签**，5497 train + 607 test，五点/四点标注 | GitHub `HaoqinHong/GKD-RoboMaster-Five-Point-Dataset`，下载 `https://codeload.github.com/HaoqinHong/GKD-RoboMaster-Five-Point-Dataset/tar.gz/refs/heads/master`（1.23 GB 压缩包，经 `gh-proxy.com`） |
| Kaggle `ethan6666a/robomaster` | **未落盘** | 1.61 GB / 4064 图，2025/2026 风格，6 类，CC0 | 仅通过 Kaggle API 取到标签与文件清单（原在 `data_downloads/kaggle_*`，已清理），单连接 ~170 KB/s 故图像未下载 |

**类别定义（TAber 上交标注软件，36 类 = 4 颜色 × 9 贴纸）**：完整编号表见 `data/README.md`。颜色 B/R/N/P（蓝/红/熄灭/紫）× 贴纸 G/1/2/3/4/5/O/Bs/Bb（哨兵/1~5 号/前哨站/基地/基地大装甲），编号：B=0–8、R=9–17、N=18–26、P=27–35。

**训练集构造（`prepare_dataset.py`）**：
- 将 TAber 四点格式与 GKD 五点格式统一转换为 YOLO-pose 标签：`cls cx cy w h x1 y1 x2 y2 x3 y3 x4 y4`（13 列，归一化），四点顺序 **TL → BL → BR → TR**（与 `datasets/armor26/data.yaml` 中 `kpt_shape: [4, 2]`、`flip_idx: [3, 2, 1, 0]` 一致）。
- 输出 `datasets/armor26/`：
  - `train/`：6761 图 / 11236 个装甲板实例（TAber 全部 + GKD train）
  - `val/`：607 图 / 1039 个实例（GKD test，固定评测集）
  - `data.yaml`：`nc: 36`，`names` 为 36 类，关键点 4 个。
- 评测口径统一在 `datasets/armor26/val` 上，所有实验数字可直接横向对比。

---

## 2. 运行环境与依赖

- 机器：Ubuntu + NVIDIA RTX 2080 Ti（22528 MiB），Driver 580.196.07，CUDA 13.0，14 核 CPU；GPU 可用时训练/评测走 CUDA，部分实验因内核升级掉驱动而回退 CPU（`torch.set_num_threads(14)`）。
- Python 环境：系统 `/usr/bin/python3` 为 Python 3.14.4（externally-managed，**无 torch**）；项目 venv 建在 **`/tmp/yolo26env`**（刻意放在工作区外，避免本地镜像自动同步约 3 GB 的 venv）：
  ```bash
  python3 -m venv /tmp/yolo26env
  /tmp/yolo26env/bin/pip install torch==2.15.0 ultralytics==8.4.243
  /tmp/yolo26env/bin/pip install onnx onnxruntime
  /tmp/yolo26env/bin/pip install torch-pruning==1.6.1 pyyaml==6.0.5
  ```
  实际版本：`torch 2.15.0+cu132`、`ultralytics 8.4.243`、`pyyaml 6.0.5`；所有 ultralytics 相关脚本使用 `/tmp/yolo26env/bin/python` 运行。
  **重要（2026-12-23 实测）**：`/tmp` 不持久，主机重启后 `/tmp/yolo26env` 已消失，需按上述命令重建才能跑 `train_baseline.py` / `prune_width.py` 等 ultralytics 脚本。自带的 `/home/ubuntu/anaconda3/bin/python` 可直接用（torch 2.13.0+cu130、CUDA 可用、cv2 5.1.0、numpy 2.3.5、onnxruntime 1.26.0、scipy 1.16.3、matplotlib 3.10.6、pyyaml 6.0.3），但**缺少 `ultralytics`、`onnx`、`torch_pruning`**，可在该环境补装或重建 `/tmp/yolo26env`。
- **内核升级后 GPU 消失的已知坑**：`unattended-upgrades` 升级到内核 `7.0.0-48-generic` 后 nvidia 模块未自动编译，`nvidia-smi` 报 `No devices`。修复命令（详见 `GPU_AFTER_REBOOT_DIAGNOSIS.md`）：
  ```bash
  sudo apt-get install -y linux-modules-nvidia-580-open-7.0.0-48-generic
  sudo modprobe nvidia
  ```
- 注意：换机器/重启后需先确认 `/tmp/yolo26env` 是否仍在（`/tmp` 不持久），不在则按上面命令重建；`yolo26n-pose.pt` 在工作区根目录（7.6 MB，可直接复用或重新下载）。

---

## 3. 技术架构演进（做到了什么、怎么做到的）

### 阶段 0/1：YOLO26n-pose 端到端基线（参考上界）
- 脚本：`train_baseline.py`；配置：YOLO26n-pose，640 输入，36 类 + 4 关键点，150 epoch，COCO 预训练 `yolo26n-pose.pt`。
- 结果（`experiments/BASELINE_REPORT.md`、`experiments/final_results.json`）：**mAP50 0.7973，pose mAP50 0.7977**，2,453,784 参数，5.6 GFLOPs，5.893 MB，融合后 GPU 2.684 ms；CPU ONNX 端到端约 9.17 ms。
- 结论：精度足够高，但 2.45 M 参数 / 5.6 GF / 5.62 MB 对嵌入式 CPU 偏重 → 后续两条线：**轻量化该模型** 与 **重新设计轻量模型**。

### 阶段 2：轻量化尝试（宽度缩放成功、torch-pruning 放弃）
- 先尝试 `torch-pruning==1.6.1` 结构化剪枝（`prune_model.py` 等），修复了 YOLO `_predict_once` 动态控制流导致的 DepGraph 追踪、BNScalePruner 卡死、一次删多索引爆炸等问题后，仍因 **PyTorch 2.15 + ultralytics 8.4.243 下 YOLO26 的 C3k2/C2PSA 图上 split 尺寸推断错误导致 forward 通道失配**而放弃。
- 改用「宽度缩放 + 从头训练」：`prune_width.py` 生成 `yolo26n-pose_w75.yaml` / `yolo26n-pose_w50.yaml`（缩放 YAML `scales['n'][1]`），150 epoch 从头训练（`experiments/EXPERIMENT_REPORT.md`、`results_table.json`、`cpu_benchmark.json`）：

| 模型 | 权重大小 | 参数 | GFLOPs | GPU ms | mAP50 | pose mAP50 |
|---|---:|---:|---:|---:|---:|---:|
| baseline (w1.0) | 5.893 MB | 2,453,784 | 5.6 | 2.684 | 0.7973 | 0.7977 |
| **p_w75 (w0.75)** | **3.693 MB** | **1,416,310** | **3.4** | **2.335** | **0.8269** | **0.8284** |
| p_w50 (w0.50) | 2.096 MB | 664,964 | 1.6 | 2.203 | 0.6768 | 0.6783 |

- 结论：**w0.75 是最佳权衡**（体积 −37%、参数 −42%、FLOPs −39%、延迟 −13%，精度反升 +2.96pp）；w0.50 过度裁剪掉点 −12pp。

### 阶段 3：ArmorNet 单模型热图 + 蒸馏（精度不足，弃用）
- `armornet_model.py`（CenterNet 风格，126,553 参数 / 0.251 GF / 0.562 MB / CPU 2.47 ms），配合教师蒸馏 `armornet_distill.py`、`armornet_kd.py`。
- 结果（`experiments/ARMORNET_REPORT.md`、`ARMORNET_V2_REPORT.md`、`ARMORNET_V3_REPORT.md`）：mAP50 仅 0.0555 → 0.1491；极度轻量但检测精度远低于 YOLO 基线，弃用。

### 阶段 4–11：解耦三段式轻量流水线（当前主探索路线）
架构（`experiments/ARMORNET_FUNNEL_REPORT.md`、`ARCHITECTURE_REVIEW.md`）：
1. **颜色能量先验 / ProposalNet**：用 BGR + 颜色通道能量图（4 输入通道）生成候选框，轻量化 CNN 直接回归候选中心与尺寸 `armor_proposal_train.py` / `armor_proposal_color_train.py`；
2. **CornerNet 角点回归**：对每个候选 crop 预测 4 个角点热图/坐标，输出四角点 `armor_corner_train.py`；
3. **96×64 透视矫正分类器**：把四角点 warp 成正视图后分类（隶属哪一类装甲板）`armor_cls_train.py`。

关键实验与结果（全部在 `datasets/armor26/val`，607 图 / 1039 实例）：

| 阶段 | 内容 | 关键指标 | 报告 |
|---|---|---|---|
| 4 | 颜色先验 + GT crop oracle | oracle 3.29 px / PCK5 81.0% / 分类 joint 90.86% / oracle 成功 75.55% | `ARMORNET_REPORT.md` |
| 5 | ProposalNet 128 输入（444,451 参数，CPU 1.275 ms） | recall@1/5/20/50/100 = .4418/.6920/**.7113**/.7151/.7295（best ep12） | `EXPERIMENT_REPORT.md` |
| 6 | 端到端漏斗评估 | 1039 → 命中 739 (71.13%) → corner PCK5 57 (5.49%) → 分类联合正确 **47 (4.52%)** | `ARMORNET_FUNNEL_REPORT.md` |
| 7 | 颜色软标记 λ=2.0 | recall@20 +0.96pp | `ARMORNET_COLOR_MARKER_REPORT.md` |
| 8 | 5 种候选 crop 鲁棒性修法 | 全部失败（最好 13.0745→12.4315 px，oracle 反从 5.95 恶化到 7.18） | `ARMORNET_ROBUST_REPORT.md` |
| 9 | ProposalNet 分辨率 128→192→256 / 增广 / 外部数据 | 256：recall@20 **.9663**、CPU 4.117 ms；增广负收益（.6102）；TAber +128 图仅 +1.06pp | `PROPOSAL_IMPROVE_REPORT.md` |
| 10 | 256 候选 + CornerNet 微调 | 端到端 **18.86%（PCK5）/ 52.36%（PCK10）**，mean 9.319 px，196/1039 成功 | `ARMORNET_CORNER_256_REPORT.md` |
| 11 | CornerNet 从随机初始化全量重训 30 ep | 18.19% / 51.01%，mean 9.185 px，**不如 Stage10 微调** | `ARMORNET_SCRATCH_REPORT.md` |

---

## 4. 当前瓶颈（最重要）

1. **候选阶段已经基本解决**：ProposalNet 升到 256 后 top-20 recall 达 **96.63%**，候选不是主要矛盾；代价是 CPU 前向 1.275 → 4.117 ms（3.2×）。
2. **真正的断点是候选 crop 与角点回归的耦合误差**：
   - 消融（`ARMORNET_FUNNEL_REPORT.md`）显示：GT 中心 + GT 尺寸 → 4.00 px / PCK5 74.4%；GT 中心 + 预测尺寸 → 10.21 px / 32.2%；预测中心 + GT 尺寸 → 9.06 px / 20.8%；预测中心 + 预测尺寸 → **13.07 px / 7.7%**。
   - 即候选中心偏移（128 下 median 6.89 px、p90 12.18 px）与尺寸偏差叠加，使 CornerNet 在「完美居中 GT crop」与「带偏移的真实候选 crop」之间分布严重不一致。
   - 256 候选把中心误差降到 median 3.77 px，但端到端仍只有 18.86% PCK5（命中候选的 PCK5 约 23.21%），说明**即便中心更准，角点回归本身仍不鲁棒**。
3. **五种修法全部失败**（`ARMORNET_ROBUST_REPORT.md`）：training-free recenter、候选分布 jitter（on-the-fly / 预计算 bank）、用真实 train 候选训练、CoordConv (+2 坐标通道)——最好仅 −0.64 px 且 oracle 精度恶化。Stage11 从零重训也不如微调，说明**不是优化或初始化问题，而是「crop 中心当绝对中心」这一参数化/训练分布本身有缺陷**。
4. **模型选型两难**：
   - YOLO26n-pose 端到端 mAP50 0.798（高），但 2.45 M / 5.6 GF / 5.62 MB / CPU 9.17 ms（重）；
   - 级联流水线参数极小（ProposalNet 444 K + CornerNet 792 K + 分类器 792 K），但端到端 18.86% PCK5 远不可用；
   - 轻量单模型 ArmorNet 126 K 参数精度仅 0.149。
5. **数据补充受限**：Kaggle 1.61 GB / 4064 图下载速度 ~170 KB/s 未完成；外部 TAber 旧数据 1264 图仅带来 +1.06pp。后续可考虑用 YOLO26n-pose 教师对 2026 视频/无标注图自动打标扩充训练集。

---

## 5. 如何复现现有结果

```bash
# 1. 环境（若 /tmp/yolo26env 不存在）
python3 -m venv /tmp/yolo26env
/tmp/yolo26env/bin/pip install torch==2.15.0 ultralytics==8.4.243 onnx onnxruntime torch-pruning==1.6.1 pyyaml==6.0.5

# 2. 数据（data/ 已在仓库中；若需从源头重建）
#    TAber-W/RobomasterDataset 与 HaoqinHong/GKD-RoboMaster-Five-Point-Dataset
#    解压到 data/yolo_四点格式 与 data/GKD_FivePoint
/tmp/yolo26env/bin/python prepare_dataset.py        # 生成 datasets/armor26/{train,val,data.yaml}

# 3. 端到端基线（YOLO26n-pose，150ep）
/tmp/yolo26env/bin/python train_baseline.py          # 权重初始 yolo26n-pose.pt（根目录）

# 4. 宽度缩放轻量化（p_w75 / p_w50，各 150ep）
/tmp/yolo26env/bin/python prune_width.py --width-factor 0.75 --epochs 150 --exp-id p_w75
/tmp/yolo26env/bin/python prune_width.py --width-factor 0.50 --epochs 150 --exp-id p_w50
/tmp/yolo26env/bin/python collect_metrics.py         # 汇总体积/参数/GFLOPs/延迟/mAP

# 5. 级联流水线（按阶段顺序，详细参数见各报告）
/tmp/yolo26env/bin/python armor_proposal_train.py    # ProposalNet 128（或 --res 192/256）
/tmp/yolo26env/bin/python armor_corner_train.py      # CornerNet 128 crop
/tmp/yolo26env/bin/python armor_cls_train.py         # 96×64 分类器
/tmp/yolo26env/bin/python armor_funnel_eval.py       # 端到端漏斗评估
```

所有训练/评估报告、汇总 JSON 与 best.pt 均在 `experiments/<exp_id>/`；总览见 `experiments/EXPERIMENT_REPORT.md`、`experiments/final_results.json`、`experiments/results_table.json`。各实验脚本头部注释给出具体 CLI 参数。

---

## 6. 文件导航与清理记录

- **根目录脚本**：`prepare_dataset.py`（数据转换）、`train_baseline.py`（基线）、`prune_width.py` / `prune_model.py`（轻量化）、`collect_metrics.py`（指标汇总）、`armornet_*.py` / `armor_corner_*.py` / `armor_proposal_*.py` / `armor_cls_*.py` / `armor_funnel_eval.py`（流水线各阶段）、`benchmark*.py` / `onnx_infer_demo.py`（部署评测）。
- **数据**：`data/`（原始公开数据集）、`datasets/armor26/`（统一格式训练/验证集）。
- **实验**：`experiments/`（9 GB，含 14 份报告、结果 JSON、各阶段权重与日志；`armor_corner_robust/` 3.5 GB、`armor_proposal_res256/` 1.9 GB、`armor_proposal_res192/` 1.1 GB 等失败实验产物可按需清理）。
- **已清理**：`data_downloads/`（229 MB 下载临时目录，含重复的 `taber_robomasterdataset.zip` + `RobomasterDataset-main`，已核实与 `data/yolo_四点格式` 完全一致，以及未使用的 Kaggle 标签/清单碎片）；根目录 `training.pid`、残留 `.tmp` 与 `train_baseline.log` 等临时文件按 `.gitignore` 不上传。
- **.gitignore**：排除 `data/`、`datasets/`、`data_downloads/`、`experiments/*/weights/`、`*.pt`、`*.onnx`、日志、临时文件、venv、`__pycache__`；仅保留源码、配置、报告与 `.md` 文档（按实际需要调整，若需把 `yolo26n-pose.pt` 一起上传请从忽略项中移除）。

---

## 7. 建议的下一步（交接给下一位）

1. **优先方向：回到端到端直接输出四角点**，参考关键点回归经典论文（DeepPose / EAST / CornerNet / CenterNet / YOLO-Pose），设计比 YOLO26n-pose 更轻、但保留「检测头直出 4 个角点坐标」的架构，避免级联 crop 误差累积。这是当前唯一有把握同时满足精度与 CPU 实时性的思路。
2. 若继续级联路线，须改掉「crop 中心当绝对中心」的参数化（例如候选中心亚像素定位 / 热图局部 centroid + 偏移回归 / 从完整候选区域学习角点），单纯改数据增广或加坐标通道已证实无效。
3. 扩充 2026 赛季真实数据：用已训练好的 YOLO26n-pose（mAP50 0.798）对 2026 视频帧自动打标，再人工抽检；Kaggle 4064 图可低速 mirror。
4. 论文精读清单见第 0 节 / `experiments/ARCHITECTURE_REVIEW.md`（尚未开始读正文）；交接完成后再继续。
