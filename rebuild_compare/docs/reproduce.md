# 四路线复现指南

[返回说明](../README.md) · [实验报告](../REPORT.md) · [RK3576 五路回放](rk3576.md)

所有命令均从仓库根目录执行。`python` 表示已有的 Python 环境。原实验使用 Python 3.11、PyTorch 2.2.1+cu121、Ultralytics 8.4.243、OpenVINO 2024.6.0、NumPy 1.24.4 和 OpenCV 4.10.0。版本见 [训练依赖](../requirements.txt) 与 [回放依赖](../requirements-runtime.txt)。脚本不会自动安装软件或下载权重。训练中的大块缓存和混合精度按原 GPU 环境设计，板端只运行回放。

## 1. 只查结果

```bash
python -B -m rebuild_compare --help
python -B -m rebuild_compare audit
```

`audit` 仅用标准库检查全类别和队内评分表、模型清单、卷积量及逐轮计时。该步骤不读取本地模型、原图或逐帧预测。可在本地浏览器直接打开 [Compare.html](../Compare.html)。有训练环境时，可进一步用 `python -B -m unittest discover -s rebuild_compare/tests -v` 测试几何、四条路线前向及接口。

## 2. 已有本地模型时复测

路径在 [paths.py](../paths.py) 中统一配置。默认值可被同名环境变量覆盖。下表的 `RM_SOURCE` 默认为仓库根，`RM_WORK` 默认为 `rebuild_compare/work`。

| 环境变量 | 默认位置或意义 |
| --- | --- |
| `RM_SOURCE` | 提供 `data/`、`data_downloads/`、`datasets/` 和历史 `runs/p34/` 的项目根 |
| `RM_WORK` | 新生成的缓存、训练记录、权重、推理图与评分表目录 |
| `RM_DATA` | `RM_SOURCE/datasets/armor26`，含 `images`、`labels`、`data.yaml` |
| `RM_NATIVE` | `RM_SOURCE/runs/p34/native`，含各原图验证组 |
| `RM_TEAM_ASSETS` | `RM_WORK/reference`，放置 `yolov5.xml` 与同名 `.bin` |
| `RM_REFERENCE_DIR` | `RM_SOURCE/runs/p34/deploy`，放置缩宽 v5 与同任务 YOLO26 参考模型 |
| `RM_GRAPHS` | `RM_WORK/graphs`，实验 ONNX 和 `quality.npz` 的读写位置 |
| `RM_WEIGHTS` | `RM_WORK/weights`，PyTorch 参数的读写位置 |
| `RM_TEACHER` | `RM_SOURCE/runs/p34/w75_e20_s0/weights/best.pt`，只用于路线 A |
| `RM_TEACHER_SHA256` | 默认锁定原 20 轮教师。自行训练时显式指定新文件的校验值 |

### 仅复跑全向候选

需要 `u_prop.onnx`、`c_fine.onnx`、`shape_cls.onnx`、`quality.npz` 和带标注的全向原图组。复跑全部工作点需要其他组。`team_eval` 默认同时评估主路与全向。

```bash
python -B -m rebuild_compare assets u
python -B -m rebuild_compare verify_runtime --tags q_u_shape_fine_g25_k5 --groups mixed_armor_640 --threshold 0.01
python -B -m rebuild_compare scorecard
```

`verify_runtime` 的 0.01 为保存检测时的下限，`scorecard` 从已保存结果计算 0.25、0.70 和 0.80 等工作点。该组合在全向 0.80 的归档命中为 497/553，小目标 249/270。命令会按需为原图创建轻量标签缓存。模型或图像集发生变化时应使用新 `RM_WORK`，避免混用旧预测。

### 加入队内参考模型

另需原 v5 与缩宽 v5 的 XML 和 BIN。后者文件名为 `v5_slim80ft_480x640.xml`、`v5_slim80ft_480x640.bin`。二者来自已有部署产物，四路线训练脚本不生成这两套模型。

```bash
python -B -m rebuild_compare assets board
python -B -m rebuild_compare team_eval --tags v5 slim q_u_shape_fine_g25_k5
python -B -m rebuild_compare port_test q_u_shape_fine_g25_k5
python -B -m rebuild_compare scorecard
```

新表写入 `RM_WORK/scores.csv` 和 `RM_WORK/team_scores.csv`。本次按队内规则复跑，三者在主路分别命中 154、154、142 个，全向分别命中 165、166、184 个。`port_test` 用主路和全向各 19 张原图核对适配器与紧凑输出。计时另见 [板端说明](rk3576.md)。

`assets` 默认为哈希核对。用 `assets graphs` 核对 28 个 ONNX 与置信度参数，用 `assets weights` 核对教师与 21 份权重，用 `assets all` 核对 58 个文件。`assets reference` 还需要 `m_480x640_trained.onnx`、`n_480x640_trained.onnx` 和 `w75_480x640_trained.onnx`。自训产物可以用 `--existence-only` 仅检查文件是否齐全，新结果应单独记录。

## 3. 从公开图像准备数据

复用已有数据时跳过对应的转换命令。数据不随 Git 上传。请按数据发布者的使用条件取得本地文件，来源与字段说明可查 [原项目交接](../../HANDOFF.md)、[TAber](https://github.com/TAber-W/RobomasterDataset)、[GKD](https://github.com/HaoqinHong/GKD-RoboMaster-Five-Point-Dataset) 和 [rmcv/armor 数据卡](https://huggingface.co/datasets/rmcv/armor)。本次使用公开组做研究验证，未附带队内相机画面。

```text
RM_SOURCE/
├── data/
│   ├── yolo_四点格式/
│   │   ├── outside_record_group_1/{images,labels}
│   │   ├── inside_record_group_1/{images,labels}
│   │   └── inside_record_group_2/{images,labels}
│   └── GKD_FivePoint/
│       ├── _train/{images,labels}
│       └── _test/{images,labels}
└── data_downloads/
    ├── qdu_damo.tar
    └── mixed_armor.tar
```

```bash
python -B -m rebuild_compare convert
python -B -m rebuild_compare native
```

- `convert` 使用 [原始转换函数](../../prepare_dataset.py)，按原划分将 9 列四角点标签转成 13 列 pose 标签，自动映射源目录。输出目录须为空。图片优先使用硬链接，请将原图视为只读。
- `native` 按 [数据清单](../results/datasets.json) 校验两个 TAR 的 SHA-256，仅读取预定画幅，跳过与训练集、验证集和已选回放图片字节完全相同的图。输出目录也须为空。该命令用到 Python 3.11 的 `hashlib.file_digest`。
- 每个原图组使用 `组名/images/val/*.jpg`、`组名/labels/val/*.txt` 和可选的 `组名/ignore/val/*.json`。类别编号为颜色序号 × 9 加贴纸序号。颜色为 B、R、N、P，贴纸为 G、1、2、3、4、5、O、Bs、Bb。四点顺序为左上、左下、右下、右上。

| 组名 | 张数 | 目标数 | 用途 |
| --- | ---: | ---: | --- |
| `train` | 6,761 | 11,236 | TAber 三组与 GKD 训练集 |
| `val` | 607 | 1,039 | GKD 留出集，用于开发和阈值选择 |
| `mixed_armor_1440` | 867 | 978 | 主路同画幅 1440×1080 |
| `mixed_armor_640` | 453 | 553 | 全向同画幅 640×480，已排除 242 张重复训练图 |
| `qdu_damo_1440` | 404 | 539 | 单类小目标对照，另有 481 个忽略区 |

## 4. 从头复现训练

重新训练前将 `RM_WORK` 设成独立的新目录。`RM_GRAPHS` 和 `RM_WEIGHTS` 如曾指向归档文件，请移除这两个覆盖项或指向新的空目录。导出和训练会写同名文件。`prepare` 与 `wide_cache` 会产生数 GB 的数组。训练与回放分开，按需执行所选路线。下列命令与原记录顺序相同，主要网络随机种子固定，GPU 和库版本变化仍会影响结果。

### 公共数据和几何审计

```bash
python -B -m rebuild_compare geometry_audit
python -B -m rebuild_compare prepare
python -B -m rebuild_compare wide_cache
```

没有原图对照组时可先运行 `python -B -m rebuild_compare prepare --groups train val`。整套评估仍需要相应原图与标注。

### A · 分层蒸馏

使用已核验的本地 w75 时可直接运行 `a_train`。如需重建教师，在训练数据准备好后运行 `python -B -m rebuild_compare teacher --device 0`。该命令按相同优化器、增强、20 轮和种子 0 训练并打印新权重路径及 SHA-256。只加载来源可信的模型，核对后设置 `RM_TEACHER` 和 `RM_TEACHER_SHA256`。新训练的教师必须配套重新蒸馏。归档 A 只包含替换块，无法脱离原教师独立还原。

可选的 `a_verify` 还需要与教师对应的 `RM_REFERENCE_DIR/w75_kpt_480x640_trained.onnx`。它只验证原教师的角点头与导出输出是否一致。

```bash
python -B -m rebuild_compare a_verify
python -B -m rebuild_compare a_train --n 2048 --epochs 35
```

### B · 标签与卷积消融

```bash
python -B -m rebuild_compare b_train --epochs 24
python -B -m rebuild_compare b_wide --epochs 14
```

### C · 修正裁剪、空间角点头和分类上下文

```bash
python -B -m rebuild_compare proposal --epochs 20
python -B -m rebuild_compare c_cache
python -B -m rebuild_compare c_train --epochs 14
python -B -m rebuild_compare c_eval --groups val
python -B -m rebuild_compare tiny --epochs 28
python -B -m rebuild_compare t_eval --groups val --zooms 1.0 1.25 1.5 --cross
python -B -m rebuild_compare t_eval --groups mixed_armor_1440 mixed_armor_640
python -B -m rebuild_compare context_cls --epochs 40
```

`c_train --epochs 14` 对原版和修正版角点各训练 14 轮，空间头和分类器各 28 轮。`t_eval` 生成后续分类交叉试验所需的候选缓存。

### D · 独立主干

```bash
python -B -m rebuild_compare check_d
python -B -m rebuild_compare independent --epochs 32 --batch 48
```

`check_d` 在 CPU 上检查两个分辨率的张量、参数、梯度和填充。独立构思任务只给出识别对象、RK3576 CPU、五路帧率和输出约定。训练和评估仍使用与其他路线一致的数据及指标。

### 原图测评、RGB 主干和导出

```bash
python -B -m rebuild_compare native_eval --tags a_w75 a_5 a_45 b_stale b_fixed b_detail b_wide b_sep d
python -B -m rebuild_compare u_train --epochs 35 --batch 80
python -B -m rebuild_compare export_lab a_w75 a_5 a_45 a_5_port a_45_port b_stale b_fixed b_fixed_port b_detail b_wide b_sep b_sep_port c_proposal c_old c_fixed c_spatial c_cls t_prop t_cls ctx_cls reb_cls u_prop d_640 d_320 d_320_port
python -B -m rebuild_compare marker_train --epochs 18
python -B -m rebuild_compare spatial_fine --epochs 22
python -B -m rebuild_compare fit_quality
```

`u_train` 从轻量四通道候选网络迁移到 RGB。`marker_train` 和 `spatial_fine` 会额外导出贴纸分类与角点模型。`fit_quality` 在训练集候选上拟合最终逻辑回归，依赖 `c_spatial.onnx` 与 `ctx_cls.onnx`。若只复原自有四路线，以上步骤不需要 v5 模型。

## 5. 复现对照表与计时

以下是使用完整本地参考资产时的命令。缺少某个模型时只传入已有标签。`scorecard` 对不存在的预测组跳过。`m26`、`n26` 和 `w75` 的原始精度来自 `RM_SOURCE/runs/p34/compare/<组名>/frames/` 的历史预测和同级 `*.metrics.json`，原验证集目录名用 `gkd`。这些文件不在 Git 中，缺少时可直接查看 [归档评分表](../results/scores.csv)，不会生成伪造的参考行。

```bash
python -B -m rebuild_compare cross --tags d b_fixed a_5 --threshold 0.25
python -B -m rebuild_compare verify_runtime --tags t_ctx_k5 t_k5 t_reb_k5 v5 slim --groups val mixed_armor_1440 mixed_armor_640 qdu_damo_1440 --threshold 0.25
python -B -m rebuild_compare verify_runtime --tags q_ref_d q_ref_b_fixed q_t_ctx_k5 u_ctx_k5 q_u_ctx_k5 q_u_flip_k5 q_u_shape_k5 q_u_shape_fine_k5 q_u_shape_g25_k5 q_u_shape_fine_g25_k5 --groups val mixed_armor_1440 mixed_armor_640 qdu_damo_1440 --threshold 0.01
python -B -m rebuild_compare team_eval --tags v5 slim t_ctx_k5 q_ref_d q_ref_b_fixed q_t_ctx_k5 q_u_ctx_k5 u_ctx_k5 q_u_flip_k5 q_u_shape_k5 q_u_shape_fine_k5 q_u_shape_g25_k5 q_u_shape_fine_g25_k5
python -B -m rebuild_compare sweep
python -B -m rebuild_compare port_test t_ctx_k5 u_ctx_k5 q_ref_b_fixed q_ref_d q_t_ctx_k5 q_u_ctx_k5 ref_a_5 q_u_shape_g25_k5 q_u_shape_fine_g25_k5
python -B -m rebuild_compare scorecard
python -B -m rebuild_compare diagnostic
python -B -m rebuild_compare paired
```

`paired` 读取原始 `mixed_armor.tar` 来恢复序列并对同帧目标配对。`diagnostic` 还依赖前面训练、候选与分类回放生成的缓存。`timings` 汇总完整的单路和五路记录、参考图以及全向调用次数，下面的输出路径按默认 `RM_WORK` 编写。使用自定义目录时同步修改 `--out`。

```bash
python -B -m rebuild_compare stages --models c_k5 t_k5 t_ctx_k5 q_u_shape_fine_g25_k5 --iters 60 --threshold 0.25 --out rebuild_compare/work/stages.json
python -B -m rebuild_compare board_bench --models v5 slim m26 n26 w75 a_w75 a_5 a_45 b_fixed b_detail b_wide b_sep c_k5 t_k5 d dfull q_u_shape_fine_k5 q_u_shape_fine_g25_k5 --mode single --threshold 0.7 --iters 40 --images 40 --rounds 3 --threads 1 --out rebuild_compare/work/single.json
python -B -m rebuild_compare board_bench --models v5 slim v5__q_u_shape_fine_g25_k5 slim__q_u_shape_fine_g25_k5 q_u_shape_fine_g25_k5 --mode five --team --threshold 0.7 --images 48 --rounds 3 --seconds 12 --threads 1 --out rebuild_compare/work/five.json
python -B -m rebuild_compare timings
```

## 6. 读懂模型名和工作点

- A 的 a_w75 为去掉独立框分支、用角点包围框的同头基准。a_5 替换 P5，a_45 一并替换 P4。
- B 的 b_stale 保留错位中心标签，b_fixed 修正，b_detail 增加高分辨率细节路径。b_wide、b_sep 分别是 640×480 微调和再分解卷积。
- C 的 c_old、c_fixed、c_spatial 分别为旧裁剪、修正方向和空间角点头。t 是 256×256 四通道轻量方案，u 是 320×240 RGB 方案。
- D 的 d 表示独立架构，主路 640×480、全向 320×240，dfull 表示两路都用 640×480。ref 表示用候选框重新定位角点并分类，aux 只重做分类。
- q 使用 15 个候选特征和一个偏置的逻辑回归。训练标签为类别正确且框 IoU 达 0.5。默认粗筛是 0.12，g25 为 0.25，k5 最多处理 5 个。shape 使用图案增强分类头，fine 使用第二版角点权重。
- ov 为本轮 OpenVINO 回放，标签末尾的数字是保存检测时的最低分数乘 100 后取整。读取 scores.csv 的 op 与 threshold 才能判断当前工作点。跨模型分数含义不同，阈值相同不等于质量相同。
- val_p92 在原验证集选出精确率至少 92% 且召回最高的可用阈值，再原样用于其他图像组。descriptive_p90 与 descriptive_p95 是各组自身的事后描述，不能直接作为独立测试成绩或上线阈值。不同门槛下截断的 AP 不能横向比较。
- npz 检测数组每行是排序后的图像索引、分数、类别编号和四个原图坐标对。类别编号等于 9 乘颜色编号再加贴纸编号。0.8 全类统计采用大于等于，队内最终筛选为严格大于。
