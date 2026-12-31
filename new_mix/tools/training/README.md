# 两个分类网络的训练复跑

从 `new_mix` 根目录执行。主分类器判断装甲数字，侧板分类器供补搜使用。两个网络分别从随机初始化开始训练。仓库提供训练标签、源片索引和脚本，原始视频、抽帧和缓存均需在本地准备。

## 环境

数据制作使用 Python 3.10+、NumPy 和 OpenCV。读取原片需带 FFmpeg 且支持 `CAP_PROP_N_THREADS` 的 OpenCV。训练还需 PyTorch、ONNX、ONNX Runtime 以及支持 BF16 的 CUDA 显卡。原训练环境为 Python 3.11.5、NumPy 1.24.4、OpenCV 4.10.0、PyTorch 2.2.1+cu121、ONNX 1.16.1、ONNX Runtime 1.18.1，显卡为 RTX 4070。板端推理不依赖训练环境。

## 1. 准备数据

[clips.json](clips.json) 仅列出 20 段训练片。2 m 俯拍 8 段，3 m 平视 12 段。3 m 的 2 号视频留作验证，5 m 录像留作独立测试。训练脚本只读取索引指定的片段。以下两种来源任选其一。

**原始录像**。把 `./raw` 换成解压目录，可指向索引中首层文件夹的上一级或其本身。若要在平铺目录中使用，可按索引的键将文件命名为 `2R1_1.mp4` 等。

```bash
python -B tools/training/cache.py --videos ./raw
```

按零起始帧号顺序解码 3840×2160 原片。每片抽取 `rint(linspace(0.01, 0.99, 96) * 总帧数)` 对应的 96 帧，以 `INTER_AREA` 缩至 1920×1080，按 JPEG 质量 96 在内存中编码后重新解码，复现最初的存图步骤。

**已有抽帧**。传入包含各片段子目录的 `frames` 文件夹，例如首个红方 1 号样本路径为 `./frames/2R1_1/00033.jpg`。保持原帧号和原分辨率。

```bash
python -B tools/training/cache.py --frames ./frames --check
python -B tools/training/cache.py --frames ./frames
```

两种来源均可加 `--check`。此时仅校验各片段 96 张 JPEG 按帧号拼接后的 SHA-256，不写缓存。使用原片时仍需解码。发现差异会以非零状态退出。正常制作缓存遇到摘要差异会警告，并将对照结果保存在 `work/training/cache/sources.json`。请检查片源、编解码器及版本后再引用结果。

## 2. 核对样本

[train.json](train.json) 共 1,920 条记录，保留已知阵营及数字与由发光边框自动估计的四角。坐标为 1920×1080 图像像素，顺序为左上、左下、右下、右上。`cls` 按 0 至 7 映射到 B1、B3、B4、B7、R1、R3、R4、R7。`quality` 是原几何筛选分数，不能解释为神经网络置信度。这些伪标签可能漏掉侧板，不能用于证明评测精度。

[cache.py](cache.py) 过滤高度小于 30 像素或宽高比小于 0.24 的框，每帧保留至多 3 块，以最大边长的 2.12 倍裁出 128×128 邻域。没有合格正样本时跳过该帧。每片重置种子 9721，每个保留帧尝试抽取两个背景区域，排除距已知正样本中心不足 100 像素的候选。每次重建会更新 `work/training/cache/` 中的 20 个 NPZ，合计约 2.0 GiB。两套训练均读取 `patch`、`local` 和 `labels`，并保留原有的整帧缩图 `x`、四角 `q` 与类别 `c`。

```bash
python -B tools/training/train_digits.py --check
python -B tools/training/train_side.py --check
```

上述两条命令只构造训练样本，不启动训练。每套均应有 6,026 个样本，按数字 1、3、4、7、背景计数为 624、492、432、856、3,622。侧板训练额外按投影宽高比低于 0.60 分组，四个数字各有 105、101、129、132 个窄视角样本。

## 3. 训练和导出

```bash
python -B tools/training/train_digits.py
python -B tools/training/train_side.py
```

| 设置 | [主分类](train_digits.py) | [侧板补搜](train_side.py) |
|---|---|---|
| 输入 | 64×64 阵营色块，增强后 1×40×40 | 52×52 三色块，增强后 3×32×32 |
| 特征 | 归一化亮度、局部高通 | 阵营色、两种色差、局部高通 |
| 采样 | 5 类各 1,280 样本每轮 | 5 类与 4 个窄视角组各 768 样本每轮 |
| 种子、轮次、批大小 | 301、48、128 | 1227、62、192 |
| AdamW 初始学习率、权重衰减 | 0.003、0.00035 | 0.0028、0.0003 |
| 输出目录 | `work/training/digits/` | `work/training/side/` |
| 原训练记录 | [training_main.json](../../results/training_main.json) | [training_side.json](../../results/training_side.json) |

两套均使用 BF16 自动混合精度、余弦学习率、标签平滑 0.008 和梯度裁剪 6。每个输出目录保存模型参数 `.pt`、动态批次 ONNX opset 14 和 `training.json`。程序对随机输入比较 PyTorch 与 ONNX Runtime CPU 输出，最大绝对误差需分别小于 0.0003 和 0.0001。输出目录已存在时拒绝覆盖，请先归档旧结果。脚本不会修改 `armor/models/` 的发布权重。

原记录的 `aug_acc` 或 `acc` 只表示增强训练样本上的分类准确率。新一轮训练即使使用相同种子，GPU 算子和依赖差异也可能影响结果。

## 迁移核验范围

本次核对了 20 段已有抽帧的全部摘要。在内存中重建原缓存，20 片各 6 组数组的类型、形状和数值均与既有缓存一致。原片解码路径另抽查了 `2R1_1` 第 33、67 帧，两张 JPEG 的字节均一致。两套样本加载器的类别计数均通过。此次未重新训练，也未从原片完整重解全部 20 段。
