# RM 2027 装甲板识别、四板建模与短时预测

**从 `A2QG` 开始。** 每帧扫描整幅 1280×720 图像，使用色差和轮廓提出候选，透视校正后由局部网络读号。对可靠主板周围的窄板再做一次独立验证。识别器逐帧工作，几何模型用历史观测估计同一辆车的四块板，并输出 100 ms 后的中心位置。识别、补搜与预测均可在 CPU 上运行。

[快速运行](#快速运行) · [技术来源与实现对照](TECHNICAL_SOURCES.md) · [验证过程与原始数据](results/README.md) · [原片复测](tests/EVALUATION.md) · [板端部署与计时](tools/board/README.md) · [训练过程](tools/training/README.md) · [旧版工程](../new/)

![近景红方 3 号的四板回放。左侧图像显示两块实测板与两块估计板，右侧显示朝向，下方列出中心位置。](results/chassis.png)

上图取自 `2R3_1` 的 60 Hz 回放窗口第 145 帧。绿色实线为实测，蓝色虚线为未观测板的估计，橙色十字为 100 ms 预测。A–D 是一段连续跟踪内的相对编号。图像内的预测包含平移，右侧俯视图固定车心。[可视化与输出字段](vision/README.md)

## 快速运行

从仓库根目录进入 `new_mix`。推荐 Python 3.11，使用独立环境。运行时需要 NumPy、OpenCV、ONNX Runtime CPU。本目录已含 [主分类器](armor/models/digits.onnx)、[侧板验证器](armor/models/side.onnx)和[模板](armor/models/glyphs.png)。输入为本地 16∶9 图片或固定帧率视频，示例中的文件名替换为自己的实际路径。

```bash
cd new_mix
python -m pip install -r requirements.txt
python tests/check_results.py
python run.py frame.jpg --mode A0 --scene 2 --output work/check.png
```

A0 可直接运行。编译优化版需要 C++17，Windows x64 用 MSVC，Linux x86_64 或 AArch64 用 g++。本地编译脚本生成扫描、角点拟合和车辆几何动态库。Windows 可从 VS x64 开发者终端运行。

```bash
python tools/build.py
python tests/test_scan.py --require-simd --adapter
python tests/test_geometry.py --reps 1 --out work/geometry
python run.py clip.mp4 --mode A2QG --scene 2 --limit 600 --output work/review.mp4 --jsonl work/review.jsonl
```

`--scene` 按近景 2 m 俯拍、中景 3 m 平视、远景 5 m 平视分别取 2、3、5，选择的是录像近似相机参数。新场地需要重新标定。单张图只能初始化模型，连续观测达到 6 帧后才有预测。各次回放请使用新的输出文件名。

## 怎么选版本

| 模式 | 启用的计算 | 整链 P50 / P95（ms） |
|---|---|---:|
| A0 | 原 Python、OpenCV 和 ONNX Runtime CPU 对照，含分段计时 | 3.412 / 4.468 |
| A1 | C++ 全像素扫描及候选分组 | 3.211 / 4.199 |
| A2 | 横纵步长均为 2，在候选区恢复原精度 | 3.162 / 4.147 |
| A1QG | 全像素扫描，C++ 四边拟合与四板建模 | 1.848 / 2.635 |
| **A2QG** | 步长 2，C++ 四边拟合与四板建模，固定三尺度补搜 | **1.767 / 2.547** |
| A2QGS | A2QG 加单尺度优先、歧义时追加两尺度 | 1.753 / 2.383 |

以上为 i5-13600K、单线程、预解码 720p 的 3,600 帧桌面对照。原始未插桩入口的中位耗时为 3.429 ms。A2QGS 的中位耗时比它减少 48.9%。自适应验证会改变分数，固定尺度的 A2QG 更适合作为上板首测版本。若细边在步长 2 下被跳过，换 A1QG 对照。[九种配置的 P50、P95、P99](results/latency.csv)

**RK3576 和 RK3588 均待实板验证。** 当前没有板端帧率、热稳态延迟或焦耳/帧的实测值。建议先跑单大核，再考虑多路分核。`benchmark.py` 分开记录预解码计算、定时输入、含解码与队列的时间。接入 4∶3 相机前还要处理标定和坐标变换。

## 同片测评

| 评测范围 | 结果 | 怎么理解 |
|---|---|---|
| [16 段逐帧身份](results/release.csv) | 40,475 / 40,544，**99.83%** | 任一输出阵营和编号正确即可，含 7 段我方训练视频 |
| [双方均未拟合权重的 9 段](results/overall.csv) | 22,221 / 22,290，99.69% | 仍有部分开发帧重叠 |
| [5 米 50 帧，76 块参考板](results/plates.csv) | 精确率 **98.57%**，召回率 **90.79%** | 69 个正确输出，1 个未匹配，7 块漏检，参考为 AI 目视标注 |
| [100 ms 预测](results/forecast.csv) | 中位 **3.63 px**，P95 **14.20 px** | 8 个窗口，5,513 个实测终点，持续遮挡没有真值 |

逐帧身份命中率与逐板召回率的分母不同。在 50 帧 5 米复核中，所有帧都命中身份，仍有 7 块窄板漏检。详见[失败图与识别阶段](results/README.md#窄板失败分析)。本目录保留了逐帧差异、原始计时和冻结观测，可直接核验汇总。复跑视频需要本地原片。

## Python 接口

```python
import cv2
from armor import Pipeline

cv2.setNumThreads(1)
engine = Pipeline(scene=2, version="A2QG")
cap = cv2.VideoCapture("clip.mp4")
try:
    if not cap.isOpened():
        raise OSError("Cannot open clip.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps >= 5:
        raise ValueError("Expected a constant frame rate of at least 5 Hz")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w * 9 != h * 16:
            raise ValueError("Expected a 16:9 frame")
        bgr = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
        result = engine.step(bgr, 1 / fps)
        print(result["detections"], result["model"], engine.last_ms)
finally:
    cap.release()
```

每路视频单独创建实例，切换片段调用 `engine.reset()`。时间步必须大于 0 且不超过 0.2 秒，更大间隔请先重置。`detections` 含 `cls`、`name`、`score`、`q`、`source`。蓝方和红方分别支持 1、3、4、7 号。坐标为 720p 像素，取发光外缘，角点顺序为左上、左下、右下、右上。`model.obs` 为已关联观测，`model.q` 和 `model.current` 为四板当前估计，`model.future` 为四个预测中心。没有轨迹时 `model` 为空。

## 技术来源

默认 A2QG 借鉴 GKD 的局部暗区重搜、Navigator 的稀疏扫描和单目四板建模。QueryDet 和 DeepArUco++ 分别启发了按需细查、定位与读号分工。我们用本地色差、几何算法和自训分类器实现这些步骤。A2QGS 另加按分数调度裁片尺度的选项。

[技术来源与实现对照](TECHNICAL_SOURCES.md)列出了参考论文、对应代码、未采用的方案和 5 米逐板对照。A0 已带补搜，评估补搜收益请看[分阶段结果](TECHNICAL_SOURCES.md#补搜实际找回了哪些板)。

## 工程结构

| 位置 | 用途 |
|---|---|
| [armor/](armor/) | [推理流水线](armor/pipeline.py)、[主分类](armor/hybrid.py)、[传统回退](armor/classic.py)、[补搜](armor/rescue.py)、[自适应尺度](armor/adaptive.py)、[模型](armor/models/) |
| [armor/native/](armor/native/) | C++17 标量、SSSE3、AArch64 NEON 扫描，边线拟合与几何求解 |
| [vision/](vision/) | 离线叠图、实测与估计分层、相对俯视图和预测坐标 |
| [run.py](run.py) 和 [benchmark.py](benchmark.py) | 本地回放入口和性能基准 |
| [tools/](tools/) | 构建、原片复测、计时、训练与模型导出 |
| [tests/](tests/) | 样本清单、参考角点、冻结观测及回归脚本 |
| [results/](results/) | 读数、对照、失败分析和验证记录 |

工程组织与同片划分参考 [Navigator Armor-Detector-2027](https://github.com/Navigator-Vision-Algorithm-Team/Armor-Detector-2027/tree/85ca05a35d96cd8d2f800b4462d8783a9a62aba5)，局部重搜思路参考 [GKD rm-armor27](https://github.com/GKD-RM-Lab/rm-armor27/tree/f6d93fcd1d14159beb8d0e4554a26e50f6fde3b4)。本工程使用本地开发的实现与训练权重。评测图来自队内使用的 [RoboMaster 装甲板演示素材](https://bbs.robomaster.com/wiki/20204847/2320889?source=7)，限研发、备赛参考。仓库不含原视频、完整训练图或本地环境。
