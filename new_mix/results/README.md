# 验证记录与数据索引

2026-12-31 · 桌面单线程 CPU · 1280×720 · 输入为本地解压的装甲板视频及其抽帧。原始视频不随工程分发。

**发布复核结论**　将原入口、A2QG 和 A2QGS 放在同一批解码图像上独立运行，三条流程均从空跟踪状态开始。16 段全部处理完，识别身份和保留三位小数的四角均一致。两种优化版本分别有 2 帧、4,722 帧发生分数变化。[本次发布复测表](release.csv) 按片列出计数和漂移。

## 怎样复核

从 `new_mix` 目录运行。前两条命令复算已归档结果，不需要本地视频。随后可编译并跑扫描、几何及原片测试。输出目录或文件需使用新路径。

```bash
python -m pip install -r requirements.txt
python tests/check_results.py
python tools/build.py
python tests/test_scan.py --adapter --require-simd
python tests/test_geometry.py --reps 5 --out work/geometry
python tools/evaluate.py --root "./新装甲板视频素材-无声音" --mode A2QGS --ffmpeg ffmpeg --out work/accuracy
python tests/replay_release.py --root "./新装甲板视频素材-无声音" --ffmpeg ffmpeg --out work/release.csv
python tools/profile_cpu.py --root "./新装甲板视频素材-无声音" --ffmpeg ffmpeg --out work/profile
```

- [结果核验](../tests/check_results.py)根据[摘要清单](manifest.json)检查模型、输入索引和测评文件，再读 CSV 重算分组身份、逐板得分、预测分位数及各版本整链时延。清单中的文本以 LF 计算 SHA-256。两份原始复测报告中的输入摘要按当时 Windows 文件的 CRLF 计算，核验脚本同时检查两种摘要。
- [发布全量回放](../tests/replay_release.py)依次读取 16 段视频，默认一次一段。归档版本按 `--workers 5` 并行处理独立视频，分数不作为速度测量。片单按零基帧号顺序解码。个别原片在 FFmpeg 输出原始帧时报告重复时间戳，脚本不按时间戳丢帧，并检查每段帧数。跟踪采用各片的标称帧间隔。
- 历史对照采用 FFmpeg 的 `hevc_cuvid` 准备 720p NV12 输入，OpenCV 转 BGR。需要兼容的 NVIDIA 解码环境。CPU 负责检测、补搜与车辆预测。`tools/evaluate.py` 和 `tools/profile_cpu.py` 省略 `--ffmpeg` 即可用 OpenCV 软件解码。缩放和时间抽样会影响像素，复现时需注明。正式计时请单独运行。
- 完整定义在[原片复测说明](../tests/EVALUATION.md)。[38 段素材清单](../tests/videos.json)共 94,877 帧，其中 20 段训练。逐帧对照采用固定 16 段，包含 7 段训练片。9 段未用于拟合双方权重，其中 4 段的 20 帧出现在 S 门槛开发数据，6 个单候选实际进入校准，依据是 A0 的决定。8 段几何和计时窗口中有 4 段属于训练组。各组是回归数据，跨场地泛化仍待测试。

## 检测和补搜

[技术来源与实现对照](../TECHNICAL_SOURCES.md)记录了 GKD、Navigator 和相关论文在本工程中的应用范围。[5 米分阶段对照](../TECHNICAL_SOURCES.md#补搜实际找回了哪些板)把原始主检测、收紧次候选和追加补搜分开计分。三阶段分别读对 62、57、69 块。下表使用帧级身份命中，不能据此推算第二块板的召回率。

| 分组 | 帧级命中 | 空输出帧 | 异号输出 | 至少两个同号输出的帧 |
|---|---:|---:|---:|---:|
| 16 段 | 40,475 / 40,544 | 69 | 3 | 25,547 |
| 未拟合权重的 9 段 | 22,221 / 22,290 | 69 | 0 | 13,469 |
| 其中 5 米 4 段 | 10,920 / 10,920 | 0 | 0 | 5,017 |

同一帧出现正确和错误输出时仍算一次命中，并单计异号输出。69 个空帧均在 `3B1_2` 的 2827–2895 帧，发光数字消失，保留计分。未据此推断灯板供电或频闪原因。[传统回退](fallback.csv)被调用 75 次，其中 6 帧有正确身份。

| 数据文件 | 用途 |
|---|---|
| [分组](overall.csv) · [逐片](clips.csv) · [逐帧](frame_diff.csv) | A0、A1、A2、A2QG、A2QGS 对照。首轮读取冻结 A0 输出并现场核验 346 帧，A2 对 39,204 帧相同闭运算掩膜复用 A1 下游结果。S 在同一组主候选上运行。 |
| [连续回放汇总](full_stream.csv) · [逐帧记录](full_stream_frames.csv) | 拆分前独立运行原入口、A1QG 与 A2QGS 共 40,544 帧。`forecasts` 为具有可比预测的帧数，`max_future_delta_px` 为四个槽中最大预测偏移。 |
| [发布复测](release.csv) | 拆分后独立跑原入口、A2QG、A2QGS。两版均有 40,413 帧可比预测，四槽预测相对原版的最大偏移分别为 0.000009、0.2161 px。这里比较实现差异，不能代替对未来真值的误差。 |
| [历史方案](enhanced.csv) · [历史逐片](enhanced_clips.csv) | `published_*` 为 [Navigator 固定版本公布的计数](https://github.com/Navigator-Vision-Algorithm-Team/Armor-Detector-2027/blob/85ca05a35d96cd8d2f800b4462d8783a9a62aba5/results/all_video.json)，未在本机重跑外部模型。队友 Edge 的 99.69% 为 40,418 / 40,544。`clean70`、`selective`、`rescue` 是我方筛选和补搜对照。 |

## 窄板失败分析

[参考四角](../tests/plates.json)来自 10 段 5 米视频的另 50 帧，系 AI 目视复核，尚未人工双标。外接框 IoU ≥ 0.50 一对一匹配，再比较身份。所有主线版本均为 69 / 70 精确率和 69 / 76 召回率，宽板 57 / 57，窄板 12 / 19。拆分后逐项核对全部 76 条记录。[复测配置](plates_replay.json) · [逐板汇总](plates.csv) · [逐板明细](plate_detail.csv) · [未匹配输出](unmatched.csv)

![黄框表示没有匹配到正确输出的参考板，粉框表示额外输出](failures.png)

[失败阶段和每个候选的分数](side/stages.csv)显示，7 块漏板均有局部候选，其中 6 块 IoU 达标，另一块为 0.4901。6 块首选编号读错，另 1 块同号得分 0.60829。维持同号条件时，单降 0.70 门槛最多救回这一块。建议优先检查透视校正是否裁掉字形。额外输出为第 1593 帧红 3，宽高比约 0.2416，保留未匹配扣分。

## 100 ms 预测

8 个窗口各 450 帧，按 60 Hz 采样，相隔 6 帧。只核对同一轨迹、同一槽位且终点有实测角点的配对。A2QGS 在 5,513 个共同终点上误差中位 3.63205 px、P95 14.20273 px。起点未观测、终点才实测的 517 对中位 11.57696 px。持续遮挡缺少独立真值，结果也依赖终点检测器。

- [复测参数与成绩](forecast_replay.json) · [预测汇总](forecast.csv) · [配对明细](forecast_pairs.csv) · [逐帧槽位](tracking_frames.csv)。发布版重算 3,600 帧后，A2QGS 的对应明细和原表一致。
- [冻结观测](../tests/recorded.json.gz)可独立测试几何模块。[原实现与 C++ 逐帧对照](geometry/frame_comparison.csv) · [配对](geometry/pairs.csv) · [预测](geometry/forecast.csv) · [缺帧与变步长](geometry/edge_checks.csv) · [独立计时](geometry/timing.csv)。只计几何模块时，两种实现的中位数分别为 649.8 和 7.8 µs。

## 性能与方案取舍

[环境](environment.json)为 Windows x64、i5-13600K、Python 3.11.5、OpenCV 4.10、NumPy 1.24.4、ONNX Runtime CPU 1.18.1。实际版本见 [requirements.txt](../requirements.txt) 的兼容范围。OpenCV、ORT、BLAS 各用 1 线程，未绑核、未锁频。帧来自原片 8 个窗口的质量 96 JPG，预解码后交替运行 9 种配置，每段预热 15 帧并重置，计时包含计算和结果转换。未计入采集、解码、队列和渲染。

| 数据 | 如何复核 |
|---|---|
| [32,400 条原始读数](samples.csv) · [整链](latency.csv) · [各阶段](stage_timing.csv) · [拒绝原因](rejections.csv) | [计时程序](../tools/profile_cpu.py)的 `wall` 为外部计时，`total` 为流水线内部计时，单位 ms。各阶段分位数不可相加。原入口 3.429 ms 降到 A2QGS 的 1.753 ms，主要来自 C++ 四边和四板拟合。 |
| [暗板 69 帧](tail_frames.csv) · [分位数](tail.csv) | 3,600 帧主计时没有触发整帧回退。另取暗板前 20 帧预热，轮换测试 69 帧，A2QGS 整链中位 4.175 ms，回退中位 3.058 ms。 |
| [主分类训练](training_main.json) · [侧板训练](training_side.json) | 20 段训练视频，主裁片 40×40，侧板 32×32，原模型和训练记录随工程提供。试验网络不加载到主线。 |
| [A3 训练](tiny/training.json) · [候选级对照](tiny/summary.csv) · [差异](tiny/differences.csv) · [耗时](tiny/timing.csv) · [门槛](tiny/gate_grid.csv) | 24×24 分类器 0.551 MMAC，固定裁片批均 254.73 降至 105.58 µs。5 米 74 个匹配主候选正确数从 62 降到 61，另将一块原先拒识的蓝 4 读成蓝 3，未采用。 |
| [A4 开发网格](side/development_grid.csv) · [逐帧](side/paired_frames.csv) · [逐板](side/paired_plates.csv) · [汇总](side/paired_summary.csv) · [计时](side/timing.csv) · [读数](side/timing_frames.csv) | S 先将候选字形横向拉伸至 1.11 倍，同号分数 ≥0.95 提前接受，≤0.099 提前拒绝，其余追加 0.89、1.00 倍。多候选保留三尺度。冻结主候选时 1,212 个裁片减至 530，平均节省 14.65 µs/帧。重新运行整链主候选略有差异，1,248 减至 540。 |
| [独立 RGB 搜索](independent.csv) | 桌面离线对照，640×368 独立网络在 50 帧未新增正确板，69 帧暗板无输出。未部署，也未重训 320×180 版本。 |
| [发布扫描自测](smoke/scan.json) · [五组基本短测](smoke/base.csv) · [六组 60 Hz 短测](smoke/short60.csv) | 标量与 SSSE3 在同一步长下一致。步长 2 可能完全跳过单像素细框。桌面短测每组仅 1 秒，验证接口和计数。RK3576、RK3588 的 NEON、功率和热稳态数据仍待[实板测试](../tools/board/README.md)。 |
