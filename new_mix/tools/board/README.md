# RK3576 / RK3588 单路 CPU 回放基准

**两款板均待实测。** 此工具仅对本地文件计时。只读已指定的传感器，不改频率、调度策略、散热、功率或驱动配置。仅在指定 `--cores` 时改变本进程的 CPU 亲和性。不开摄像头、不调用 GPU 或 NPU、不联网。

## 准备

从 `new_mix` 根目录运行。基准目录不附原始图像或录像，请准备本地连续帧目录或视频文件。环境需要 Python 3.10+、NumPy、OpenCV、ONNX Runtime CPU，以及编译本机共享库的 C++17 编译器。纯视频文件回放需要带 FFmpeg、支持 `CAP_PROP_N_THREADS` 和禁用硬件加速的 OpenCV。若本机 OpenCV 无法确认单线程软件解码，程序会拒绝视频输入，可改用帧目录。只测 `reference` 和 `A0` 时可跳过编译。

```bash
python3 -B benchmark.py --probe
python3 -B tools/build.py
```

探测会列出当前进程可用的 CPU、各核心容量与最高频率、调频策略、可见温度区和功率节点。按本板返回结果选择可用大核，不能假设两款板的核心编号相同。若 `runtime_error` 非空先处理缺少的依赖。线程库与 OpenCV 限制为 1，ONNX 使用项目的 CPU 单线程设置。定时回放另有读帧线程和传感器采样线程，绑核先于这些线程创建。

输入为恒定帧率 16∶9 录像或连续 JPG、PNG 帧目录。文件名全为数字时按数字排序，否则非数字项在后并按名称排序。画面用 CPU 调整为 1280×720 BGR，拒绝 4∶3。编号 `--scene` 取 2、3 或 5，分别对应既有录像的近景俯拍、中景平视和远景平视先验。图像目录用 `--image-fps` 指定原始帧率，视频从容器读取。模型时间步按真实输入帧间距与板端实际处理到的源帧号差计算，换循环或间隔超过 0.2 秒重置。该基准不可代替逐帧精度评测。

## 短测与持续测量

下列示例假定已确认 CPU 4 是本板可用的大核，`./sequence` 是同一段 60 FPS 近景无叠字原始图，`thermal_zone0` 是已确认的 SoC 温度区。若无温度传感器，省略 `--temp-mc`。桌面短测可省略 `--cores 4`，该参数仅适用于 Linux。每次执行都要指定新的输出目录。要测视频，把 `./sequence` 改为文件路径，并去掉 `--image-fps 60`。

```bash
python3 -B benchmark.py --smoke ./sequence --scene 2 --image-fps 60 \
  --cores 4 --versions A0 A1 A2 A1QG A2QG A2QGS --modes cached paced decode \
  --target 60 --buffer 48 --clip-frames 48 --out ./smoke_60
python3 -B tools/board/verify.py ./smoke_60

python3 -B benchmark.py --run ./sequence --scene 2 --image-fps 60 \
  --cores 4 --versions A0 A1 A2 --modes cached paced decode --target 60 \
  --queue 2 --buffer 96 --clip-frames 96 --seconds 120 \
  --temp-mc /sys/class/thermal/thermal_zone0/temp --out ./sustained_60
python3 -B tools/board/verify.py ./sustained_60
```

- 完整版本名可选 `reference`（原始 Analyzer）、`A0`（带计时的 Python 基线）、`A1`（C++ 逐像素）、`A2`（稀疏扫描）。可在 A 版本后按顺序追加 `Q`（C++ 四边拟合）、`G`（C++ 四板几何）、`S`（侧板自适应尺度）。建议再测 `A1G A1QG A2QG A2QGS` 分离热点收益。单独加 `--scalar` 可复测 C++ 搜索的标量版本，后端名称见结果。
- `cached` 在内存顺序循环，尽速运行，不计读盘解码，仅用目标周期检查计算超时。`paced` 给同一批缓存帧施加定时负载。`decode` 从文件读入、软件解码、缩放、排队再计算。后两种模式的队列满时淘汰最旧待处理帧，不中断已经开始的计算。
- `--target 120` 可复测 8.33 ms 周期，60 Hz 对应 16.67 ms。调度频率与输入帧率相互独立。模拟真实时序时应与原片一致。过载时错过的调度时隙不消耗源文件帧，视频仍顺序解码。遇到损坏或提前结束会报错。此工具测文件回放，包括文件缓存与重开开销，未涵盖真实相机曝光、硬件传输和驱动缓冲。
- `--buffer` 只限制内存模式，48 张 BGR 约 127 MiB。要比较完全相同的片段，设 `--clip-frames` 等于缓存长度。完整录像的 `decode` 吞吐建议单独测，并省略 `--clip-frames`，避免短片反复重开。4K HEVC 的解码开销不能当作 720p 相机延迟。
- `--smoke` 默认预热 0.3 秒、计时 1 秒，仅用于接口校验。`--run` 每组先按同模式预热，默认每块 30.5 秒，有温度数据且仍漂移时最多预热 5 块。正式计时强制至少 120 秒，结束后处理剩余队列。温度初筛要求预热末段和正式末段各 30 秒温差范围不超过 2°C、前后半均值差不超过 1°C、正式全程极差不超过 3°C。报告中 `temperature_unknown`、`temperature_drift`、`no_completed_work` 都不表示通过。`passed_temperature_screen` 仅通过该经验筛查，仍应看频率、散热和后段尾延迟。
- 每组依次运行。两块板均从单路单大核开始，复测时保持相同电源、散热、后台负载、输入摘要和线程设置，用 `--note` 记下环境。多路分核时分别启动单独进程，各用独立 CPU、输入和输出目录，按共同时间窗口比较。整板能耗不能给每路重复分摊。现阶段只覆盖 16∶9，不能据此作 4∶3 五路验收。

## 指标与电表

| 指标 | 读法 |
|---|---|
| `service_ms`、`stage_*` | 前者只包住 `step`。后者来自各阶段内置计时，单位 ms，各自分位数不可相加。 |
| `read_ms`、`wait_ms` | 每次提交的取帧准备时间，以及出队前等待。计时起点不同。 |
| `age_ms`、`read_to_done_ms` | 定时模式从计划到达或从开始读帧到计算完成，包含排队。纯计算模式仅填 `age_ms=service_ms`。仅完成帧进入这两项分位数，须同时查看未处理数。 |
| `scheduled`、`unserved_slots`、`submitted` | 计划时隙 = 未提交时隙 + 已提交。未提交可能源于读帧或调度跟不上。 |
| `evicted`、`expired_before`、`completed` | 已提交 = 队列淘汰 + 开始计算前过期 + 完成。实测相机丢帧 `physical_camera_drops` 始终为 null。 |
| `compute_over_period`、`deadline_missed`、`expired_after` | 分别是纯计算超周期、完成时年龄超周期、完成时年龄超有效期。三列可重合，均在完成数内。`--ttl-ms` 默认两周期，按计划到达时间计算。结果过期仅作统计，已完成的模型更新仍保留。 |
| `completed_fps`、`ontime_fps`、`valid_fps` | 完成、按时完成、有效期内完成的帧数分别除以实际墙钟时长。纯计算模式的按时 FPS 是容量统计。比较能否持续供给优先看定时模式按时 FPS。 |
| `empty_detections` | 已计算但没有识别输出的帧，和超时、队列淘汰分开统计。 |

用 `--freq-khz` 指定频率读数，单核时默认寻找该核的 `scaling_cur_freq`。只有确认节点表示整板输入功率时，才传 `--power-uw /sys/class/hwmon/hwmonX/power1_input`。程序每约 0.5 秒只读一次，按时间梯形积分，报告整板焦耳及每完成帧、每按时帧的焦耳，不扣空载。传感器缺失、读数不完整或采样间隔超过 1.6 秒，相关积分与均值留空。外接电表可按每组 `begin_epoch_ns` 和 `end_epoch_ns` 对齐累计电量，差值若为 Wh 先乘 3600，再分别除以 `completed` 与 `ontime`，分母为零则留空。CPU 时间比率不能推算瓦数。

`run.json` 保存硬件提示、参数、依赖版本及 SHA-256 摘要。图像输入的摘要按排序后的完整目录内所有支持图像依次拼接文件内容计算，视频则计算整个文件。即便只测一个片段也校验完整输入。程序和模型按项目相对路径逐个记录摘要，包括本机编译的共享库。`summary.csv` 汇总每组 P50、P95、P99 和计数。每组目录保留 `frames.csv`、`sensors.csv`、`warmup_*.csv`、`summary.json`。缺测在 JSON 为 null，在 CSV 为空。逐帧计数列中未出现的拒绝项按零处理。`verify.py` 仅用 Python 标准库核对保存结果的组数、帧数平衡、计时和能耗字段约束。它不运行模型，也不验证画面识别是否正确。若某一组一帧也未完成，仍保存诊断并以非零状态退出，先查 `read_ms` 与过期记录，不应把放宽有效期后的数据当成原始成绩。
