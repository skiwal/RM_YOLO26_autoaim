# 双画幅装甲板识别部署

[效果对比与复核方法](verification/README.md) · [模型清单与校验值](MANIFEST.json) · [原仓库 RK3576 回放说明](https://github.com/skiwal/RM_YOLO26_autoaim/blob/develop/rebuild_compare/docs/rk3576.md)

**首次试跑选主相机 `main`，全向相机 `retry`。** 两路都接收一张原始 BGR 图，输出 36 类和四个有序角点。一个 `new/` 目录包含全部 7 个模型文件、Python 推理代码、单路和多路回放工具。无需训练环境、相机 SDK 或本机其他实验仓库。

| 相机 | 送入程序的原图（宽 × 高） | 建议配置 | 比较时可切换 |
|---|---|---|---|
| 主相机 | 1440×1080 | `main` 在 640×480 上跑窄版 v5，回原图复读贴纸、修正四点 | `slim` 只跑窄版 v5 |
| 全向 | 640×480 | `retry` 先以 320×240 搜索，整帧无输出时再以 448×336 搜索 | `omni` 关闭补搜，`omni384`、`omni448` 固定搜索宽度 |

两路各自独立，按相机选择其一。**保留全向原图到推理结束**，把 320×240 图放大不能恢复原始细节。首轮有任意类别输出就不补搜，即使同帧还有一块板漏掉。

## 1. 拿到文件并核验

已有部署压缩包可直接解压。使用 Git 时在能访问私有仓库的机器上执行下列命令。下文所有命令都从 **包含 `new/` 的上一级目录** 运行。

```bash
git clone --branch develop --single-branch --depth 1 https://github.com/skiwal/RM_YOLO26_autoaim.git
cd RM_YOLO26_autoaim
git rev-parse HEAD
```

要单独分发当前版本，在仓库根目录运行 `git archive --format=zip --output=RM-new.zip HEAD new`。完整复制 `new/` 即可。仓库中已含所需权重，不用另找旧版的模型或写绝对路径。

## 2. 建环境

### Linux ARM64 / RK3576

以 CPython 3.11、64 位 Linux、glibc 2.31 或更高为目标。先检查系统，再安装依赖。[OpenVINO 2024.6.0 的 ARM64 安装文件](https://pypi.org/project/openvino/2024.6.0/#files)使用 `manylinux_2_31_aarch64`。如果系统是 32 位、musl 或更旧的 glibc，需要另配兼容的运行环境。

```bash
uname -m
getconf GNU_LIBC_VERSION
python3.11 -m venv .venv
. .venv/bin/activate
python -B -m new check
```

`check` 只依赖 Python 标准库，正常输出 `OK: 7 model files verified`。下列两种安装方式任选其一。

**板上可联网**时使用 [ARM64 依赖清单](requirements-arm64-cp311.txt)。

```bash
python -m pip install --only-binary=:all: --require-hashes -r new/requirements-arm64-cp311.txt
```

**板上离线**时把 `wheels/` 与 `new/` 并排放好。已拿到含 `wheels/` 的离线包可以跳过下载。只有 Git 仓库时，在联网电脑的仓库根目录执行一次下载命令，再将两个目录一起复制到板上。

```bash
python -m pip download --only-binary=:all: --platform manylinux_2_31_aarch64 --platform manylinux_2_17_aarch64 --platform manylinux2014_aarch64 --implementation cp --python-version 311 --abi cp311 --require-hashes -r new/requirements-arm64-cp311.txt -d wheels
```

在板上已激活的环境中离线安装。

```bash
python -m pip install --no-index --find-links wheels --only-binary=:all: --require-hashes -r new/requirements-arm64-cp311.txt
```

本次已完成 ARM64 安装文件下载、哈希校验和离线依赖解析。尚未在 RK3576 实机上执行。离线包仍需系统有 Python 3.11、venv 和 pip。

### Windows x64 先行验证

PowerShell 示例使用独立环境。Linux x86_64 可沿用上面的 Linux 建环境步骤，改用 [通用运行依赖](requirements-runtime.txt)。无图形界面版本的 OpenCV 已足够，请避免在同一环境再安装其他 OpenCV 发行包。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r new/requirements-runtime.txt
python -B -m new check
```

若 PowerShell 不允许执行激活脚本，后续命令中的 `python` 可换成 `.\.venv\Scripts\python.exe`。

## 3. 无需录像的自检

```bash
python -B -c "import openvino as ov; print(ov.__version__, ov.Core().available_devices)"
python -B -m new smoke --save new/work/demo
python -B -m new infer new/work/demo/main/red2.png --profile main
python -B -m new infer new/work/demo/omni/tiny.png --profile retry
```

设备列表需含 `CPU`。自检会生成合成红 2、小目标和空画面，验证六种配置的识别结果、角点顺序、空场重试与下一帧恢复。正常返回 `"status": "ok"`、`"blank_retried": true`。桌面参考机还得到 `"tiny_recovered": true`。执行 `python -B -m new smoke --strict` 可把小目标补回也作为必过项。合成图只检查流程。

`--save` 和 `--out` 不会覆盖已有文件。重复自检可去掉 `--save`，保存新结果请改目录名或文件名。

## 4. 换自己的图片、视频或相机帧

```bash
python -B -m new infer main.jpg --profile main
python -B -m new infer omni.png --profile retry
python -B -m new infer omni.avi --video --profile retry --limit 120 --out new/work/omni.jsonl
```

图片输出一条 JSON，视频每个成功解码的帧输出一行，`frame` 从 1 开始。省略 `--limit` 会处理到解码结束。视频按实际输入分辨率读入。复现把主图缩小模拟全向的对照请走[六段录像复核](verification/README.md#复核部署包)。

已有取流程序可直接调用 [Profile.infer](detector.py)。以下示例可用上一步生成的两张图执行。实际使用时保留初始化，循环内只传入解码后的原图。每个并发流单独创建实例，同一实例串行复用。

```python
import cv2 as cv
import openvino as ov
from new.detector import Profile

cv.setNumThreads(1)
core = ov.Core()
main = Profile(core, "main", threads=1)
omni = Profile(core, "retry", threads=1)

main_frame = cv.imread("new/work/demo/main/red2.png")
omni_frame = cv.imread("new/work/demo/omni/red2.png")
print(main.infer(main_frame)["detections"])
print(omni.infer(omni_frame)["detections"])
```

| 字段 | 含义 |
|---|---|
| 输入 | `H × W × 3`、`uint8`、BGR，无须预先转 RGB、归一化或填充 |
| `shape`、`order` | 原图 **[高, 宽]**，四点顺序 **左上、左下、右下、右上** |
| `detections` | 空列表表示无输出。每项含 `score`、`class_id`、`color`、`sticker`、`corners`。每个角点是原图像素 `[x, y]` |
| `class_id` | 颜色序号 × 9 + 贴纸序号。颜色按蓝、红、灰、紫，贴纸按 G、1、2、3、4、5、O、Bs、Bb，均从 0 计。红 2 为 11 |
| `retry_at_448` | 仅表示本帧是否执行了额外一轮 448 搜索。固定 `omni448` 只执行一次 |
| `threshold`、`active_threshold` | 首轮与实际采用轮次的末级门槛。`main/slim` 默认 0.80，`omni/retry` 首轮 0.25，固定 384 和 448 为 0.40。`--threshold` 只改首轮，补搜固定 0.40 |

## 5. 按原仓库的方式测单路与五路

准备 `main_frames/` 与 `omni_frames/`，各目录内图像分辨率一致，支持 JPG、JPEG、PNG、BMP。先测单路，再用相同输入做并发。内存有限时调小 `--limit` 和 `--images`。只验证命令时可换成 `new/work/demo/main` 和 `new/work/demo/omni`，合成图的耗时不代表比赛场景。

```bash
python -B -m new bench main_frames --profiles slim main --threads 1 --limit 128 --rounds 5 --warmup 8 --out new/work/main.json
python -B -m new bench omni_frames --profiles slim omni retry omni384 omni448 --threads 1 --limit 128 --rounds 5 --warmup 8 --out new/work/omni.json
python -B -m new multi main_frames omni_frames --pairs main/retry main/omni --rates 30 15 15 15 15 --images 48 --rounds 3 --seconds 12 --out new/work/five.json
```

- `bench` 预读帧，按每轮耗时分位数取中位数。查看 `median` 下的 `p50`、`p95`、`p99`（毫秒）与 `conv_gflops`。每轮的 `mean_jobs` 依次是平均候选数、复读数、修点数、补搜比例。
- `multi` 每组第一路用斜杠左边的配置，后续各路用右边的配置，错开读取同一批全向图。每路一个 OpenVINO 实例、单线程。过载时跳到最新到期帧。查看 `runs[].streams[]` 的 `planned`、`done`、`dropped`、`late`、`retries`。多路 `p95` 从计划到达时间算至输出，包含调度等待。`cores` 是进程 CPU 时间除以墙钟时间。
- 测速含预处理、裁剪、推理和后处理，排除读盘、采集和显示。持续运行时同时记录温升、按时完成帧数及同一时间窗的整板能量。整板焦耳/完成帧等于实测焦耳数除以完成帧数。程序没有接入功率计，无法从 GFLOPs 换算瓦数。

## 6. 文件清单及与旧工程的关系

| 文件 | 运行职责 |
|---|---|
| `models/v5_slim80ft_480x640.xml` 与同名 `.bin` | 主路窄版 v5，结构和参数成对保留 |
| `models/search_noaux.onnx` | 全向中心、宽高与偏移搜索，三种输入尺寸复用同一份权重 |
| `models/c_fine.onnx`、`models/quality.npz` | 全向局部四点与质量评分 |
| `models/shape_cls.onnx`、`models/point24.onnx` | 两路共用的贴纸分类与端点修正 |
| [runtime.py](runtime.py)、[detector.py](detector.py) | 图像几何、推理请求、两路流程与输出接口 |
| [bench.py](bench.py)、[multi.py](multi.py) | 单路与并发回放 |

本包延续 `rebuild_compare` 的权重检查、预读图片、单路和多路分开回放流程。旧命令 `assets board`、`board_bench` 分别对应这里的 `check` 和 `bench/multi`。旧版 U 搜索器和 `--team` 白名单未沿用。默认输出完整 36 类，含工程 2 号。两版的统计口径见[验证报告](verification/README.md)。

**与队内 C++ 的边界**　当前交付是可独立运行的 Python/OpenVINO CPU 识别模块。队内 C++ 仍按方形 640×640 预处理，现有 YAML 只改模型路径无法执行本包的矩形输入和多网络调度。C++ 使用的角点顺序为左上、右上、右下、左下，对应本包下标 `[0, 3, 2, 1]`。本包不修改队内配置、白名单、启动脚本或二进制，不包含相机驱动和控制功能。
