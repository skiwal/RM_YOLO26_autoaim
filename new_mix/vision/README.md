# 本地图片与视频复核

在 `new_mix` 目录下运行 [run.py](../run.py)。输入是本地文件。默认处理全部可解码帧，只向终端输出一行 JSON 摘要。保存的图片、视频和逐帧数据需要使用新文件名，父目录会自动创建。

## 快速开始

```bash
python run.py frame.jpg --mode A0 --scene 2 --output check.png
python tools/build.py
python run.py clip.mp4 --scene 2 --limit 300 --jsonl frames.jsonl --output review.mp4
python run.py clip.mp4 --scene 5 --mode A2QGS
```

将 `frame.jpg` 和 `clip.mp4` 换成本地文件。第一条使用基线，不依赖本项目的 C++ 动态库。其余模式首次使用前需运行 [构建脚本](../tools/build.py)。视频逐帧跟踪时，每次运行命令从一条新轨迹开始。

| 参数 | 说明 |
|---|---|
| `--mode` | 默认 `A2QG`。可选 `A0`、`A1`、`A2`、`A1QG`、`A2QG`、`A2QGS` |
| `--scene` | 相机近似参数组，2 为近距俯视，3 和 5 为对应距离的近似平视。默认 2。数值只选择预设，不能当作测距结果 |
| `--limit` | 取前 N 帧。默认 0 表示处理至视频结束 |
| `--jsonl` | 每个解码帧一行，含无检测、建模预热和短时丢失的帧 |
| `--output` | 图片用 PNG 或 JPEG，视频用 MP4（mp4v）或 AVI（MJPG）。视频保留声明帧率，不含音轨。编码支持取决于本地 OpenCV |

`A1` 全密度扫描，`A2` 横纵步长均为 2。后缀 `Q` 使用 C++ 拟合外框边缘，`G` 使用 C++ 四板估计器，`S` 让侧板补搜在单尺度分数足够明确时提前结束。基线和各加速版本均使用本地模型。叠图只需要 OpenCV 和 NumPy，不依赖桌面窗口和系统字体。

## 如何看图

输入要求 16∶9，其他尺寸的同画幅素材会直接等比缩放到 1280×720。视频按 OpenCV 报告的固定帧率计算时间步长，至少 5 FPS。变帧率素材若需真实时间间隔，应在调用 [Pipeline](../armor/pipeline.py) 时自行提供相邻帧的时间差。

叠图为 1600×900。左上角完整保留 1280×720 推理画面，原点与 JSONL 坐标一致。右栏为车心固定的俯视示意图，底栏为四个板位的像素坐标。

| 标记 | 含义 |
|---|---|
| 绿色实线、白色角点、OBS | 本帧检测器输出且已关联到四板模型的实测框 |
| 蓝色虚线、EST | 当前没有实测框，四角由模型重投影得到 |
| 灰色实线 | 检测器报出但未被当前轨迹采用的候选 |
| 橙色十字 | 图像内表示含车体平移的 100 ms 后预测中心。俯视图内只表示相对车心的 100 ms 后转角 |
| `--` | 没有相应观测、模型或预测，避免用零坐标代替缺失值 |

模型至少成功拟合 6 次后才会给出预测。单图可以显示已关联的观测和未观测板估计，无法建立时间序列，因此没有未来中心。若短时无观测，右栏显示 `GAP` 与间隔，模型最多沿用约 150 ms，期间的推算不计入实测。A–D 是同一跟踪段的相对板号。俯视示意图没有物理尺寸标定。

## 数据约定

- 每行 `frame` 从 0 开始，`seconds` 为帧号乘以 `dt`。单图的 `fps` 为 `null`，初始 `dt` 取 1/60 秒。`input_width`、`input_height` 是解码尺寸。`width`、`height` 是推理尺寸。所有推理坐标以推理画面左上角为原点，x 向右，y 向下。若需按像素中心映回未缩放原图，可用 `(x + 0.5) * input_width / width - 0.5`，y 同理。
- `detections` 保留类别、名称、分数、四角 `q` 和来源 `source`。角点顺序为左上、左下、右下、右上。来源 `hybrid` 为主检测，`classicgreen` 为整帧回退，`side` 为侧板补搜。补入结果附在末尾。
- `model` 尚未建立或已重置时为 `null`。`model.obs` 的字符串键 `0` 到 `3` 分别对应 A 到 D。底栏实测中心为四角算术平均，`model.current` 为模型当前四板中心，`model.future` 为未来中心。两者都按 A 到 D 顺序排列。预测允许落在画面外，绘制时裁掉越界部分，数据保留原值。
- 摘要里 `frames` 是处理帧数，`with_detections`、`with_model`、`with_forecast` 分别统计有候选、有轨迹状态、有未来中心的帧数。`detections` 和 `observed_plates` 是跨帧累加的候选数和已关联板数。没有逐板参考标注时，这些计数无法直接给出精确率或召回率。

已有推理循环可以直接复用 [叠图函数](overlay.py)。它会复制原图，不改变输入数组和推理结果。

```python
from armor import Pipeline
from vision.overlay import draw

engine = Pipeline(scene=2, version="A2QG")
for i, bgr in enumerate(frames):
    result = engine.step(bgr, 1 / 60)
    panel = draw(bgr, result, frame=i, seconds=i / 60, mode="A2QG", scene=2)
```
