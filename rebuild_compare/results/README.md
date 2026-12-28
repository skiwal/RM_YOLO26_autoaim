# 实验结果索引

[四路线结论](../README.md) · [详细分析](../REPORT.md) · [复现顺序](../docs/reproduce.md)

此目录保存本轮实验的只读快照。复跑默认写入 `rebuild_compare/work/`。表格、分组统计和计时保留原数值，归档时去掉机器上的绝对路径、原图及逐帧检测数组。训练曲线和分模型 JSON 按名称归并，以便 GitHub 浏览。原始网络定义基于 `d1f39b1`。

## 如何选择结果

| 文件 | 回答的问题 |
| --- | --- |
| [team_scores.csv](team_scores.csv) · [team_detail.json](team_detail.json) | 队内 0.70、G/1/3、NMS 0.30、最终 >0.80 各步还剩多少，按贴纸如何分布 |
| [scores.csv](scores.csv) | 827 行全类别评分，按 `tag`、`group` 和 `op` 共同定位一行 |
| [validation.csv](validation.csv) | 原验证集的 85 个实验记录，含排序 AP50 及固定 0.25 的命中、精确率和原图角点 |
| [paired.json](paired.json) | 同一个目标上新增、丢失、共同命中的数量和误差。二元数组顺序为原 v5、当前方案 |
| [classification_audit.json](classification_audit.json) | 贴纸与颜色错误、训练和主路哨兵宽高差异 |
| [datasets.json](datasets.json) | 分组图片数、标注、类别、来源序列、重叠数和归档 SHA-256 |
| [training.json](training.json) | 21 份实验曲线。损失字段由各训练脚本定义，只宜在同一任务中比较 |
| [geometry.json](geometry.json) · [训练候选](c_cache_train.json) · [验证候选](c_cache_val.json) | 标注框与模型候选两种条件下的裁剪和增强审计 |
| [proposals.json](proposals.json) · [funnel.json](funnel.json) | 三级联各环节，按候选数比较命中、角点诊断与完整识别 |
| [quality_train.json](quality_train.json) · [sweep_q_u_shape_k5.json](sweep_q_u_shape_k5.json) · [processing.json](processing.json) | 打分参数、初版空间头的粗筛扫描、各阶段调用次数与耗时 |
| [graphs.json](graphs.json) · [artifacts.json](artifacts.json) | 5 个参考模型和 28 个导出图的算量、形状与 SHA-256，以及权重和置信度参数的哈希 |
| [a_teacher_check.json](a_teacher_check.json) · [d_spec.json](d_spec.json) · [ports.json](ports.json) | 教师角点头对齐、独立主干规格和 9 个适配器的回算误差 |
| [model_budget.json](model_budget.json) | 按主 30 FPS 加四路各 15 FPS 推算的卷积工作量 |
| [five.json](five.json) · [five_summary.json](five_summary.json) | 五路固定节拍、队内筛选、每轮迟到和跳帧及汇总 |
| [single.json](single.json) · [single_summary.json](single_summary.json) · [stages.json](stages.json) | 单路全类 0.70 与阶段剖析 0.25。均为桌面 OpenVINO CPU 回放 |

## 字段与分母

- `gt` 是参与该项判定的总目标数。`tp` 是按分数排序、类别一致且 IoU ≥0.5 的一对一匹配数。精确率用预测数作分母，召回率用 `gt` 作分母。未定义的指标留空。
- `smallgt`、`smalltp` 以原图框面积开方并缩放到 640 长边后小于 32 为界。`mean_px`、`p95_px` 以命中的对象为样本，先对每个对象的四点欧氏距离取平均，再统计分布。
- `success5` 是命中且四点平均误差小于 5 px 的个数。`all_four_under5` 是四个点误差各自都小于 5 px 的目标占全部目标的比例。两项的单位和严格程度不同。
- `op=val_p92` 的门槛来自原验证集，再固定用于其他组。`descriptive_p90` 与 `descriptive_p95` 在被测组上事后选择，不能用作独立验证。不同导出图的分数没有统一校准，AP50 也受保留候选的分数下限影响。
- `cores` 为进程 CPU 秒数除以经过秒数。五路 `age` 从应到时算起，`service` 从开始处理时算起。按时帧数为 `done - late`。功耗需要实测，本目录无板端瓦特或焦耳数据。

可在仓库根执行 `python -B -m rebuild_compare audit`。该命令用标准库复核已提交表格和汇总。完整重算需要本地模型或原始预测。
