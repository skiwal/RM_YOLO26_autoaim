# RM YOLO26 装甲板识别

本仓库研究如何在保留 36 类和四角点的条件下，降低 RoboMaster 装甲板识别的计算负载。`develop` 分支的四路线对比实验集中在 [rebuild_compare/](rebuild_compare/)。原始训练脚本与 [项目交接文档](HANDOFF.md) 保留在根目录。

## 本轮结论

**先在四路全向试用轻量三级联，主相机保留 v5 系列。** 按队内 G、1、3 筛选规则，全向小目标命中从 73/104 增至 95/104，命中目标的原图角点平均误差从 1.59 px 增至 1.83 px。主路若也切换，新级联只命中 142/201，低于原 v5 和缩宽 v5 的 154/201。

主路使用缩宽 v5、四路全向使用新级联，按主 30 FPS 加四路各 15 FPS 回放，进程 CPU 占用中位数从 2.462 核降至 0.840 核，降低 **65.9%**。这是 i5-13600K 上的 OpenVINO CPU 短时回放结果。RK3576 的实时性、温度和整板功耗仍待实测。

| 入口 | 内容 |
| --- | --- |
| [四路线说明与快速开始](rebuild_compare/README.md) | YOLO26、ArmorNet、三级联、独立主干的改动和取舍 |
| [详细实验报告](rebuild_compare/REPORT.md) | 逐项对照、主路和全向差异、原图角点、漏检与负载 |
| [复现实验](rebuild_compare/docs/reproduce.md) | 数据来源、训练顺序、模型校验与评估命令 |
| [RK3576 回放](rebuild_compare/docs/rk3576.md) | 模型清单、五路调度、时延和功耗记录 |
| [实验结果](rebuild_compare/results/) | 评分表、训练记录、原始计时、校验值 |

在仓库根目录运行 `python -B -m rebuild_compare audit` 即可用 Python 标准库核对随仓库提交的表格和计时汇总。原图、权重及临时缓存按仓库约定单独管理。
