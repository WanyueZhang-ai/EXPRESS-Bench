# Fine-EQA/Intern-Decision-4B + Qwen3.5-4B 全量对比

数据为 EXPRESS-Bench 原顺序的 2,044 道 Fine-EQA 题。本次沿用 Prismatic 视觉感知、TSDF 导航及原有 FBE/GOE 规划流程；Intern-Decision-4B 负责区域选择、探索停止和原始 EAC 评分，Qwen3.5-4B 负责最终回答。7 个 worker 于 2026-11-29 20:20（北京时间）全部完成，合并结果包含 2,044 个互不重复的题目索引。随后使用 Qwen3.5-4B 对本次保存的最终图像、问题、参考答案和生成答案重新进行 EAC 评分，没有重跑导航或问答。两种评分均使用同一 `evaluation.py::score` 汇总。

| 设置 | 题数 | C ↑ | C* ↑ | E_path ↑ | d_T ↓（m） | EAC 评为 5/5 的题数 |
|---|---:|---:|---:|---:|---:|---:|
| 论文 Fine-EQA（Table 2） | 全量基准 | 40.55 | 63.95 | 16.22 | 6.43 | 未报告 |
| 本地 Qwen3-VL-8B | 2,044 | 51.72 | 73.32 | 27.11 | 5.52 | 1176/2044 |
| 本地 Qwen3.5-4B | 2,044 | 51.55 | 62.91 | 28.44 | 5.58 | 1033/2044 |
| **本次 Intern 决策 + Qwen3.5-4B 回答，Qwen3.5-4B 复评 EAC** | **2,044** | **52.69** | **62.95** | **32.01** | **5.74** | **1027/2044** |
| 本次 Intern 决策 + Qwen3.5-4B 回答，原始 Intern EAC | 2,044 | 44.59 | 54.07 | 28.62 | 5.74 | 104/2044 |
| 本地 Qwen3-VL-8B，前 100 | 100 | 55.10 | 77.40 | 29.41 | 5.05 | 64/100 |
| 本地 Qwen3.5-4B，前 100 | 100 | 57.20 | 71.40 | 38.48 | 6.15 | 62/100 |
| 原始 Intern-Decision（vlm_state + 规划候选） | 100 | 35.50 | 68.80 | 15.09 | 7.56 | 53/100 |
| 原始 Intern-Decision（decision_image + 规划候选） | 100 | 40.40 | 70.80 | 10.58 | 6.60 | 55/100 |
| 原始 Intern-Decision（decision_image + 直接动作） | 100 | 27.40 | 66.20 | 26.57 | 6.89 | 50/100 |
| 原始 Intern checkpoint + harness | 100 | 28.50 | 67.60 | 28.50 | 6.76 | 51/100 |
| PPO20 checkpoint + harness | 100 | 24.70 | 64.40 | 23.82 | 7.08 | 49/100 |

使用同一个 Qwen3.5-4B 评分器时，本次 Intern 决策运行相对上一轮本地 Qwen3.5-4B 全量运行，C +1.14、C* +0.04、E_path +3.57、d_T +0.16 m。两轮的导航轨迹和最终图像不同，因此这些汇总差异不能单独归因于区域选择、停止判断或回答。对本次**同一批**轨迹和答案，只更换 EAC 评分器，Qwen 复评相对原始 Intern 评分的差为：C +8.09、C* +8.87、E_path +3.39，d_T 不变。5/5 一列是**评判模型给出最高等级的题数**，不是独立人工判定的正确题数；Qwen 复评为 1027 题，原始 Intern 评分为 104 题。这说明评分器选择对本次指标影响明显。

`C*` 是 EAC 准确性等级经 5 分归一化后的均值；`C` 再乘视觉 grounding，`E_path` 再乘参考测地距离与记录路径长度之比，`d_T` 是终点到目标的测地距离均值。`d_T` 只统计有限的终点测地距离，本次为 2007 题，上一轮 Qwen3.5-4B 为 2004 题。本次两种 EAC 汇总及上一轮 Qwen3.5-4B 的四项值均使用各自逐题结果和同一评估函数复算；论文、本地 Qwen3-VL-8B 及前 100 题历史行沿用[上一轮报告](../qwen35-4b-full-20261128/report.md)的数据及其口径说明。

复评使用与上一轮 Qwen3.5-4B 相同的 `prompt/evaluation.txt` 和 Qwen 推理接口，逐题原始评分保存在[复评明细](qwen_eac_reeval/scores.jsonl)。其中 1 题的模型输出重复了相同的分数对，并带有额外的 `</think>` 标记；复评汇总仅提取这两个一致的分数，原始输出保留在明细中。复评后的[完整逐题结果 JSONL](qwen_eac_reeval/results_qwen_eac.jsonl)、[指标与分布](qwen_eac_reeval/summary.json)和[可续跑脚本](qwen_eac_reeval.py)均已保存。原始 [逐题结果 JSONL](results_original.jsonl) 仍保留 Intern 的 EAC 评分。

运行配置见[manifest.json](manifest.json)及其记录的 `InternDecision_scripts/config_intern_full_qwen_qa.yaml`，随机种子为 42，使用 GPU 0、1、2、3、5、6、7。Intern 区域和停止阈值均为 0.5，最多选择 3 个区域。截至本轮 2026-11-29 完成时，Intern 直接生成最终答案的配置只完成单题组件测试；它在 2026-11-30 完成了[单独的 2,044 题全量运行](../intern-generate-qa-20261130/report.md)。`manifest.json` 中的 `launch.status: running` 是启动时快照；完成状态以[最终汇总](parallel_summary.json)和原始运行目录中的 worker `progress.json` 为准。

GitHub 归档保存了原始[逐题标量结果](results_original.jsonl)、[最终汇总](parallel_summary.json)、[启动清单](manifest.json)和[代码快照](code_snapshot/)；启动器日志 `launcher.log` 仍在本地运行目录。逐题图像及分片日志仍位于 `/tmp/express-intern-full-qwen-qa-20261129/`。Habitat worker 日志共出现 2,044 次 `SSD Load Failure`，但所有题目均产出结果；该告警对语义观测的影响尚未核实。

> GitHub 归档说明：原始 pickle 和图像保留在本地；逐题标量字段已安全导出为标准 JSONL。清单中的 `running` 是启动快照。
