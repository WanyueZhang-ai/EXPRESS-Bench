# Intern-Decision-4B 决策与 generate QA 全量评测

原实验于 2026-11-30 启动，并于 2026-11-30T18:55:13.165694+08:00 完成。EXPRESS-Bench 原顺序 2,044 道 Fine-EQA 题，随机种子 42，GPU 0、1、2、3、5、6、7。Prismatic 负责视觉方向评分，TSDF 负责导航，Intern-Decision-4B 负责区域选择、停止判断和原始 EAC 评分。最终回答由 Intern-Decision-4B 的 model.generate 生成；探索停止时使用当前 RGB 帧，达到步数上限时使用无图像提示。

随后使用本地 Qwen3.5-4B 对**同一批最终图像、问题、参考答案和生成回答**逐题重新进行 EAC 评分。导航和问答均未重跑。两种评分使用同一个 evaluation.py::score 计算指标。

| 设置 | 题数 | C ↑ | C* ↑ | E_path ↑ | d_T ↓（m） | EAC 准确性 5/5 |
|---|---:|---:|---:|---:|---:|---:|
| **本次 Intern 决策 + Intern generate 回答 + Qwen3.5-4B EAC 复评** | **2044** | **54.61** | **65.47** | **32.42** | **5.72** | **1086/2044** |
| 本次 Intern 决策 + Intern generate 回答 + 原始 Intern EAC | 2044 | 44.33 | 53.51 | 28.25 | 5.72 | 76/2044 |
| [上一轮 Intern 决策 + Qwen3.5-4B 回答 + Qwen3.5-4B EAC 复评](../intern-all-calls-20261129/report.md) | 2044 | 52.69 | 62.95 | 32.01 | 5.74 | 1027/2044 |
| [上一轮 Intern 决策 + Qwen3.5-4B 回答 + 原始 Intern EAC](../intern-all-calls-20261129/report.md) | 2044 | 44.59 | 54.07 | 28.62 | 5.74 | 104/2044 |

在本次**同一批**导航结果和回答上，Qwen 复评相对原始 Intern 评分：C +10.27、C* +11.96、E_path +4.18，d_T 不变。Qwen 将 1086 题评为准确性 5/5，Intern 将 76 题评为 5/5。这里的 5/5 是评分模型给出的最高等级，不是人工核验正确率。

与上一轮对比时，使用相同 Qwen 评分器的两行差值为 C +1.92、C* +2.52、E_path +0.41、d_T -0.01 m；使用相同 Intern 评分器的两行差值为 C -0.26、C* -0.56、E_path -0.37、d_T -0.01 m。两轮导航步数、路径长度和终点距离同时相同的题目为 313/2044，因此跨轮指标差异也包含导航结果变化，不能单独归因于 QA 模型。

C* 是 EAC 准确性等级经 5 分归一化后的均值；C 再乘视觉 grounding；E_path 再乘参考测地距离与记录路径长度之比；d_T 是有限终点目标距离均值。本次有限路径 2044/2044，有限终点距离 2008/2044。Qwen 复评的 grounding 分布为 0:805、0.5:0、1:1239；准确性分布为 0:3、1:704、2:213、3:21、4:17、5:1086。原始 Intern EAC 的 grounding 分布为 0:535、0.5:260、1:1249；准确性分布为 1:760、2:182、3:139、4:887、5:76。

Qwen 复评使用仓库原有的 prompt/evaluation.txt 和 Qwen3.5-4B 推理接口。第 194 题的原始输出含解释文字，但首尾重复的分数对均为 0,1；汇总采用该一致分数，原文保存在[复评原始评分](qwen_eac_reeval/scores.jsonl)。另有 3 题的准确性得分为 0，超出提示词要求的 1–5 范围；指标按 evaluation.py::score 的既有裁剪规则计算。模型路径、提示词哈希、原始结果哈希、分布和完整精度指标见[Qwen 复评汇总](qwen_eac_reeval/summary.json)。[Qwen 复评逐题指标字段](qwen_eac_reeval/results_qwen_eac.jsonl)和[可续跑评分脚本](qwen_eac_reeval.py)一并保存；脚本使用[静态结果读取器](safe_result_reader.py)提取原始结果字段，不执行 pickle 中的对象构造。

原始产物：[逐题结果 JSONL](results_original.jsonl)、[并行汇总](parallel_summary.json)、[Intern 评测统计](evaluation.json)、[运行清单](manifest.json)、启动日志 `launcher.log`（本地保留）。原始分片、图像及 worker 日志位于 /tmp/express-intern-full-generate-qa-20261130。worker 日志中出现 2044 次 Habitat SSD Load Failure 告警，上一轮的 worker 日志也出现 2044 次。本次代码路径关闭语义传感器并使用 RGB-D 观测，已有逐题 RGB 图像；该告警对 Habitat 其他内部状态的影响尚未核实。

> GitHub 归档说明：原始 pickle、分片和图像保留在本地；逐题标量字段已导出为标准 JSONL。
