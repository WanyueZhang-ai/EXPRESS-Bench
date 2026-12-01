# EXPRESS 变体与实验结果索引（2026-10 至 2026-12）

本目录把实现版本、实验设置和结果放在一起。表中的 `C`、`C*`、`E_path` 是 `evaluation.py::score` 给出的百分制指标，`d_T` 是有限终点测地距离的均值（米，越低越好）。`C*` 来自模型给出的 EAC 答案准确性等级，**不是人工核验的正确率**。不同评分器、题目子集或导航预算的行不能直接解释为单个组件的因果增益。

## 代码按功能归类

| 功能 / 变体 | 代码位置 | 状态与实验 |
| --- | --- | --- |
| 原版 Fine-EQA、Jev 路由、Intern 的 `vlm_state` / `decision_image` / `decision_objects` / `direct_actions` | [`main`](../../main.py)、[`InternDecision_scripts`](../../InternDecision_scripts)、[`Jev_scripts`](../../Jev_scripts) | 历史全量和前 100 题对照见 [PPO20 报告](qa100-ppo20-20261123/report1123.md) 与 [扩展交互报告](intern-modes-expanded-analysis.html)；部分历史运行没有精确启动清单。 |
| 共享 episode 记忆、联合动作决策、Habitat VLN 任务适配、PPO 基线 | [`codex/intern-decision-harness-rl`](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/intern-decision-harness-rl) | [100 题基线与 PPO20](qa100-ppo20-20261123/report1123.md)；训练集为 20 题同语料场景不重叠抽样。 |
| Intern 负责区域、停止、EAC；最终答案可选 Qwen3.5 或 Intern `generate` | [`codex/intern-all-backends-20261129`](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/intern-all-backends-20261129) | 两种答案后端均已完成 2,044 题运行；见下表。 |
| Qwen3.5 本地替换、QA 浏览器、报告生成、VLN 映射与奖励选项 | [`codex/local-features-20261201`](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/local-features-20261201) | [Qwen3.5 全量基线](qwen35-4b-full-20261128/report.md)；QA 浏览器有本地接口和前端测试。 |
| 几何候选与证据感知的主动探索 | [`codex/evidence-aware-active-perception`](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/evidence-aware-active-perception) | [实现记录](https://github.com/WanyueZhang-ai/EXPRESS-Bench/blob/codex/evidence-aware-active-perception/docs/superpowers/plans/2026-10-21-evidence-aware-active-perception.md)记载 1 题 Habitat 接线验证；尚无 100/2,044 题质量对照。 |
| 可选轻量/详细效率剖析、可复现抽题及报告 | [`codex/efficiency-analysis`](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/efficiency-analysis) | [相同 10 题、四配置效率分析](efficiency/intern_efficiency_analysis.md)；各组机器可读汇总在 `efficiency/eff_*_detailed/`。 |
| 早期 Intern 运行时修复 | [`intern-fixes`](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/intern-fixes) | 历史分支，基于较早提交；保留其修复与测试，不作为当前主线直接合并依据。 |

## 历史 2,044 题模式对照

以下为较早本地运行的汇总，来自[扩展分析报告](intern-modes-expanded-analysis.html)的全量表；[机器可读摘要](historical-variants-summary.json)保留覆盖数及有限 `d_T` 分母。原始 pickle 和图像仍在本地；逐题标量结果已导出为 JSONL。JEV 语义 oracle 使用当前视野语义信息，属于特权输入，且历史调用出现大量 HTTP 402 回退；历史运行与下面的新运行也未保持完全相同的模型和环境。

| 历史条件 | C ↑ | C* ↑ | E_path ↑ | d_T ↓ | 逐题结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| Fine-EQA / Qwen3-VL-8B | 51.72 | 73.32 | 27.11 | 5.52 | [JSONL](historical/qwen3_vl_baseline.jsonl) |
| JEV fair / Qwen 回答与评分 | 27.73 | 67.01 | 4.17 | 6.27 | [JSONL](historical/jev_fair.jsonl) |
| JEV semantic oracle / Qwen 回答与评分 | 26.52 | 66.13 | 2.81 | 6.58 | [JSONL](historical/jev_semantic_oracle.jsonl) |
| Intern `decision_image` / Qwen 回答与评分 | 48.47 | 74.08 | 11.02 | 6.12 | [JSONL](historical/intern_decision_image.jsonl) |
| Intern `vlm_state` / Qwen 回答与评分 | 39.30 | 70.30 | 15.46 | 6.70 | [JSONL](historical/intern_vlm_state.jsonl) |
| Intern `decision_objects` / Qwen 回答与评分 | 32.94 | 66.76 | 2.89 | 7.02 | [JSONL](historical/intern_decision_objects.jsonl) |
| Intern `direct_actions` / Qwen 回答与评分 | 33.60 | 70.08 | 32.04 | 7.15 | [JSONL](historical/intern_direct_actions.jsonl) |

`direct_actions` 有大量零路径题，路径效率权重会饱和；较高 `E_path` 不能单独说明导航更好。

## 2026-11 新全量 2,044 题

| 决策 / 最终回答 / EAC 评分器 | C ↑ | C* ↑ | E_path ↑ | d_T ↓ | 原始证据 |
| --- | ---: | ---: | ---: | ---: | --- |
| 原版 Fine-EQA / Qwen3.5-4B / Qwen3.5-4B | 51.55 | 62.91 | 28.44 | 5.58 | [报告](qwen35-4b-full-20261128/report.md)、[汇总](qwen35-4b-full-20261128/parallel_summary.json)、[逐题 JSONL](qwen35-4b-full-20261128/results_original.jsonl) |
| Intern 区域与停止 / Qwen3.5-4B / Intern | 44.59 | 54.07 | 28.62 | 5.74 | [报告](intern-all-calls-20261129/report.md)、[汇总](intern-all-calls-20261129/parallel_summary.json)、[逐题 JSONL](intern-all-calls-20261129/results_original.jsonl) |
| **同一轮轨迹与回答 / Qwen3.5-4B 复评 EAC** | **52.69** | **62.95** | **32.01** | **5.74** | [复评汇总](intern-all-calls-20261129/qwen_eac_reeval/summary.json)、[逐题 JSONL](intern-all-calls-20261129/qwen_eac_reeval/results_qwen_eac.jsonl) |
| Intern 区域与停止 / Intern `generate` / Intern | 44.33 | 53.51 | 28.25 | 5.72 | [报告](intern-generate-qa-20261130/report.md)、[汇总](intern-generate-qa-20261130/parallel_summary.json)、[逐题 JSONL](intern-generate-qa-20261130/results_original.jsonl) |
| **同一轮轨迹与回答 / Qwen3.5-4B 复评 EAC** | **54.61** | **65.47** | **32.42** | **5.72** | [复评汇总](intern-generate-qa-20261130/qwen_eac_reeval/summary.json)、[逐题 JSONL](intern-generate-qa-20261130/qwen_eac_reeval/results_qwen_eac.jsonl) |

复评只更换 EAC 评分器，没有重新运行导航或问答。跨不同日期的运行则可能同时改变轨迹与最终观察；不能把表中差值单独归因于 Intern 决策或 QA 后端。两次 Intern 运行均记录了 2,044/2,044 个互不重复题号。原始 Qwen3-VL-8B 历史全量值及其限制见 [Qwen3.5 报告](qwen35-4b-full-20261128/report.md)。

## 100 题 PPO 与 10 题效率对照

[完整 PPO20 报告](qa100-ppo20-20261123/report1123.md)包含 20 次训练更新、场景不重叠抽样、四步匹配对照、完整步数对照、成对 bootstrap 与行为诊断。完整步数下，原 checkpoint 的 `C/C*` 为 28.5/67.6，PPO20 为 24.7/64.4；平均探索步数为 2.30/29.79。成对 `C*` 差值的 95% 区间为 `[-10.2, +3.8]` 个百分点；不能称为稳定提升。机器可读 [基线](qa100-harness-baseline-20261123/parallel_summary.json)、[训练后](qa100-ppo20-20261123/after-fast/parallel_summary.json)、[成对分析](qa100-ppo20-20261123/analysis_full.json)和 [训练日志指标](qa100-ppo20-20261123/train-eac-v2/metrics.jsonl)一并保存。四组各 100 题的逐题导出：[原始基线](qa100-harness-baseline-20261123/results_original.jsonl)、[四步基线](qa100-ppo20-20261123/baseline-cap4/results_original.jsonl)、[四步 PPO](qa100-ppo20-20261123/after-cap4/results_original.jsonl)、[完整步数 PPO](qa100-ppo20-20261123/after-fast/results_original.jsonl)；[基线按题型汇总](qa100-ppo20-20261123/baseline_summary.json)及各运行的 manifest 也已归档。

[四配置效率报告](efficiency/intern_efficiency_analysis.md)对同一 10 题测量运行时间、模型调用、fallback 和进程显存峰值。该实验使用 `detailed` profiling，含同步与 hook 开销；不能直接当作生产吞吐或全量质量排名。

## 归档口径与验证

- 全量 JSONL 从原始 `results.pkl` 通过[静态 pickle 读取器](intern-generate-qa-20261130/safe_result_reader.py)提取九个标量字段；它不执行 pickle 对象构造。全部七种历史模式和三次新全量导出均核对题号 `0..2043` 恰好一次；四组 PPO 导出均核对题号 `0..99` 恰好一次。原始 `NaN/Infinity` 距离在公开 JSONL 中写为 `null`，聚合指标沿用原始运行结果。
- 报告和 manifest 保存原机器的绝对路径与启动时状态作为溯源信息；其中一些 `running` 字段是启动快照，最终状态以 `result_count=2044` 的汇总和报告为准。模型权重、HM3D 数据、图像、视频、临时日志和 pickle 未纳入 Git 历史。
- 2026-12-01 在 `express-intern` 环境复测：本地功能分支 `94 passed, 6 subtests passed`；全调用 `87 passed, 3 subtests passed`；主动感知 `103 passed`；效率分析 `114 passed`；早期修复 `61 passed`；QA 浏览器 Node 测试 `2 passed`。命令为 `python -m pytest -q tests`（本地功能分支需设置 `LD_LIBRARY_PATH` 指向环境的 `lib`），以及 `node --test tests/qa_browser_logic.test.mjs`。这些是单元/接口测试，不能代替全量 Habitat 复跑。
