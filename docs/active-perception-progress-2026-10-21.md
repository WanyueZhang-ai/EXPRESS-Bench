# EXPRESS 上 Active Perception 的探索进展

> 截至 2026-10-21。本文汇总本地已完成的实验，重点讨论决策层是否让智能体更有效地获取回答问题所需的视觉证据。全量比较覆盖相同的 2,044 道 EXPRESS 题；效率实验另取相同的 10 道题。文中的“准确”主要指自动 EAC 评分，未经逐题人工复核。

## 1. 两个基准与研究问题

**[EXPRESS-Bench](https://arxiv.org/abs/2503.11117)** 是探索感知的具身问答基准，包含 777 条探索轨迹和 2,044 个问题—轨迹对。智能体在 3D 场景中移动、获取视图，再回答问题。其 Fine-EQA 基线结合目标导向探索（GOE）与前沿探索（FBE）；EAC 同时考察答案和终止观察是否提供了视觉依据。因此本项目的核心问题是：**决策器何时停、选 GOE 还是 FBE、去哪个候选点，能否以更少的探索成本取得更可靠的证据？** [论文](https://arxiv.org/abs/2503.11117)；[本地实现](../README.md)。

**[ESI-Bench](https://arxiv.org/abs/2605.18746)** 在 OmniGibson 中考察更广的感知—行动闭环，包含 10 个大类、29 个子类；任务可能需要移动、观察和操作来发现遮挡、物体状态或功能信息。[官方仓库](https://github.com/ESI-Bench/ESI-Bench)将主动取证作为核心能力。它为 EXPRESS 的主动观察研究提供后续迁移场景，但两者的动作空间、场景变化和指标不同，当前 EXPRESS 分数不能直接推论为 ESI-Bench 成绩。

## 2. 当前结论

1. **替换探索决策器尚未超过本地 Fine-EQA 基线。** 四种 Intern-Decision 全量设置中，当前 RGB 图像决策的 `C=48.47` 最高，但仍低于同题 Qwen/Fine-EQA 基线的 `51.72`；路径效率 `E_path=11.02`，低于基线的 `27.11`。它的答案分 `C*=74.08` 略高于基线的 `73.32`，说明“答得像对”和“探索到可支持答案的证据”需要分开看。
2. **决策输出与规划候选之间的接口是最明确的工程瓶颈。** 图像设置 65,949 次决策中有 36,452 次 `invalid_target` 回退（55.27%）；Jev fair 的 84,870 次决策中也有 31,384 次同类回退。大量调用付出了成本，实际执行却由基线规则接管，现有成绩不能全归因于新决策器。
3. **语义对象摘要没有自然带来更好的主动探索。** `decision_objects` 具有当前视野的语义传感器信息，属于特权输入；其 `C=32.94`、`E_path=2.89`，平均路径 257.10 m。它每次决策很快，但经常重复 GOE、很少主动停止。
4. **直接动作的高 `E_path` 是指标需要警惕的例子。** `direct_actions` 得到 `E_path=32.04`，但 `C=33.60`、终点距目标 `d_T=7.15 m`；238/2,044 题的记录路径为零，1,712 题的路径短于参考距离，使路径比取满值。高分并不证明已充分探索。
5. **Jev oracle 的全量结果暂不能检验“增加语义信息是否有帮助”。** Oracle 日志有 60,583 次 HTTP 402 回退，波及 1,389/2,044 题。它的低分混合了服务故障、路由和输入效果。

证据来自[全量分析报告](../express_expanded_analysis.html)、[基线与 Jev 指标快照](../report_validation.json)、[Jev fair 汇总](../experiment_result/experiment_result_jev_8gpu/parallel_summary.json)和[oracle 汇总](../experiment_result/experiment_result_jev_oracle_8gpu/parallel_summary.json)。四组 Intern 的进度文件（[图像](../experiment_result_intern_decision_image_fixed/progress.json)、[状态](../experiment_result_intern_vlm_state_fixed/progress.json)、[对象](../experiment_result_intern_decision_objects_fixed/progress.json)、[直接动作](../experiment_result_intern_direct_actions_fixed/progress.json)）均为 2,044/2,044；详细诊断可在全量报告中按设置和题目核对。

## 3. 做过什么，结果如何

本地对照先用 Fine-EQA 的感知、TSDF 地图与 GOE/FBE 规划，由 Qwen 负责最终回答及 EAC 评分；然后分别试了 Jev fair、当前视野语义 oracle，以及 Intern-Decision-4B 的四种输入/动作方式。Intern 四组**都仍由 Qwen 生成最终答案并评分**，因此下表主要比较探索策略，不是 Intern 的自由文本回答能力。`decision_objects` 和 Jev oracle 使用语义传感器，不能当作公平 RGB 输入条件。[设置说明](../express_expanded_analysis.html)；[Intern 配置与接口](../InternDecision_scripts/README.md)。

| 设置（均为 2,044 题） | 决策所见 / 动作空间 | C ↑ | C* ↑ | E_path ↑ | d_T ↓（m） |
| --- | --- | ---: | ---: | ---: | ---: |
| 本地 Qwen/Fine-EQA 基线 | 原有 VLM + TSDF + GOE/FBE | **51.72** | 73.32 | 27.11 | **5.52** |
| Jev fair | VLM/TSDF 摘要 + 候选，选择停/模式/目标 | 27.73 | 67.01 | 4.17 | 6.27 |
| Jev semantic oracle * | 加入当前视野语义信息 | 26.52 | 66.13 | 2.81 | 6.58 |
| Intern `decision_image` | 当前 RGB + 规划候选 | 48.47 | **74.08** | 11.02 | 6.12 |
| Intern `vlm_state` | 上游 VLM/TSDF 文本状态 + 候选 | 39.30 | 70.30 | 15.46 | 6.70 |
| Intern `decision_objects` * | 当前可见语义物体 + 候选 | 32.94 | 66.76 | 2.89 | 7.02 |
| Intern `direct_actions` | 当前 RGB，直接选前进/转向/停止 | 33.60 | 70.08 | **32.04†** | 7.15 |

`*` 特权语义输入；oracle 还受 HTTP 402 影响。`†` 直接动作的路径比大量饱和，不能按这一列将其评为最佳导航策略。`d_T` 只对终点到目标测地距离为有限值的题目取均值，各行有效题数不同（例如基线 2,009、图像 1,989）；需与覆盖率一起解释。`C*` 是答案自动评分，`C` 再乘视觉 grounding，`E_path` 再乘参考距离与实际路径的比值。[指标定义与各行分母](../express_expanded_analysis.html)。论文原始 Fine-EQA 使用不同的问答/评分模型，本地数值不能直接当作论文复现差值。

表中尚未给出按题配对的置信区间或人工评分复核，数值差异的统计显著性与评分稳定性仍待检验。

**成本线索。** 全量日志中，Intern 图像调用平均约 8.66 s/次，文本状态约 0.25 s/次，语义对象约 0.36 s/次；但文本方式还要支付上游感知与规划费用。另一次同题 10 题的 `detailed` 测试，图像、状态、对象、直接动作的总时长分别约 69.0、45.4、33.5、53.6 分钟。该模式包含 CUDA 同步和其他分析开销，适合定位成本结构，不能当生产吞吐。[全量延迟表](../express_expanded_analysis.html)；[10 题效率分析](../../EXPRESS-Bench-efficiency/experiment_result/intern_efficiency_analysis.md)。

## 4. 几个有代表性的 case

- **题 #4：答案与路径可以同时分化。** 问“客厅艺术品的配色”。本地基线 `EAC=1,5`、路径 3.60 m；`decision_image` 也是 `1,5`，但走了 13.69 m；`decision_objects` 走了 796.85 m、60 步后回答“看不到艺术品”，`EAC=0,1`。同一题的对象摘要和长时间行动未形成有效取证。[图像与轨迹](../express_expanded_analysis.html)。
- **题 #1277：重复探索的极端例子。** “餐厅是否有足够六人用的椅子？”`decision_objects` 102 步全部选择 GOE，累计规划路径 2,044.53 m，参考距离仅 3.10 m，最后将标准答案 Yes 回答为 No，`EAC=0,1`。该 case 支持设置“无新增证据/无进展”的停止或换路条件。[逐题图像与路径](../express_expanded_analysis.html)。
- **题 #1232：零路径的记分陷阱。** “冰箱门是否开着？”`direct_actions` 首步停止，记录路径 0 m、终点距目标 2.47 m，却取得 `EAC=1,5`。答案得分可高，不能由此推断执行了有效搜索。[逐题图像](../express_expanded_analysis.html)。
- **题 #0：正确答案仍可能缺乏视觉依据。** `decision_image` 对“水龙头是否开着”回答 No，与标准答案相符，`EAC=0,5`；它行走 63.17 m，终点到目标的最短路不可达。这个例子说明只报 `C*` 会掩盖取证失败。[逐题图像与路径](../express_expanded_analysis.html)。

这些 case 是机制证据，不能代替全量统计；其中路径按项目记录的规划/位移口径计算，并非图中折线长度。

## 5. 结论背后的机制与尚未证明的部分

**候选与目标校验。** Intern 三个 planner 设置的 `invalid_target` 全部发生在 GOE 和 FBE 候选同时出现时：图像 36,452 次、文本状态 4,842 次、语义对象 14,095 次；只有 FBE 候选时为零。代码先让模型选模式，再要求目标属于该模式，但给模型的候选同时包含两种模式。这与跨模式选择或目标格式不一致相符；日志未保存原始目标响应，**还不能给每一次回退下确定病因**。[路由器校验逻辑](../InternDecision_scripts/decision_router.py)；[全量诊断](../express_expanded_analysis.html)。

**停止与信息增益。** `decision_objects` 的 84,072 次决策中，仅记录 163 次主动 `stop`；GOE 约占 70.6%。平均路径和 #1277 都表明“继续走”常未带来足够收益。单次推理快不能抵消过多的步数。语义输入仅来自当前视野，缺少完整的任务相关证据状态；现有日志不足以区分模型不会停、目标物不可见、候选质量差各占多少。[原始决策日志](../experiment_result_intern_decision_objects_fixed/intern_decisions.jsonl)。

**指标与归因。** 直接动作的转向/立即停止不增加记录路径，使 `E_path` 可在几乎没移动时取得高值；同时，Jev/Intern 的 fallback 会把基线动作掺入结果。下一轮应并列报告 C、C*、E_path、d_T、实际位移、停止步数、碰撞和回退，明确“策略实际控制了多少步”。当前结果只支持“现有系统配置表现如何”，不足以断言某种输入模态本身优劣。[全量诊断](../express_expanded_analysis.html)。

## 6. 改进与验证计划

| 优先级 | 动作 | 验证标准 |
| --- | --- | --- |
| P0 | **修复 `mode → target` 接口。** 目标题只呈现已选模式的候选，或分两次选择；日志保存受控的原始 mode/target、候选 ID 与失败原因。 | 先对固定 100 题做同题回归，目标是消除接口导致的 `invalid_target`；再看 C、E_path、d_T 是否同步改善。高回退率消失前，不给图像模态增益作因果解释。 |
| P0 | **建立基于证据增量的停止与换路规则。** 记录目标相关物体/区域是否新出现、最近视图是否重复、候选距离、连续 GOE 次数和 stop 概率；在独立开发切片上校准阈值。 | 重点看无进展步数、主动停止率、长路径尾部（P90/P95）和 C；避免只靠降低步数上限制造表面效率。 |
| P1 | **做公平的决策输入消融。** 在同一候选集、执行器、答案模型下比较 RGB、VLM 状态及两者融合；语义传感器单独作为特权诊断条件。 | 对同题报告差值和配对置信区间，并按 counting、location、state 等题型分层；固定随机种子、停止阈值和 fallback 规则。 |
| P1 | **补齐真实效率与导航质量。** 记录端到端墙钟、VLM/TSDF/Intern 分项、显存、token、碰撞、有效前进比例、终点可达率和 `d_T` 有效分母。 | 使用独立的定位/取证指标解释 `direct_actions`，将零路径题单列；同时提供全量和按题型结果。 |
| P1 | **清理 Jev 对照。** 修复或规避 HTTP 402 后重跑 oracle；检查 fair 的目标校验，统一候选与回退日志。 | Oracle 的服务回退为零或明确剔除故障题，才比较语义信息增益；报告策略控制步占比。 |
| P2 | **将有效的停止/取证策略迁移到 ESI-Bench。** 先选无需操作的主动观察题，再检验涉及状态变化的任务。 | 使用 ESI 官方评测协议单独报告结果，区分相机移动取得的新观察与操作导致的世界变化；不把 EXPRESS 的 EAC 直接套用。 |

**建议的下一轮顺序：** 先修接口和可观测性，再做停止策略，随后运行公平的同题消融。若 `invalid_target` 与无进展长路径未解决，继续扩大模型或添加特权语义输入很难解释其真实贡献。
