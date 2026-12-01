# EXPRESS harness QA100 / PPO20 实验报告

日期：2026-11-23（Asia/Shanghai）。仓库：`/ssd/wyzhang/EXPRESS-Bench`。

## 运行链路

1. `/ssd/wyzhang/EXPRESS-Bench/Jev_scripts/run_parallel.py` 把原始数据集的前 100 题分给多个 GPU worker，调用 `/ssd/wyzhang/EXPRESS-Bench/main.py`，最后合并结果、生成 `parallel_summary.json`。
2. `/ssd/wyzhang/EXPRESS-Bench/main.py` 从 `/ssd/wyzhang/EXPRESS-Bench/data/express-bench.json` 读取问题、答案、场景与起始位姿，加载 HM3D 场景到 Habitat。每一步保存 RGB、融合 RGB-D 到 TSDF，并把问题、当前图像及历史交给 Intern-Decision。`direct_actions` 模式不使用 Prismatic 候选感知；TSDF 仍被初始化和更新。
3. `/ssd/wyzhang/EXPRESS-Bench/InternDecision_scripts/online_hook.py` 组装运行时；`harness.py` 保存 episode 历史与检索帧；`joint_policy.py`、`decision_router.py`、`intern_decision_engine.py` 调用 4B 决策模型。模型选择 `move_forward`、`turn_left`、`turn_right` 或 `stop`；`action_executor.py` 验证动作并在 Habitat 执行一步，碰撞后下一轮强制安全转向。
4. 决策 `stop` 或用尽场景导出的探索步数时，`answer_backend.py` 经 `/ssd/wyzhang/EXPRESS-Bench/gpt.py` 的本地 Qwen3-VL-8B 回答。随后同一 Qwen 使用 `/ssd/wyzhang/EXPRESS-Bench/prompt/evaluation.txt` 给出 EAC 的 grounding 和 answer-accuracy 分数。单题结果写入 `result.pkl`，`/ssd/wyzhang/EXPRESS-Bench/evaluation.py` 计算汇总分数。
5. PPO 入口是 `/ssd/wyzhang/EXPRESS-Bench/InternDecision_scripts/rl/run.py`。`rl/environment.py` 用 Habitat 执行训练任务与奖励；`rl/policy.py` 在 Intern-Decision 原生编码器上提供可微分决策头；`rl/trainer.py` 每题采样 on-policy 轨迹，以 GAE、PPO 和特权 critic 更新模型。最终 checkpoint 由 `run.py` 保存。

本次配置：`evidence_mode=decision_image`、`action_mode=direct_actions`、`harness.enabled=true`、推理检索 8 帧、Qwen 冻结。训练使用 1 帧历史、最多 4 步及 EAC answer-accuracy/5 作为终局 QA 奖励，另有行动成本；评测遵循原配置的场景步数上限。训练与评测的历史帧数、步数上限不同，因此本次结果主要检验该短轨迹 PPO 方案迁移到完整评测时的表现。

## 数据与对照

- 前 100 道评测题：`/ssd/wyzhang/EXPRESS-Bench/data/express-bench.json` 中的索引 0–99。
- 20 道训练题：`/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123/train20.json`；从索引 100 以后按题型抽样，不与前 100 题共享场景。抽样细节见同目录 `selection.json` 和 `select_train20.py`。这是从同一 EXPRESS 语料构造的实验划分，不是官方独立训练集。
- 基线与训练后配置：`/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123/harness-baseline.yaml` 和 `harness-trained.yaml`，只在 Intern-Decision checkpoint 路径上有差别。
- 原始模型：`/ssd/wyzhang/all_models/Intern-Decision-4B`；训练后模型：`/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123/train-eac-v2/checkpoint`；回答/评分模型：`/ssd/wyzhang/all_models/Qwen3-VL-8B-Instruct`。
- 基线运行目录：`/ssd/wyzhang/EXPRESS-Bench-runs/qa100-harness-baseline-20261123`；训练目录：`/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123/train-eac-v2`；训练后评测原始目录：`/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123/after`；最终合并目录：`/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123/after-fast`。

## 指标口径

主指标 `C_star_avg` 是 EAC 回答准确性等级（0–5）的均值乘以 20；“满分率”是等级 5 的比例。`C_avg` 另乘 grounding 等级；`E_path` 再加路径效率权重。它们由本地 Qwen 裁判给分，属于模型评审指标，不等同人工核验的客观正确率。逐题原始答案、金标准、分数与行动记录保存在各 worker 的 `result.pkl`、`intern_decisions.jsonl`。

## 当前已验证结果

基线完整 100 题：`C_star_avg=67.6%`，满分率 `51/100`，`C_avg=28.5%`，平均 2.3 步。原始汇总见 `/ssd/wyzhang/EXPRESS-Bench-runs/qa100-harness-baseline-20261123/parallel_summary.json`。

PPO 完成 20/20 更新，平均训练奖励 0.5595，平均每题 2.35 个状态转移；训练指标见 `train-eac-v2/metrics.jsonl`。训练阶段经历过显存溢出和评分器输出 `0,0` 的解析错误，修复及重跑过程见 `experiment_log.md`，最终结果只使用 `train-eac-v2` checkpoint。

训练后完整 100 题复评与成对分析已完成，正式对照见下文；逐题分析脚本：`/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123/analyze.py`。

另准备双方均以 4 步为上限的前 100 题对照：配置分别为 `harness-baseline-cap4.yaml`、`harness-trained-cap4.yaml`，输出分别为 `baseline-cap4/`、`after-cap4/`。除 checkpoint 外两份配置完全相同。它是为时限增加的独立对照，不与完整步数规则下的基线数字直接比较。

共享 `/ssd` 曾耗尽空闲空间，完整训练后评测在保存 7 题后中断。18 GB 的优化器/critic 状态临时移至 `/tmp/EXPRESS-Bench-qa100-ppo20-20261123-training_state.pt`，原路径保留指向它的符号链接；checkpoint 仍在实验目录。两项已启动的评测使用 `--resume` 继续。


## 四步匹配对照（100/100，已完成）

| 指标 | 原始 checkpoint | PPO20 checkpoint | 差值 |
|---|---:|---:|---:|
| EAC 回答准确性 `C_star_avg` | 66.4% | 63.4% | −3.0 个百分点 |
| EAC grounding × 准确性 `C_avg` | 27.2% | 25.4% | −1.8 个百分点 |
| 回答准确性等级 5/5 的比例 | 49% | 46% | −3 个百分点 |
| 每题平均探索步数 | 1.86 | 3.29 | +1.43 步 |

100 道相同题目的成对 bootstrap（种子 42，10,000 次）对 `C_star_avg` 差值给出的 95% 区间是 **[−6.8, +0.4] 个百分点**，跨过 0；此实验没有显示可靠提升。逐题对比：4 题提高、9 题下降、87 题等级相同。按题型看，`existence` 从 73.3% 降至 65.7%，`state` 从 70.0% 降至 63.3%；其他题型样本较小。完整逐题记录和按题型结果在 `analysis_cap4.json`，官方原始汇总在 `baseline-cap4/parallel_summary.json`、`after-cap4/parallel_summary.json`。

动作记录显示，四步基线的 `move_forward` 为 41/186 次决策，训练后为 203/329 次；训练后策略更倾向继续前进。`max_steps` 会写入模型的历史状态，因此四步上限也可能改变早期动作，不能把四步结果当成完整步数规则的估计值。完整评测另行汇报。


完整步数训练后复评保留 20 道初始完成题，将剩余 80 题重新分给 16 个进程（每张 GPU 两个）。最终使用 20 道初始题、74 道重分片题和 6 道辅助进程题；均沿用 `harness-trained.yaml` 与同一 `main.py`。分片清单在 `after-fast/reshard_manifest.json`，覆盖验证在 `full_coverage_manifest.json`；汇总已验证题号 0–99 恰好各出现一次。


## 完整步数正式对照（100/100，已完成）

两组都按原始场景导出的完整步数上限运行；除决策模型 checkpoint 外评测配置相同。仓库官方汇总见基线 `parallel_summary.json` 和训练后 `after-fast/parallel_summary.json`；独立逐题复核见 `analysis_full.json`。

| 指标 | 原始 checkpoint | PPO20 checkpoint | 差值 |
|---|---:|---:|---:|
| EAC 回答准确性 `C_star_avg` | 67.6% | 64.4% | −3.2 个百分点 |
| EAC grounding × 准确性 `C_avg` | 28.5% | 24.7% | −3.8 个百分点 |
| 回答准确性等级 5/5 的比例 | 51% | 49% | −2 个百分点 |
| 每题平均探索步数 | 2.30 | 29.79 | +27.49 步 |

100 道相同题目的成对 bootstrap（种子 42，10,000 次）给出 `C_star_avg` 差值 **−3.2 个百分点，95% 区间 [−10.2, +3.8]**；区间跨 0。本次完整评测没有显示可靠提升。逐题等级为 13 题提高、17 题下降、70 题不变。

| 题型 | 题数 | 原始 `C_star` | PPO20 `C_star` |
|---|---:|---:|---:|
| attribute | 19 | 68.4% | 76.8% |
| counting | 8 | 42.5% | 50.0% |
| existence | 21 | 73.3% | 58.1% |
| knowledge | 9 | 75.6% | 75.6% |
| location | 8 | 72.5% | 77.5% |
| object | 11 | 58.2% | 56.4% |
| state | 24 | 70.0% | 60.0% |

动作追踪与 100/100 道题的结果步数逐一吻合。原始 checkpoint 的 230 次决策中 `move_forward` 为 68 次（29.6%）；PPO20 的 2,979 次决策中为 2,636 次（88.5%）。训练后策略显著偏向前进，解释了完整评测平均步数大幅上升。训练只见过 4 步、1 帧检索，完整评测使用较长上限和 8 帧检索；这会放大持续探索的代价，但四步评测的首步动作与完整评测有 97/100 题相同，因此短步数配置不是首步偏移的唯一解释。动作分析在 `analyze_actions_full.py` 和 `analysis_actions_full.json`。旧运行中断时曾在追踪文件留下半条 q14 记录并与重启记录相接；动作分析只恢复完整的重启记录，评分文件未受影响。

**指标限制：** EAC 是本地 Qwen 的自动评审，不应称为人工核验正确率。抽查发现明显误判：第 99 题原始答案为 “water heater”，金标准为 “weight bench”，EAC 仍给出 5/5。训练与评测都来自同一 EXPRESS 语料，尽管训练题与评测题不共享场景；这是实验划分，不代表外部泛化。

结论：在本次 20 题、4 步 PPO 设置下，完整规则和双方匹配的四步规则均未观察到可靠的 QA 提升；完整规则下探索长度大幅增加。下一轮应先检查停止策略与长轨迹奖励，再用独立人工答案核验或更可靠裁判确认 QA 变化。


## PPO 机制诊断（2026-11-23 复核）

- `train-eac-v2/run.json` 确认纯 PPO、20 次更新、每题最多 4 步、只检索 1 帧。`rl/run.py` 每次调用默认 `trainer.collect(env)`，每次只采 1 个 episode；`metrics.jsonl` 共 47 个动作样本。根据每个 episode 的 RGB 帧数核对终止方式：9 个首步即 `stop`，8 个 4 步预算耗尽后结束，只有 3 个在移动后主动 `stop`。
- `rl/trainer.py` 在每次单题更新内部标准化 advantage。单步 episode 的标准化 advantage 恒为 0；这 9 次更新没有 QA 奖励的动作策略梯度。20 个训练任务都不含 `evidence_sets`，因此没有覆盖率奖励、反事实动作标签或 sufficiency 辅助标签。每个 episode 做 4 个 epoch，9 个单步 episode 对应 36 个仅靠熵项更新 actor 的优化步骤；价值网络仍有回归梯度。8 个预算耗尽的 episode 把终局 QA 奖励记到最后一次移动动作，真正给主动停止动作提供非零 PPO 优势的 episode 至多 3 个。
- 终局奖励来自同一 Qwen EAC 回答准确性等级除以 5；每步成本是 `0.005 + 0.01 × 移动米数`，碰撞再加 0.02。最多 4 步的成本相对 0–1 的终局评分较小。Qwen 回答模型本身冻结，策略只通过改变观察路径影响答案。
- PPO rollout 从动作分布采样，正式推理取最高概率动作。初始 RGB 逐字节比对 100/100 相同，但原模型首步 `stop` 64 题、`move_forward` 13 题；PPO 模型首步 `stop` 0 题、`move_forward` 95 题。首步平均 stop 概率从 0.534 降至 0.188。训练后的完整规则和四步规则有 97/100 题首步动作相同，首步偏移主要来自 checkpoint，而长步数规则使后果扩大。
- 训练后 2,636 次前进中有 159 次碰撞，并触发 159 次安全转向；98/100 题比基线探索更久，仍有 70/100 题 EAC 等级相同、61/100 题答案文本完全相同。当前数据支持“停止行为退化、探索过长”的判断；不能从这些观测单独归因到学习率、具体题目或裁判误判的各自贡献。

## 未启用 harness 的 Fine-EQA 与 Intern-Decision 对照

从历史本地目录 `/ssd/wyzhang/EXPRESS-Bench/experiment_result/experiment_result_qwen/<question_ind>/result.pkl`、`/ssd/wyzhang/EXPRESS-Bench/experiment_result_intern_vlm_state_fixed/<question_ind>/result.pkl`、`/ssd/wyzhang/EXPRESS-Bench/experiment_result_intern_decision_image_fixed/<question_ind>/result.pkl` 和 `/ssd/wyzhang/EXPRESS-Bench/experiment_result_intern_direct_actions_fixed/<question_ind>/result.pkl` 读取索引 0–99，并用同一份 `/ssd/wyzhang/EXPRESS-Bench/evaluation.py:score()` 重算。无 harness 的 `vlm_state` 模式保留原版 Prismatic/TSDF 感知和 GOE/FBE 候选，Intern-Decision 负责停止、模式及目标选择；`decision_image/direct_actions` 模式由它直接选择 Habitat 动作。三组仍由 Qwen 最终回答与 EAC 打分。逐题决策追踪确认三组都没有 harness 字段，配置模板分别见 `/ssd/wyzhang/EXPRESS-Bench/InternDecision_scripts/config_vlm_state.yaml`、`/ssd/wyzhang/EXPRESS-Bench/InternDecision_scripts/config_decision_image.yaml` 与 `/ssd/wyzhang/EXPRESS-Bench/InternDecision_scripts/config_direct_actions.yaml`。论文一行来自用户提供的 Table 2 截图，范围和问答/评分设置不同，不当作同题对照。

| 设置 | 题数 | C ↑ | C* ↑ | E_path ↑ | d_T ↓（m） | EAC 准确性 5/5 |
|---|---:|---:|---:|---:|---:|---:|
| 论文 Fine-EQA（Table 2） | 全量基准 | 40.55 | 63.95 | 16.22 | 6.43 | 未报告 |
| 本地原版 Fine-EQA/Qwen | 2,044 | 51.72 | 73.32 | 27.11 | 5.52 | 1,176/2,044 |
| 本地原版 Fine-EQA/Qwen | 前 100 | 55.10 | **77.40** | 29.41 | 5.05 | **64/100** |
| 原始 Intern-Decision（无 harness；vlm_state + 规划候选） | 前 100 | 35.50 | 68.80 | 15.09 | 7.56 | 53/100 |
| 原始 Intern-Decision（无 harness；decision_image + 规划候选） | 前 100 | 40.40 | 70.80 | 10.58 | 6.60 | 55/100 |
| 原始 Intern-Decision（无 harness；decision_image + 直接动作） | 前 100 | 27.40 | 66.20 | 26.57 | 6.89 | 50/100 |
| 原始 Intern checkpoint + harness | 前 100 | 28.50 | 67.60 | 28.50 | 6.76 | 51/100 |
| PPO20 checkpoint + harness | 前 100 | 24.70 | 64.40 | 23.82 | 7.08 | 49/100 |

`C*` 是 EAC 回答准确性等级 `a∈{0,…,5}` 的均值 `100·a/5`；`C` 再乘视觉 grounding `g∈{0,0.5,1}`；`E_path` 再乘参考测地距离与实际记录路径长度之比 `L/max(P,L)`；`d_T` 是最终位置到目标的测地距离均值，越低越好。前 100 题原版 Fine-EQA 与无 harness `vlm_state` 的 `d_T` 有效分母均为 99；无 harness 图像规划的有效分母为 96；无 harness 直接动作和两个 harness 结果均为 100。`C*` 不是严格 0/1 正确率，5/5 题数另列。

解释 `E_path` 时要结合路径长度：原始 checkpoint + harness 的 100 题路径全部短于参考距离，其中 85 题记录路径为零，因此路径权重全部取 1，`E_path=C=28.50`。它不证明有效探索。三组无 harness Intern 均采用已完成 2,044/2,044 题的 `_fixed` 目录；`vlm_state` 全量四项指标为 39.30/70.30/15.46/6.70，图像规划全量为 48.47/74.08/11.02/6.12，直接动作全量为 33.60/70.08/32.04/7.15。更早的 `experiment_result_intern_vlm_state` 仅完成 389 题，前 100 题结果也不同，因此不混用两次运行。与 harness 的直接动作行相比，`vlm_state` 行同时改变了感知输入和动作空间，不能把差值归因于 harness。

固定为 `decision_image` 且关闭 harness，对比规划候选和直接动作，前 100 题 `C` 为 40.40 → 27.40，`C*` 为 70.80 → 66.20；grounding 等级均值为 0.425 → 0.305。配置模板除输出目录和 `action_mode` 外相同，但该模式开关同时改变了上游 Prismatic/TSDF 候选生成和运动执行。规划候选一次可选 GOE/FBE 目标，代码计算目标位置、在下一轮直接设置 agent 位姿，记录路径平均 92.16 m；直接动作一次只执行一个 Habitat 前进或转向，记录路径平均 2.80 m。两者“平均步数”不能视为同等运动预算。直接动作 `E_path` 反而更高（26.57 对 10.58），主要受短路径的评分权重影响，不能据此认为导航更好。历史 `_fixed` 运行没有逐次启动清单，这组结果是有力的模式对照，但还不是逐项拆解的动作粒度消融。

同为 `decision_image/direct_actions` 时，无 harness 的前 100 题 `C*=66.20`、`C=27.40`；原始 checkpoint + harness 为 `67.60`、`28.50`，观测均值略升。前 100 题成对 `C*` 差值为 +1.4 个百分点，bootstrap 95% 区间 [−4.6, +7.6]，13 题升、13 题降、74 题相同，因此不足以认定稳定提升。也不是单独的记忆消融：两组还改变了决策提示与路由（独立 stop/action → 联合 action/sufficiency）、配置模板中的温度（1.99241824 → 1.0）和最终 Qwen 的图像预算（当前帧 → 最多 8 帧）。

无 harness 直接动作首步停止 7/100、平均 34.3 步；harness 首步停止 64/100、平均 2.3 步。64 次首步停止只见到当前 1 帧；其中 62 次 sufficiency 概率低于 0.75。当前 `JointDecisionRouter` 用 action 字段直接决定是否停止，sufficiency 只被验证并记录，配置的 `stop_threshold` 没有参与这一分支的停止选择。harness 的 230 次决策中，`perception`、对象记忆和证据 claims 内容均为空；图像模式的检索实质上按时间选最近帧。因此“有记忆”不保证真正积累了可用的语义证据，首步停止也没有历史帧可用。

原版 Fine-EQA/Qwen 是历史本地运行，未保存精确启动 manifest；论文表格使用不同问答/评分设置，论文全量值、本地全量值和这 100 题的值不能当作一次受控实验的三组成绩。可复算脚本为 `compare_original_first100.py`，数据快照为 `comparison_original_first100.json`。

## harness 完成的功能与本次实际使用范围

在线推理层中，`online_hook.py` 在 `harness.enabled=true` 时为每题新建 `EpisodeMemory` 与 `JointDecisionRouter`。`harness.py` 按 episode 隔离状态，最多缓存 64 帧、检索 8 帧；保存最近 16 个动作、剩余步数和带来源帧 ID 的证据记录。代码也能累计对象及类别冲突，但本次 `decision_image` 评测的对象和文字感知内容为空，实际传给决策模型的是当前/最近 RGB、问题、简短步数历史和动作记录，图像检索因无语义词汇而主要按时间排序。

`joint_policy.py` 在一次 Intern-Decision 请求中取得 `action`、`sufficiency`、各移动候选的 `gain` 和 `cost`。当前执行逻辑只使用 `action` 选择前进、转向或停止；`sufficiency` 仅校验并记日志，`gain/cost` 不参与行动约束。动作由 `action_executor.py` 验证，每次最多执行一个 Habitat 原子动作，碰撞后下一轮安全转向。`answer_backend.py` 仍调用冻结的 Qwen 生成最终答案，harness 可将最多 8 帧传给它；但 `main.py` 的 EAC 打分仍只传最终单帧，因此 `C` 的 grounding 列未直接评估所有历史帧。harness 本身是在线推理封装；PPO 训练在 `rl/run.py` 等文件中单独启动，不能把原始 checkpoint + harness 和 PPO20 checkpoint + harness 混作同一模型结果。

固定 `decision_image` 且无 harness 的已保存运行显示：规划候选 C/C*=40.40/70.80，直接动作 27.40/66.20。规划候选分支仍调用 Prismatic/TSDF 生成 GOE/FBE 目标，并由规划器选下一位置；直接动作跳过该感知分支，每次只执行前进或转向一次。前 100 题记录路径均值约 92.16 m 对 2.80 m，说明相同的“探索步数”并不对应相同距离或观察覆盖。此模式变化也解释了为什么规划候选的 C、C* 较高，而其 `E_path` 因路径更长反而更低；历史结果不足以进一步分离 Prismatic、候选质量、导航粒度各自的贡献。
