# Intern-Decision harness 与在线 RL

## 当前实现范围

这个分支提供能够接入现有评估入口的第一版实现。

- `harness.py` 管理 episode 隔离、版本化状态、有限容量的历史帧与对象记录、证据来源、冲突和检索。
- `joint_policy.py` 在同一请求中输出行动、证据充分性、每个候选的收益和成本。利用 Intern-Decision 原生 decision-token 评分，底层 HF 后端共享一次前向。
- `online_hook.py` 将共享状态接入现有主循环。最终回答使用冻结 Qwen-VL，多帧通过 `gpt.py` 输入。
- `rl/policy.py` 在 checkpoint 原生 `backend.encode()` 之上执行可微分 forward，直接更新 Intern-Decision 参数。
- `rl/trainer.py` 实现监督预训练、on-policy 采样、PPO、GAE、辅助监督和独立特权 critic。
- `rl/environment.py` 提供静态 Habitat 场景训练适配，支持独立分支的一步候选可见性监督。
- `rl/run.py` 提供 collect、sft、ppo 三种入口，以及训练和 held-out 场景交集检查。

默认运行配置为 RGB 图像模式，actor 不读取语义真值。已有 `decision_objects` 模式使用仿真器可见对象标注，属于 oracle-perception 条件，需要单列结果。

## 明确的范围限制

这是原方案的可训练基线。当前包含视觉 episodic memory 和结构化对象记录，尚未实现学习式实例关联、完整 3D scene graph、任务证据集合自动发现、长期语义记忆或可执行的对象重访宏动作。图像模式没有视觉描述抽取器，因此其帧检索主要按时间选择；对象/感知模式额外采用词汇相关性。

现有 Fine-EQA frontier 接口只公开 `fbe_0`，内部规划器执行 frontier 选择。本分支保留其真实语义。默认 RL 使用 `move_forward`、`turn_left`、`turn_right`、`stop`。规划候选模式可使用共享 harness，但尚未接入该 RL 环境。

收益和成本为离散 score 字段，充分性为 noul 字段，行动为统一 choice 字段。它们通过多任务监督共享表示。原生结构化输出接口每次支持有限字段，因此最多 7 个移动候选。多头预测不保证相互一致，必须在验证集上检查。

当前 critic 使用预算、路程、证据覆盖及目标距离的六维特征。目标距离只进入 critic。未来可以加入更丰富的可见状态编码。

默认终局 QA reward 为固定 VLM 答案与 gold 的规范化精确匹配，适合先跑通短答案。开放式回答可选用下述 EAC 等级奖励，或将 `answer_reward(task, state)` 回调替换为经过验证的语义评审器。未提供证据标注时训练使用答案奖励及动作成本，充分性/收益辅助标签缺失时跳过。此模式不能声称具有 grounding reward。

现有可选项 `--reward-mode benchmark_accuracy` 用与评测相同的本地 Qwen EAC 提示词，将回答准确性等级 0–5 除以 5 作为终局奖励；默认仍为 `exact_match`。该分数来自模型评审，且每个训练 episode 需要额外一次 Qwen 调用。`--retrieval-frames` 可单独限制训练请求中的历史 RGB 帧数；缩小帧数能降低全参数 PPO 的激活显存占用，但评测若继续使用 8 帧，训练和评测的输入分布会不同。

本机验证了 9 项 VLN 测试、10 项 harness RL 测试和 29 项 Intern-Decision 回归测试；真实 HM3D 场景的 Habitat reset/stop 与 1 次 4B PPO 更新也已运行。仍需独立的 SimpleVLN 验证集和正式评估。

## 环境要求

使用仓库的 Linux / Habitat 环境和本地模型资产。Intern-Decision checkpoint 需要包含 `inference.py`，且其 HF backend 暴露 `encode(row)`、`model`、`tokenizer`、`processor`。不支持该接口时训练会明确报错。训练环境中安装与 checkpoint 匹配的 PyTorch / Transformers，不能使用仓库旧版依赖直接推断模型兼容性。

PPO 默认全参数训练，需要为 4B 模型权重、梯度、优化器和多帧激活预留显存。建议把回答 VLM 放在另一张 GPU。当前没有 LoRA、分布式训练和断点恢复命令，保存的 training_state 可供后续实现恢复。

## 评估运行

从仓库根目录执行。

```bash
python -m InternDecision_scripts.run_intern_decision \
  -cf InternDecision_scripts/config_harness.yaml \
  --checkpoint /path/to/Intern-Decision-4B \
  --output-dir ./experiment_result_harness
```

配置默认 temperature 为 1.0，与训练一致。旧配置继续使用旧 router。运行日志中新增 shared_state、state_version 和 joint_response，可检查实际输入与所有字段输出。

最终 VLM 使用最多 8 帧。必须对所有比较方法使用相同图像预算、模型与提示词，并计入计算成本。当前主循环中碰撞恢复属于环境执行层，在线训练中碰撞通过 reward 反馈，报告结果时要说明这一差异。

## 训练数据

训练文件是 JSON 列表，每项继承 benchmark 的 question、type、answer、scene_id、start_position、start_rotation 等字段，另加 `split: "train"`。held-out 文件同样为 JSON 列表。程序按 scene_id 拒绝交集，仍需人工确认场景资产别名与数据来源。

可选 `evidence_sets` 表示已经审核的问题有效可见性证据，例如 `[[12, 27], [35]]` 表示观察到 12 和 27，或者观察到 35。值必须是该场景 semantic sensor 的实际整数 ID。

这类标注只适用于已经核实“对象可见性足以支持答案”的问题。颜色可读性、精确计数、否定存在、复杂关系需要更丰富的证据验证器，不能仅用对象出现判定充分性。禁止把完整 benchmark gold 或场景语义图放入 actor state。

种子采集使用一步可见性增量的启发式教师，收益相同时随机探索。它不提供全局最短路径专家保证。

## 三阶段命令

每个命令使用新的 output 目录。seed 文件引用原始观察图像绝对路径，训练时保留对应目录。

```bash
python -m InternDecision_scripts.rl.run --phase collect \
  --checkpoint /path/to/Intern-Decision-4B \
  --tasks train_questions.json --holdout-tasks heldout_questions.json \
  --scene-root ./data --output ./runs/seed --updates 100

python -m InternDecision_scripts.rl.run --phase sft \
  --checkpoint /path/to/Intern-Decision-4B \
  --tasks train_questions.json --holdout-tasks heldout_questions.json \
  --scene-root ./data --seed-data ./runs/seed/seed.jsonl \
  --output ./runs/sft --updates 100

python -m InternDecision_scripts.rl.run --phase ppo \
  --checkpoint ./runs/sft/checkpoint \
  --tasks train_questions.json --holdout-tasks heldout_questions.json \
  --scene-root ./data --output ./runs/ppo --updates 100 \
  --device cuda:0 --answer-device cuda:1
```

collect 和 PPO 会调用本地 Qwen3.5-4B。通过 `QWEN3_5_MODEL_PATH` 指定答案模型位置。PPO 每次更新采集完整 episode，旧 rollout 不跨更新重复使用。有限预算耗尽作为任务终态，GAE 实现另支持外部截断时的 bootstrap。反事实分支只生成辅助监督，不进入 on-policy action 样本。

静态环境分支仅恢复 agent pose，适用于没有物体交互和随机动力学的该环境。加入动态物体或随机控制器后，需要保存并恢复完整 simulator/RNG/controller 状态。

模型输出保存到 `checkpoint/`，critic 与优化器保存到 `training_state.pt`，训练指标保存到 `metrics.jsonl`。

## 验证

```bash
python -m unittest discover -s tests -p 'test_harness_rl.py' -v
python -m unittest discover -s tests -p 'test_intern*.py' -v
python -m InternDecision_scripts.run_intern_decision --smoke
```

测试覆盖记忆隔离、幂等性、容量、原始帧检索、特权字段拒绝、单次联合请求、最终 VLM 多帧输入、原生 token adapter 梯度、PPO 参数更新、GAE 和反事实恢复。小型模型测试用于验证计算逻辑，真实 Intern-Decision / Habitat / HM3D 的集成运行需要在具备模型与数据的机器上完成。

## SimpleVLN 最小导航接入

新增 `task_type: "vln"`，复用单原子动作 PPO/GAE、RGB 历史和六维特权 critic。
这不是 SimpleVLN 的 action-chunk / DAPO 复现。纯导航不会导入或调用回答 Qwen-VL。
默认原有 EQA 数据和奖励保持兼容；不同任务可混合，但建议先分别验证。

训练任务 JSON 示例（位置使用 Habitat 坐标，旋转为单位四元数 **xyzw**）：

```json
[{
  "task_type": "vln",
  "split": "train",
  "episode_id": "example",
  "scene_id": "SCAN_ID",
  "scene_path": "mp3d/SCAN_ID/SCAN_ID.glb",
  "instruction": "Walk into the kitchen and stop next to the table.",
  "start_position": [0, 0, 0],
  "start_rotation": [0, 0, 0, 1],
  "goals": [{"position": [1, 0, 1]}],
  "success_distance": 3.0
}]
```

示例坐标仅说明格式，不可作为实际可达任务。`scene_path` 是相对 `--scene-root`
的资产路径，也支持绝对路径。省略时可解析原有 HM3D 目录及 MP3D 目录；歧义时报错。
必须准备可加载 navmesh；起点到目标不可达时报错。多个目标使用最小可达 geodesic distance。
动作固定前进 0.25m、转向 15°。RGB 保留本分支的 512×512、90° HFOV、1.5m 高度，
并未声称与 SimpleVLN 官方相机设置一致。正式比较前须对齐相机、预算及历史采样。

导航模式只请求 action 字段，不训练 EQA 充分性/收益/成本标签。目标和路径不会传入 actor。
奖励是显式 stop 且 geodesic distance 严格小于阈值时为 1，其余为 0；到达但超时不给成功。
不加入移动惩罚或距离塑形。metrics.jsonl 增加 success、spl、goal_distance、path_length、
steps、stop_called、budget_exhausted；其中 steps 为实际移动/转向次数，不含 stop。

### 数据转换与本机运行

已核对 `/ssd/wyzhang/.github/all_datasets/SimpleVLN_RL_Data/manifests/vln_train.parquet`：
6,901 条 episode，其中 MP3D 3,901 条、HM3D 3,000 条。位姿、目标、指令在
`episode` JSON 字符串内，指令是 `instruction.instruction_text`，目标半径是
`goals[0].radius`（本文件为 0.5m 或 3.0m）。显式 mapping 已保存为
`InternDecision_scripts/rl/simplevln_mapping.json`。转换器支持 JSON 字符串内的
点分路径及列表下标，例如 `episode.goals.0.radius`。

本机 `/ssd/wyzhang/EXPRESS-Bench/data` 有全部 3,000 条 HM3D episode 对应的
GLB 和 navmesh，但缺少 MP3D 场景。现有 `data/express-bench.json` 与 592 条
HM3D episode 共享场景；以下命令把这些场景从训练集剔除，留下 2,408 条。
这里的 EXPRESS 文件仅用于防止场景泄漏，**不是** SimpleVLN 验证集。

从本分支仓库根目录运行。基础 Python 有 pyarrow，可用于转换；`express-intern`
环境有模型和 Habitat，但需要在进程启动前补充 EGL 库目录。转换和 smoke
输出已在本机生成；重复执行时请为 `--output` 指定新的路径。

```bash
python -m InternDecision_scripts.rl.tasks \
  --input /ssd/wyzhang/.github/all_datasets/SimpleVLN_RL_Data/manifests/vln_train.parquet \
  --mapping InternDecision_scripts/rl/simplevln_mapping.json \
  --holdout-tasks data/express-bench.json \
  --scene-root /ssd/wyzhang/EXPRESS-Bench/data \
  --available-scenes-only --exclude-heldout-scenes \
  --output /ssd/wyzhang/EXPRESS-Bench-runs/simplevln-hm3d-train.json

export LD_LIBRARY_PATH=/ssd/wyzhang/miniconda3/pkgs/libegl-1.7.0-ha4b6fd6_5/lib:/ssd/wyzhang/miniconda3/envs/express-intern/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=2
PY=/ssd/wyzhang/miniconda3/envs/express-intern/bin/python

# 首先只验证一个训练更新；输出目录必须是新路径。
"$PY" -m InternDecision_scripts.rl.run --phase ppo \
  --checkpoint /ssd/wyzhang/all_models/Intern-Decision-4B \
  --tasks /ssd/wyzhang/EXPRESS-Bench-runs/simplevln-hm3d-train.json \
  --holdout-tasks data/express-bench.json \
  --scene-root /ssd/wyzhang/EXPRESS-Bench/data \
  --output /ssd/wyzhang/EXPRESS-Bench-runs/simplevln-ppo-smoke \
  --updates 1 --max-steps 1 --device cuda:0

# 正式运行需另用新的 output 目录，按显存和实验预算设置更新数。
"$PY" -m InternDecision_scripts.rl.run --phase ppo \
  --checkpoint /ssd/wyzhang/all_models/Intern-Decision-4B \
  --tasks /ssd/wyzhang/EXPRESS-Bench-runs/simplevln-hm3d-train.json \
  --holdout-tasks data/express-bench.json \
  --scene-root /ssd/wyzhang/EXPRESS-Bench/data \
  --output /ssd/wyzhang/EXPRESS-Bench-runs/simplevln-ppo-run1 \
  --updates 100 --max-steps 64 --device cuda:0
```

`CUDA_VISIBLE_DEVICES=2` 是本机验证时选择的物理 GPU，命令中的 `cuda:0`
指它映射后的进程内编号；运行前应按实际空闲显存调整。每次更新采样一个
episode，所以 `--updates 100` 只会走前 100 条任务，不会遍历全部 2,408 条。
导航模式不加载回答
Qwen3.5-4B，因此无需设置 `QWEN3_5_MODEL_PATH`。一次 4B 全参数 PPO 冒烟运行
生成约 8.5 GB checkpoint 和 17 GB `training_state.pt`。当前不支持从
`training_state.pt` 恢复优化器；重新启动新命令只会重新初始化 critic 和优化器。

本机已验证首条 HM3D episode 的 Habitat reset/stop 和一个真实 PPO 更新，
训练更新包含模型前向、反向传播与 checkpoint 保存。该 1 步回合奖励为 0。
当前奖励仅在正确 stop 时给 1，未经导航 SFT 的策略可能长期拿不到成功奖励。
parquet 的 `reference_path` 是坐标点列表，不是逐帧对齐的离散动作标签；
若要做有效的导航 SFT，需要在仿真器中将路径转成动作并保存对应 RGB 观察。
正式评估还需独立的 SimpleVLN 验证集，以及与目标基准对齐的相机和动作设置。
