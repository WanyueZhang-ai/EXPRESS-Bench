# Intern-Decision 四配置效率分析

## 实验范围

- 数据目录：`experiment_result/`
- 每组题数：10
- 四组使用同一份 `selected_indices.json`：`[51, 209, 228, 285, 457, 501, 563, 1309, 1508, 1518]`
- 模式：`detailed`
- 每组最终 episode：10/10，状态均为 `ok`
- 四组最终运行均使用 Python 3.12、Torch 2.9.1、Transformers 5.14.1

`C_avg`、`C_star_avg`、`E_path` 和 `d_T_avg` 均来自仓库现有的 `evaluation.py`。其中 `C_star_avg`
是 Qwen EAC 评估返回的答案准确度分值，`C_avg` 同时乘入 grounding 分数；`E_path` 再乘路径效率权重。
它们是自动评估指标，不等同于人工复核的 exact-match accuracy，因此应联合解释。

## 总体结果

| 配置 | C_avg ↑ | C_star_avg ↑ | E_path ↑ | d_T_avg ↓ | 总运行时间 | episode 平均时间 | steps | step fallback | Intern 平均延迟 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vlm_state` | 45.0 | 72.0 | 26.44 | 7.46 | 45.4 min | 3.90 min | 178 | 11.2% | 0.261 s | 39.2 GiB |
| `decision_image` | **54.0** | **74.0** | 19.13 | 6.26 | 69.0 min | 6.28 min | 332 | 31.3% | 8.212 s | 39.2 GiB |
| `decision_objects` | 32.0 | 62.0 | 1.41 | **5.75** | **33.5 min** | **2.71 min** | 461 | 36.0% | **0.367 s** | 40.1 GiB |
| `direct_actions` | 30.0 | 72.0 | **30.00** | 6.07 | 53.6 min | 5.34 min | 389 | **3.9%** | 7.521 s | **25.1 GiB** |

`d_T_avg` 越低表示最终位置离目标越近。step fallback 是逐步统计；规划器配置中的主要原因是 `invalid_target`，直接动作配置中的主要原因是碰撞后的安全转向。

## 结论

### 1. `decision_image + planner_candidates` 的答案质量最好

它取得最高的 `C_avg=54` 和 `C_star_avg=74`。在这组 10 题上，图像输入条件对应的 grounding 和 EAC 答案准确度分值最高；但相对 `vlm_state`，`C_star_avg` 仅高 2 分，`C_avg` 高 9 分主要由题 1518 的差异驱动。该条件值得继续研究，仅凭这组实验不能断言是图像输入导致了提升。

代价是每次 Intern-Decision 图像调用的中位耗时约 **8.14 秒**，332 个探索 step 中有 104 个 `invalid_target` fallback，fallback 比例为 **31.3%**。因此它不是最快配置，且目标候选选择仍不稳定。

### 2. `decision_objects` 最快，但当前停止策略没有工作好

该配置把语义传感器中的可见物体摘要作为文本输入，Intern-Decision 单次决策中位耗时约 **0.347 秒**，总运行时间约 **33.5 分钟**。

但它的 `C_star_avg=62`、`C_avg=32`，并且 461 个 step 中有 166 个 fallback。10 个 episode 中没有一次 `stop`；记录到的 stop probability 最大约为 0.652，低于配置的 0.75 阈值，所以多数 episode 未能提前结束并运行到步数预算。这解释了它虽然单步很快，却有最多 steps，且 `E_path=1.41` 很低。

### 3. `vlm_state` 的决策本身很快，但额外的 Qwen stop check 很贵

Intern-Decision 在文本状态上的中位耗时只有约 **0.255 秒**，但 `vlm_state` 每个 step 还会执行一次 Qwen 图像 stop check；该调用中位耗时约 **9.15 秒**。最终总阶段时间中约 **75.9%** 花在 VLM，另外还有可视化和 TSDF 工作。

它的 `C_star_avg=72` 与直接动作相同，`C_avg=45` 高于后两者，但路径较长，`E_path=26.44` 低于 direct action 的数值。

### 4. `direct_actions` 显存和候选规划开销最低，但 EAC grounding 较差

直接动作配置不加载规划候选用的 Prismatic VLM，峰值 PyTorch allocator 显存约 **25.1 GiB**，明显低于其他配置的约 39–40 GiB。Intern-Decision 直接选择 `move_forward`、`turn_left`、`turn_right` 或 `stop`，因此没有 `invalid_target`，但发生了 **17 次碰撞**，随后使用安全转向。

它的 `C_star_avg=72` 看起来不低，但 `C_avg=30`，原因是多道题的 grounding 分数为 0。`E_path=30` 完全由题 501、563、1508 的 `C=100` 贡献；这三题的路径权重都为 1（其中两题路径长度为 0），所以不能把该数值解读为整体答案质量最高。

## 调用和成本结构

| 配置 | 总模型调用 | Intern 调用 | Prismatic 调用 | Qwen stop check | 主要耗时阶段 |
| --- | ---: | ---: | ---: | ---: | --- |
| `vlm_state` | 602 | 178 | 216 | 178 | VLM 约 75.9% |
| `decision_image` | 832 | 332 | 470 | 0 | Intern 决策约 72.4% |
| `decision_objects` | 1113 | 461 | 622 | 0 | 可视化约 46.6% |
| `direct_actions` | 409 | 389 | 0 | 0 | Intern 决策约 91.2% |

`decision_image` 和 `direct_actions` 的 Intern 调用都是图像输入，所以单次约 7.5–8.2 秒；`vlm_state` 和 `decision_objects` 是文本输入，单次约 0.26–0.37 秒。四组的最终答案和 EAC 评分均由配置中的 Qwen backend 完成，Intern-Decision 的调用统计不应理解为最终答案模型的调用统计。

## 逐题观察

- 题 51：`decision_image` 的 EAC 为 `0.5,4`，优于 `vlm_state` 的 `0.5,3`；objects 和 direct 的 grounding 较差。
- 题 209：四种配置答案准确度都较好，但 `decision_image` 和 objects 路径较长。
- 题 501、563：direct action 较早停止，路径长度均为 0；题 1508 的路径仅约 0.95 m，但该 episode 约耗时 6.1 分钟。这三题各向 direct 的 `E_path` 贡献 10 分。
- 题 285、457：四种配置的 grounding/准确度都较弱，说明这组样本存在难题，不能仅靠配置差异解释。
- `decision_objects` 在题 1518 上运行了 72 个 step，说明没有触发 stop；这类长 episode 显著拉高总成本。

## 统计限制

1. 样本只有 10 题，不能据此做完整数据集结论；题 1518 对 `decision_image` 与 `vlm_state` 的差值影响很大。建议后续至少在 100 题或完整 2044 题上复测。
2. 当前报告使用 `detailed` 模式；CUDA 同步、forward hook 和 token 观测会增加耗时。四组之间模式一致，因此适合做相对比较，但不应当作生产吞吐。
3. 四组运行阶段有重叠，GPU 分开但共享 CPU、磁盘和文件系统。总运行时间包含模型初始化、场景加载和写盘，适合看端到端成本，不等同于单模型纯推理速度。
4. `decision_image` 的原始目录保留了前期环境失败尝试；最终统计排除了 1 个失败 episode，10 个最终 episode 全部成功。正式发布结果时可另建干净输出目录重跑，避免日志中混有历史错误。
5. `d_T_avg`、路径长度和 EAC 是不同维度的指标；应同时报告 `C_avg`、`C_star_avg`、`E_path` 和运行成本。显存数字是 PyTorch allocator 的 step 峰值，不是显卡总占用。

## 当前建议

- 若首要目标是答案质量：优先继续研究 `decision_image + planner_candidates`，重点修复 `invalid_target`。
- 若首要目标是端到端速度：`decision_objects` 最快，但需要先做 stop threshold 校准/扫参，或增加可执行停止条件；不建议仅凭这 10 题直接下调阈值。
- 若首要目标是显存和动作控制成本：`direct_actions` 最省显存，但应先改善 grounding 和碰撞处理。
- `vlm_state` 适合作为文本状态基线；优化方向是减少每步 Qwen stop check，或让 Intern-Decision 直接承担停止判断。
