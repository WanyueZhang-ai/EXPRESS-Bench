# Fine-EQA/Qwen3.5-4B 全量对比

数据：EXPRESS-Bench 原顺序 2,044 题；方法：`main.py -cf fine_eqa.yaml` 的 Prismatic/TSDF/FBE/GOE 路径。Qwen3.5-4B 替换区域判断、探索停止、答案与 EAC 四处 Qwen 调用。评估函数：`evaluation.py::score`。

| 设置 | 题数 | C ↑ | C* ↑ | E_path ↑ | d_T ↓（m） | EAC 准确性 5/5 |
|---|---:|---:|---:|---:|---:|---:|
| 论文 Fine-EQA（Table 2） | 全量基准 | 40.55 | 63.95 | 16.22 | 6.43 | 未报告 |
| 本地 Qwen3-VL-8B | 2,044 | 51.72 | 73.32 | 27.11 | 5.52 | 1176/2044 |
| 本地 Qwen3.5-4B | 2,044 | 51.55 | 62.91 | 28.44 | 5.58 | 1033/2044 |
| 本地 Qwen3-VL-8B，前 100 | 100 | 55.10 | 77.40 | 29.41 | 5.05 | 64/100 |
| 本地 Qwen3.5-4B，前 100 | 100 | 57.20 | 71.40 | 38.48 | 6.15 | 62/100 |
| 原始 Intern-Decision（vlm_state + 规划候选） | 100 | 35.50 | 68.80 | 15.09 | 7.56 | 53/100 |
| 原始 Intern-Decision（decision_image + 规划候选） | 100 | 40.40 | 70.80 | 10.58 | 6.60 | 55/100 |
| 原始 Intern-Decision（decision_image + 直接动作） | 100 | 27.40 | 66.20 | 26.57 | 6.89 | 50/100 |
| 原始 Intern checkpoint + harness | 100 | 28.50 | 67.60 | 28.50 | 6.76 | 51/100 |
| PPO20 checkpoint + harness | 100 | 24.70 | 64.40 | 23.82 | 7.08 | 49/100 |

`C*` 为 EAC 准确性等级均值，`C` 乘视觉 grounding，`E_path` 再乘参考测地距离与记录路径长度之比，`d_T` 是到目标的最终测地距离均值。5/5 题数另列。新模型同时充当决策、回答和 EAC 评分器，故与旧模型的差值不能单独归因于导航或回答能力；论文表格的问答/评分设置也不同。历史 Intern 行取自 `qa100-ppo20-20261123/comparison_original_first100.json`，其配置差异见原报告。历史 Qwen3-VL 运行未保存精确启动清单。新运行使用 `express-intern` 环境中的 PyTorch/Transformers，版本见 `manifest.json`；这与旧运行环境可能不同。

逐题成对数据见 `comparison.json`，完整运行清单见 `manifest.json`，代码快照见 `code_snapshot/`。原始运行时，中间图像与完整分片输出保存在 `/tmp/express-qwen35-full-20261128`，逐题 pickle 保存在原机器运行目录的 `episodes/`；这些大文件未进入 GitHub 归档。最终帧缺失数记录在 `manifest.json`。

> GitHub 归档说明：原始 pickle 和图像保留在本地；[逐题标量结果](results_original.jsonl)与运行时[代码快照](code_snapshot/)已归档。
