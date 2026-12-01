# Intern-Decision 四配置效率实验

当前 `eff_image10_detailed` 任务使用 GPU 0，配置是：

~~~text
evidence_mode=decision_image
action_mode=planner_candidates
~~~

它运行结束后不需要重跑。`run_intern_efficiency_parallel.sh` 默认只启动剩余
三种配置，并复用同一份 `selected_indices.json`，因此四组结果使用相同的 10 道题：

| 配置 | 输出目录 | 默认 GPU |
| --- | --- | --- |
| `config_decision_image.yaml` | `experiment_result/eff_image10_detailed` | 0，当前任务 |
| `config_vlm_state.yaml` | `experiment_result/eff_vlm_state10_detailed` | 1 |
| `config_decision_objects.yaml` | `experiment_result/eff_objects10_detailed` | 2 |
| `config_direct_actions.yaml` | `experiment_result/eff_direct_actions10_detailed` | 3 |

**可以现在并行执行，不必等待 GPU 0 的任务结束。** 每个 worker 使用不同的物理
GPU 和独立输出目录。每个配置会加载自己的模型副本，所以并行会增加总显存占用；
启动前用 `nvidia-smi` 确认 GPU 1、2、3 空闲。

## 先检查命令

~~~bash
cd /ssd/wyzhang/EXPRESS-Bench-efficiency
bash run_intern_efficiency_parallel.sh --dry-run
~~~

## 启动剩余三种配置

建议在 `tmux` 中运行，以便断开 SSH 后仍能等待三个 worker：

~~~bash
bash run_intern_efficiency_parallel.sh
~~~

默认使用 GPU 1、2、3。若需要换卡：

~~~bash
GPU_VLM=1 GPU_OBJECTS=6 GPU_DIRECT=7 \
  bash run_intern_efficiency_parallel.sh
~~~

日志写入 `experiment_result/parallel_launcher_logs/`。查看三个 worker 的进度：

~~~bash
cat experiment_result/eff_vlm_state10_detailed/shards/worker_00/progress.json
cat experiment_result/eff_objects10_detailed/shards/worker_00/progress.json
cat experiment_result/eff_direct_actions10_detailed/shards/worker_00/progress.json
~~~

## 中断后恢复

确认原来的三个 worker 已停止后，使用相同的 GPU 映射：

~~~bash
bash run_intern_efficiency_parallel.sh --resume
~~~

不要在同一输出目录已有活动 worker 时重复启动。

## 生成报告

每种配置应保留独立输出目录。完成后可以分别重建报告：

~~~bash
python tools/build_efficiency_report.py \
  experiment_result/eff_vlm_state10_detailed/shards/worker_* \
  --output-dir experiment_result/eff_vlm_state10_detailed --merge-traces
~~~

对 `eff_objects10_detailed`、`eff_direct_actions10_detailed` 和
`eff_image10_detailed` 重复该命令即可。不要把四种配置的原始 trace 混合到同一个
报告目录中。
