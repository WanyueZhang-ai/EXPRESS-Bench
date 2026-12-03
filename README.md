# [Beyond the Destination: A Novel Benchmark for Exploration-Aware Embodied Question Answering](https://arxiv.org/pdf/2503.11117)
A Large-scale Embodied Question Answering (EQA) benchmark and method

### Abstract
Embodied Question Answering (EQA) is a challenging task in embodied intelligence that requires agents to dynamically explore 3D environments, actively gather visual information, and perform multi-step reasoning to answer questions. However, current EQA approaches suffer from critical limitations in exploration efficiency, dataset design, and evaluation metrics. Moreover, existing datasets often introduce biases or prior knowledge, leading to disembodied reasoning, while frontier-based exploration strategies struggle in cluttered environments and fail to ensure fine-grained exploration of task-relevant areas. To address these challenges, we construct the **EXP**loration-awa**R**e **E**mbodied que**S**tion an**S**wering **Bench**mark (EXPRESS-Bench), the largest dataset designed specifically to evaluate both exploration and reasoning capabilities. EXPRESS-Bench consists of 777 exploration trajectories and 2,044 question-trajectory pairs. To improve exploration efficiency, we propose Fine-EQA, a hybrid exploration model that integrates frontier-based and goal-oriented navigation to guide agents toward task-relevant regions more effectively. Additionally, we introduce a novel evaluation metric, Exploration-Answer Consistency (EAC), which ensures faithful assessment by measuring the alignment between answer grounding and exploration reliability. Extensive experimental comparisons with state-of-the-art EQA models demonstrate the effectiveness of our EXPRESS-Bench in advancing embodied exploration and question reasoning.

### Recent EXPRESS variants and results (2026)

The [experiment index](docs/experiments/README.md) groups each implementation branch with its test status, run manifest, metrics, and per-question results. The original benchmark and Fine-EQA entry point remain in this branch. Model weights, HM3D assets, and large visual outputs are downloaded separately.

| Area | Implementation | Evidence |
| --- | --- | --- |
| Jev fair and semantic-oracle routing | [Jev scripts](Jev_scripts/) | [Historical full-run comparison](docs/experiments/historical-variants-summary.json) |
| Intern-Decision modes, shared episode memory, Habitat VLN adapter, and PPO | [harness/RL branch](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/intern-decision-harness-rl) | [100-question PPO20 report](docs/experiments/qa100-ppo20-20261123/report1123.md) |
| Intern room/stop/EAC with Qwen3.5 or Intern-generated final answer | [full-call branch](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/intern-all-backends-20261129) | [2,044-question Qwen-answer](docs/experiments/intern-all-calls-20261129/report.md) and [Intern-answer](docs/experiments/intern-generate-qa-20261130/report.md) runs |
| Local Qwen3.5 baseline, QA browser, reporting tools, and VLN refinements | [local-features branch](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/local-features-20261201) | [2,044-question Qwen3.5 baseline](docs/experiments/qwen35-4b-full-20261128/report.md) |
| Evidence-aware active perception | [active-perception branch](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/evidence-aware-active-perception) | One-question Habitat wiring check; no full benchmark comparison yet |
| Efficiency profiling and reproducible sampling | [efficiency branch](https://github.com/WanyueZhang-ai/EXPRESS-Bench/tree/codex/efficiency-analysis) | [Four-mode, matched 10-question report](docs/experiments/efficiency/intern_efficiency_analysis.md) |

EAC scores are model judgments, not human-verified answer accuracy. Compare rows only with the same question set, scoring model, and navigation budget; the [experiment index](docs/experiments/README.md) explains each comparison.

### Installation

Set up the conda environment (Linux, Python 3.9):
```
conda env create -f environment.yml
conda activate fine-eqa
pip install -e .
```

Install the latest version of [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) on headless machines:

```
conda install habitat-sim headless -c conda-forge -c aihabitat
```

Install [Prismatic VLM](https://github.com/TRI-ML/prismatic-vlms):
```
git clone https://github.com/TRI-ML/prismatic-vlms.git
cd prismatic-vlms
pip install -e .
```

### EXPRESS-Bench

EXPRESS-Bench comprises 777 exploration trajectories and 2,044 question-trajectory pairs. The corresponding question-answer pairs are stored in [express-bench.json](data/express-bench.json), while the full set of episodes for EXPRESS-Bench can be accessed from [[Google Drive](https://drive.google.com/file/d/1_FyeWi62d7NcB2VtBQPwkHSpsiWAQaL3/view?usp=sharing)], [[Baidu](https://pan.baidu.com/s/1s_q_QedXMFQzgvY4Ty6Unw?pwd=mj3f)] and [[ModelScope](https://www.modelscope.cn/datasets/kxxxxxxx/EXPRESS-Bench)].

To obtain the train and val splits of the HM3D dataset, please download them [here](https://github.com/matterport/habitat-matterport-3dresearch). Note that semantic annotations are required, and access must be requested in advance.

Afterward, your [data](data) directory structure should be:

```
|→ data
	|→ episode
		|→ 0000-00006-HkseAnWCgqk
		|→ ...
	|→ hm3d
		|→ train
			|→ 00000-kfPV7w3FaU5
			|→ ...
		|→ val
			|→ 00800-TEEsavR23oF
			|→ ...
	|→ express-bench.json
```

### Fine-EQA

Optional per-call, per-step and per-episode timing/token analysis is documented
in [docs/efficiency.md](docs/efficiency.md). Use `--efficiency-mode detailed`
to observe supported visual encoding boundaries, or `--efficiency` for
lightweight end-to-end measurements. Profiling is disabled by default.

Start with `--sample-size 10 --sample-seed 42` to validate only ten randomly
selected questions. The full Chinese server workflow, including monitoring and
resume, is in [docs/server-efficiency-quickstart.zh-CN.md](docs/server-efficiency-quickstart.zh-CN.md).

To run the Fine-EQA model, you can use the following command:

```
python main.py -cf fine_eqa.yaml
```

### Acknowledgement
This project is built upon the [explore-eqa](https://github.com/Stanford-ILIAD/explore-eqa). We sincerely thank the authors for their excellent work and open-source contribution, which served as a solid foundation for our development.

### Citation
If you use this code for your research, please cite our paper.
```
@inproceedings{EXPRESSBench,
title={Beyond the Destination: A Novel Benchmark for Exploration-Aware Embodied Question Answering},
author={Jiang, Kaixuan and Liu, Yang and Chen, Weixing and Luo, Jingzhou and Chen, Ziliang and Pan, Ling and Li, Guanbin and Lin, Liang},
year={2025},
booktitle={IEEE/CVF International Conference on Computer Vision (ICCV)}
}
```
If you have any question about this code, feel free to reach (jiangkx3@mail2.sysu.edu.cn or liuy856@mail.sysu.edu.cn).
