"""Recompute historical no-harness and harness metrics on EXPRESS indices 0..99."""
import json
import pickle
import statistics
import sys

import numpy as np
from pathlib import Path

REPO = Path('/ssd/wyzhang/EXPRESS-Bench')
ROOT = Path('/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123')
sys.path.insert(0, str(REPO))
from evaluation import score


def original_rows(limit):
    directory = REPO / 'experiment_result/experiment_result_qwen'
    rows = []
    for index in range(limit):
        row = pickle.loads((directory / str(index) / 'result.pkl').read_bytes())
        assert int(row['question_ind']) == index
        rows.append(row)
    return rows


def intern_rows(limit, directory_name, evidence_mode, action_mode):
    directory = REPO / directory_name
    rows = []
    expected = (evidence_mode, action_mode, 'qwen_vl', 'Intern-Decision-4B')
    for index in range(limit):
        row = pickle.loads((directory / str(index) / 'result.pkl').read_bytes())
        assert int(row['question_ind']) == index
        assert row['intern_decisions']
        for decision in row['intern_decisions']:
            actual = tuple(decision[key] for key in (
                'evidence_mode', 'action_mode', 'answer_backend', 'response_model'))
            assert actual == expected, (index, actual)
            assert not {'state_version', 'shared_state', 'joint_response'} & decision.keys()
        rows.append(row)
    return rows


def shard_rows(directory):
    rows = {}
    for path in (directory / 'shards').glob('worker_*/*/result.pkl'):
        row = pickle.loads(path.read_bytes())
        index = int(row['question_ind'])
        if index in rows:
            raise ValueError(f'duplicate index {index}: {path}')
        rows[index] = row
    if set(rows) != set(range(100)):
        raise ValueError(f'invalid coverage: {sorted(set(range(100)) - set(rows))}')
    return [rows[index] for index in range(100)]


def summarize(rows, directory):
    c, c_star, e_path, d_t = score(rows)
    grades = [int(str(row['EAC']).replace('Your mark:', '').strip().split(',')[1]) for row in rows]
    return {
        'source_directory': str(directory), 'n': len(rows),
        'C_percent': float(c), 'C_star_percent': float(c_star),
        'E_path_percent': float(e_path), 'd_T_m': float(d_t),
        'grade_5_count': sum(grade == 5 for grade in grades),
        'd_T_valid_n': sum(row['goal_dis'] != float('inf') for row in rows),
        'zero_path_count': sum(row['path_len'] == 0 for row in rows),
        'path_le_reference_count': sum(row['path_len'] <= row['geodesic_distance'] for row in rows),
        'mean_steps': statistics.mean(int(row['cnt_step']) + 1 for row in rows),
    }


def accuracy_grade(row):
    return int(str(row['EAC']).replace('Your mark:', '').strip().split(',')[1])


def paired_accuracy(first, second):
    changes = np.array([
        20 * (accuracy_grade(after) - accuracy_grade(before))
        for before, after in zip(first, second)
    ])
    rng = np.random.default_rng(42)
    samples = rng.integers(0, len(changes), size=(10000, len(changes)))
    lower, upper = np.percentile(changes[samples].mean(axis=1), [2.5, 97.5])
    return {
        'n': len(changes), 'C_star_delta_pp': float(changes.mean()),
        'paired_bootstrap_95pct_pp': [float(lower), float(upper)],
        'improved_questions': int((changes > 0).sum()),
        'worsened_questions': int((changes < 0).sum()),
        'tied_questions': int((changes == 0).sum()),
        'bootstrap_seed': 42, 'bootstrap_samples': 10000,
    }


original_dir = REPO / 'experiment_result/experiment_result_qwen'
intern_dir = REPO / 'experiment_result_intern_vlm_state_fixed'
image_planner_dir = REPO / 'experiment_result_intern_decision_image_fixed'
direct_dir = REPO / 'experiment_result_intern_direct_actions_fixed'
harness_dir = Path('/ssd/wyzhang/EXPRESS-Bench-runs/qa100-harness-baseline-20261123')
trained_dir = ROOT / 'after-fast'
direct_first100 = intern_rows(100, direct_dir.name, 'decision_image', 'direct_actions')
harness_first100 = shard_rows(harness_dir)
report = {
    'metric_implementation': str(REPO / 'evaluation.py'),
    'question_indices': '0..99 in data/express-bench.json',
    'original_fine_eqa_qwen_first100': summarize(original_rows(100), original_dir),
    'intern_vlm_state_no_harness_first100': summarize(intern_rows(100, intern_dir.name, 'vlm_state', 'planner_candidates'), intern_dir),
    'intern_image_planner_no_harness_first100': summarize(intern_rows(100, image_planner_dir.name, 'decision_image', 'planner_candidates'), image_planner_dir),
    'intern_direct_actions_no_harness_first100': summarize(direct_first100, direct_dir),
    'harness_original_first100': summarize(harness_first100, harness_dir),
    'paired_direct_harness_accuracy_first100': paired_accuracy(direct_first100, harness_first100),
    'harness_ppo20_first100': summarize(shard_rows(trained_dir), trained_dir),
    'original_fine_eqa_qwen_all2044': summarize(original_rows(2044), original_dir),
    'intern_vlm_state_no_harness_all2044': summarize(intern_rows(2044, intern_dir.name, 'vlm_state', 'planner_candidates'), intern_dir),
    'intern_image_planner_no_harness_all2044': summarize(intern_rows(2044, image_planner_dir.name, 'decision_image', 'planner_candidates'), image_planner_dir),
    'intern_direct_actions_no_harness_all2044': summarize(intern_rows(2044, direct_dir.name, 'decision_image', 'direct_actions'), direct_dir),
    'provenance_note': 'Fine-EQA/Qwen has no saved launch manifest. All Intern no-harness modes use completed fixed runs; their traces confirm evidence/action modes, Qwen answer backend, and no harness fields. The earlier, incomplete experiment_result_intern_vlm_state run has different first-100 results.',
}
assert report['intern_vlm_state_no_harness_first100']['C_star_percent'] == 68.8
assert report['intern_image_planner_no_harness_first100']['C_star_percent'] == 70.8
assert report['intern_direct_actions_no_harness_first100']['C_star_percent'] == 66.2
assert report['harness_original_first100']['C_star_percent'] == 67.6
assert report['harness_ppo20_first100']['C_star_percent'] == 64.4
assert round(report['intern_vlm_state_no_harness_all2044']['C_percent'], 2) == 39.30
assert round(report['intern_image_planner_no_harness_all2044']['C_percent'], 2) == 48.47
assert round(report['intern_direct_actions_no_harness_all2044']['C_percent'], 2) == 33.60
path = ROOT / 'comparison_original_first100.json'
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
for key in ('original_fine_eqa_qwen_first100', 'intern_vlm_state_no_harness_first100', 'intern_image_planner_no_harness_first100', 'intern_direct_actions_no_harness_first100', 'harness_original_first100', 'harness_ppo20_first100', 'original_fine_eqa_qwen_all2044', 'intern_vlm_state_no_harness_all2044', 'intern_image_planner_no_harness_all2044', 'intern_direct_actions_no_harness_all2044'):
    print(key, {k: v for k, v in report[key].items() if k != 'source_directory'})
print('saved', path)
