"""Compare two complete first-100 EXPRESS harness runs using saved episode records."""
import json
import pickle
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path('/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123')
BASE = Path('/ssd/wyzhang/EXPRESS-Bench-runs/qa100-harness-baseline-20261123')
AFTER = ROOT / 'after'
EXPECTED = set(range(100))


def read_run(directory):
    records = {}
    for path in sorted((directory / 'shards').glob('worker_*/*/result.pkl')):
        row = pickle.loads(path.read_bytes())
        index = int(row['question_ind'])
        if index in records:
            raise ValueError(f'duplicate index {index}: {path}')
        pieces = str(row['EAC']).replace('Your mark:', '').strip().split(',')
        if len(pieces) != 2:
            raise ValueError(f'bad EAC for {index}: {row["EAC"]!r}')
        grounding, accuracy = float(pieces[0]), float(pieces[1])
        if not (0 <= grounding <= 5 and 0 <= accuracy <= 5):
            raise ValueError(f'out of range EAC for {index}')
        records[index] = {
            'question_ind': index, 'type': row['type'],
            'grounding': grounding, 'accuracy_grade': accuracy,
            'accuracy_percent': accuracy * 20,
            'full_score': accuracy == 5,
            'combined_percent': grounding * accuracy * 20,
            'steps': int(row['cnt_step']) + 1,
            'path_length': float(row['path_len']),
            'answer_status': row.get('answer_status'),
            'answer': row['gen_answer'],
            'gold': row['answer'],
        }
    if set(records) != EXPECTED:
        raise ValueError(f'{directory}: found {len(records)} records; missing {sorted(EXPECTED-set(records))}, extra {sorted(set(records)-EXPECTED)}')
    return records


def summarize(records):
    rows = list(records.values())
    groups = defaultdict(list)
    for row in rows:
        groups[row['type']].append(row)
    def metrics(items):
        return {
            'n': len(items),
            'benchmark_C_star_percent': statistics.mean(x['accuracy_percent'] for x in items),
            'benchmark_C_percent': statistics.mean(x['combined_percent'] for x in items),
            'full_score_accuracy_percent': 100 * statistics.mean(x['full_score'] for x in items),
            'mean_grounding_grade': statistics.mean(x['grounding'] for x in items),
            'mean_steps': statistics.mean(x['steps'] for x in items),
            'answer_errors': sum(x['answer_status'] == 'error' for x in items),
        }
    return {'all': metrics(rows), 'by_type': {kind: metrics(items) for kind, items in sorted(groups.items())}}


def bootstrap_differences(before, after, trials=10000):
    rng = random.Random(42)
    diffs = [after[i]['accuracy_percent'] - before[i]['accuracy_percent'] for i in range(100)]
    observed = statistics.mean(diffs)
    samples = sorted(statistics.mean(diffs[rng.randrange(100)] for _ in range(100)) for _ in range(trials))
    return {'mean_percentage_points': observed, 'paired_bootstrap_95_percent_ci': [samples[int(.025*trials)], samples[int(.975*trials)]]}


if __name__ == '__main__':
    before, after = read_run(BASE), read_run(AFTER)
    result = {
        'metric_definition': 'EXPRESS evaluation.py C_star_avg = mean(EAC accuracy grade / 5) * 100; full_score is grade 5',
        'baseline': summarize(before), 'trained': summarize(after),
        'paired_delta': bootstrap_differences(before, after),
        'per_question': [{'index': i, 'type': before[i]['type'],
                          'baseline': before[i], 'trained': after[i],
                          'accuracy_delta_points': after[i]['accuracy_percent'] - before[i]['accuracy_percent']}
                         for i in range(100)],
    }
    path = ROOT / 'analysis.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('baseline', 'trained', 'paired_delta')}, ensure_ascii=False, indent=2))
    print('saved', path)
