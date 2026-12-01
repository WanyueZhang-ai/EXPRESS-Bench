"""Count executed actions from the exact episode provenance used in full analysis."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from analyze import read_run

root = Path('/ssd/wyzhang/EXPRESS-Bench-runs/qa100-ppo20-20261123')
baseline = Path('/ssd/wyzhang/EXPRESS-Bench-runs/qa100-harness-baseline-20261123')
trained = root / 'after-fast'

def parse_trace_line(line):
    try:
        return json.loads(line)
    except json.JSONDecodeError as error:
        # An interrupted write left q14 step 8 attached to its resumed step 0.
        # Keep only the complete resumed record after the broken prefix.
        marker = '{"schema_version": "express-bench-intern-decision-v1", "question_index":'
        offset = line.find(marker, max(1, error.pos - 2))
        if offset < 0:
            raise
        return json.loads(line[offset:])

def traces(directory):
    rows = defaultdict(list)
    for path in sorted((directory / 'shards').glob('worker_*/intern_decisions.jsonl')):
        for line in path.read_text().splitlines():
            if line.strip():
                item = parse_trace_line(line)
                rows[int(item['question_index'])].append(item)
    return rows

base_logs = traces(baseline)
original_logs = traces(root / 'after')
fast_logs = traces(trained)
base_records, trained_records = read_run(baseline), read_run(trained)

def summarize(logs, records):
    actions = Counter()
    steps_match = 0
    missing = []
    maxed = 0
    per_question = []
    for index in range(100):
        items = logs.get(index, [])
        if not items:
            missing.append(index)
            continue
        step_actions = {int(item['step']): item.get('executed_action', item['action']) for item in items}
        if len(step_actions) == records[index]['steps']:
            steps_match += 1
        count = Counter(step_actions.values())
        actions.update(count)
        per_question.append({'index': index, 'steps': records[index]['steps'], 'trace_steps': len(step_actions), 'actions': dict(count)})
    return {'actions':dict(actions), 'trace_steps_match_results':steps_match,'missing_indices':missing,'per_question':per_question}

selected = {}
for index in range(100):
    files = list((trained / 'shards').glob(f'worker_*/{index}/result.pkl'))
    if len(files) != 1:
        raise RuntimeError(f'q{index} has {len(files)} results')
    worker = files[0].parent.parent.name
    if worker == 'worker_16':
        selected[index] = original_logs[index]
    elif worker == 'worker_17':
        path = root / 'after-help' / f'q{index}' / 'intern_decisions.jsonl'
        selected[index] = [item for line in path.read_text().splitlines() if line.strip() for item in [parse_trace_line(line)] if item['question_index'] == index]
    else:
        selected[index] = [x for x in fast_logs[index] if x['question_index'] == index]

out={'baseline':summarize(base_logs,base_records),'trained':summarize(selected,trained_records)}
(root/'analysis_actions_full.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
for name in ('baseline','trained'):
    x=out[name]
    print(name, 'actions', x['actions'], 'trace_steps_match_results',x['trace_steps_match_results'],'missing',x['missing_indices'])
