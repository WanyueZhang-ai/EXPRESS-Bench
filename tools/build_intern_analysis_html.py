#!/usr/bin/env python3
"""Build a self-contained, evidence-backed EXPRESS-Bench results report.

Run with the Fine-EQA environment to decode selected locally produced trajectory
pickles. Aggregate results are read with the existing non-executing reader.
"""
from __future__ import annotations

import base64
import html
import importlib.util
import io
import json
import math
import pickle
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'express_expanded_analysis.html'
_spec = importlib.util.spec_from_file_location('express_report_reader', ROOT / 'tools/build_express_report.py')
_reader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reader)
num = _reader.num
parse_eac = _reader.parse_eac


def metric_summary(rows):
    z = _reader.metrics(list(rows))
    eff = []
    paths = []
    zeros = 0
    for r in rows:
        p, g = num(r.get('path_len')), num(r.get('geodesic_distance'))
        if p is not None:
            paths.append(p)
            zeros += p == 0
        if p is not None and g is not None and max(p, g) > 0:
            eff.append(g / max(p, g))
    z['NPL'] = round(statistics.fmean(eff), 4) if eff else None
    z['NPL_n'] = len(eff)
    z['path_mean'] = round(statistics.fmean(paths), 3) if paths else None
    z['path_median'] = round(statistics.median(paths), 3) if paths else None
    z['path_zero'] = zeros
    return z


def diagnose_invalid_targets(traces):
    out = defaultdict(lambda: {'total': 0, 'invalid_target': 0})
    for x in traces:
        ids = x.get('candidate_ids') or {}
        goe, fbe = bool(ids.get('goe')), bool(ids.get('fbe'))
        group = 'both' if goe and fbe else 'goe_only' if goe else 'fbe_only' if fbe else 'none'
        out[group]['total'] += 1
        out[group]['invalid_target'] += x.get('fallback_reason') == 'invalid_target'
    return dict(out)


def diagnose_direct_zero_paths(rows, traces):
    out = {'zero_path': 0, 'no_forward': 0, 'collision_only': 0, 'immediate_stop': 0,
           'turns_then_stop': 0, 'turns_until_limit': 0, 'examples': []}
    for q, r in rows.items():
        if num(r.get('path_len')) != 0:
            continue
        out['zero_path'] += 1
        ts = traces.get(q, [])
        fwd = [x for x in ts if x.get('action') == 'move_forward']
        if not fwd:
            out['no_forward'] += 1
            if len(ts) == 1 and ts[0].get('action') == 'stop': out['immediate_stop'] += 1
            elif any(x.get('action') == 'stop' for x in ts): out['turns_then_stop'] += 1
            else: out['turns_until_limit'] += 1
        elif all((x.get('transition') or {}).get('collided') for x in fwd):
            out['collision_only'] += 1
        if len(out['examples']) < 8:
            out['examples'].append({'question_index': q, 'actions': dict(Counter(x.get('action') for x in ts)),
                                    'goal_dis': num(r.get('goal_dis'))})
    return out


def read_traces(path, id_key):
    by_q = defaultdict(list)
    if not path.exists(): return by_q
    with path.open(encoding='utf-8', errors='replace') as f:
        for line in f:
            try: x = json.loads(line)
            except json.JSONDecodeError: continue
            q = x.get(id_key)
            if isinstance(q, int): by_q[q].append(x)
    return by_q


def read_rows(path):
    return _reader.read_episode_pickles(path)


def efficiency_summary(rows, traces):
    """Summarize model-call cost and per-episode exploration efficiency."""
    flat = [x for seq in traces.values() for x in seq]
    lat = [num(x.get('latency_ms')) for x in flat if num(x.get('latency_ms')) is not None]
    inp = [num((x.get('usage') or {}).get('input_tokens')) for x in flat if num((x.get('usage') or {}).get('input_tokens')) is not None]
    out = [num((x.get('usage') or {}).get('output_tokens')) for x in flat if num((x.get('usage') or {}).get('output_tokens')) is not None]
    decisions = len(flat)
    fallback = sum(bool(x.get('fallback')) for x in flat)
    stop = sum(x.get('action') == 'stop' for x in flat)
    episodes = len(set(traces) & set(rows))
    steps = [num(r.get('cnt_step')) for r in rows.values() if num(r.get('cnt_step')) is not None]
    paths = [num(r.get('path_len')) for r in rows.values() if num(r.get('path_len')) is not None]
    def mean(xs): return statistics.fmean(xs) if xs else None
    def p50(xs): return statistics.median(xs) if xs else None
    def p95(xs):
        if not xs: return None
        vals = sorted(xs); return vals[min(len(vals)-1, int(.95*(len(vals)-1)))]
    def f(x): return round(x, 3) if x is not None else None
    return {
        'episodes': episodes, 'decisions': decisions, 'decisions_per_episode': f(decisions / episodes) if episodes else None,
        'fallback': fallback, 'fallback_pct': f(100 * fallback / decisions) if decisions else None,
        'stop': stop, 'stop_pct': f(100 * stop / decisions) if decisions else None,
        'lat_mean': f(mean(lat)), 'lat_p50': f(p50(lat)), 'lat_p95': f(p95(lat)),
        'input_mean': f(mean(inp)), 'output_mean': f(mean(out)), 'input_total': int(sum(inp)) if inp else None,
        'output_total': int(sum(out)) if out else None, 'steps_mean': f(mean(steps)), 'steps_p50': f(p50(steps)),
        'path_mean': f(mean(paths)), 'path_p50': f(p50(paths)),
    }


def by_type(rows):
    out = []
    for typ in sorted({r.get('type') or 'unknown' for r in rows}):
        rr = [r for r in rows if (r.get('type') or 'unknown') == typ]
        out.append({'type': typ, **metric_summary(rr)})
    return out


def fmt(x, digits=2):
    return '—' if x is None or not isinstance(x, (int, float)) or not math.isfinite(x) else f'{x:,.{digits}f}'


def esc(x): return html.escape(str(x if x is not None else '—'))


def image_uri(path, max_side=680, quality=82):
    from PIL import Image, ImageOps
    if not path.exists(): return None
    with Image.open(path) as raw:
        im = ImageOps.exif_transpose(raw).convert('RGB')
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO(); im.save(buf, 'JPEG', quality=quality, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def path_svg(raw_path, title):
    points = []
    if isinstance(raw_path, dict):
        for _, state in sorted(raw_path.items(), key=lambda item: int(item[0].split('_')[-1])):
            p = state.get('pts') if isinstance(state, dict) else None
            if isinstance(p, _reader.Opaque):
                p = p.value
            try:
                x, _, z = (float(p[0]), float(p[1]), float(p[2]))
                if math.isfinite(x) and math.isfinite(z): points.append((x, z))
            except Exception: pass
    if not points: return '<p class="muted">该样本没有可绘制的逐步坐标。</p>'
    xs, zs = [p[0] for p in points], [p[1] for p in points]
    lo_x, hi_x, lo_z, hi_z = min(xs), max(xs), min(zs), max(zs)
    span_x, span_z = max(hi_x-lo_x, .25), max(hi_z-lo_z, .25)
    scale = min(530/span_x, 260/span_z)
    def xy(p): return (40+(p[0]-lo_x)*scale, 30+(hi_z-p[1])*scale)
    path = ' '.join(f'{x:.1f},{y:.1f}' for x,y in map(xy, points))
    sx,sy=xy(points[0]);ex,ey=xy(points[-1])
    return (f'<svg class="pathplot" viewBox="0 0 620 330" role="img" aria-label="{esc(title)} 的逐步位置俯视投影">'
            f'<rect width="620" height="330" rx="12" fill="#f5f8fb"/>'
            f'<polyline points="{path}" fill="none" stroke="#4263a7" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="6" fill="#198a67"/><circle cx="{ex:.1f}" cy="{ey:.1f}" r="6" fill="#d3643c"/>'
            f'<text x="18" y="310" font-size="14" fill="#4e607b">起点 ● 绿色　终点 ● 橙色　逐步位置 {len(points)} 个</text></svg>')


def find_episode_path(key, q):
    if key == 'qwen': return ROOT / 'experiment_result/experiment_result_qwen' / str(q)
    if key in ('jev_fair','jev_oracle'):
        name = 'experiment_result_jev_8gpu' if key == 'jev_fair' else 'experiment_result_jev_oracle_8gpu'
        return next((ROOT / 'experiment_result' / name / 'shards').glob(f'worker_*/{q}'), None)
    if key in ('jev_fair_single','jev_oracle_single'):
        name = 'experiment_result_jev' if key == 'jev_fair_single' else 'experiment_result_jev_oracle'
        return ROOT / 'experiment_result' / name / str(q)
    return ROOT / ('experiment_result_intern_' + {'image':'decision_image','objects':'decision_objects',
                                                   'direct':'direct_actions','state':'vlm_state'}[key] + '_fixed') / str(q)


def example(key, q):
    directory = find_episode_path(key, q)
    if directory is None or not (directory / 'result.pkl').exists(): return None
    # Use the repository's non-executing scalar reader. A normal pickle.load
    # requires optional Habitat/quaternion classes even though this report only
    # needs scalar fields and embedded PNGs.
    r = _reader.safe_pickle_read(directory / 'result.pkl')
    if not isinstance(r, dict): return None
    step = int(r.get('cnt_step') or 0)
    final = directory / f'{step}.png'
    if not final.exists(): final = directory / f'{step-1}.png'
    return {'key': key, 'q': q, 'directory': str(directory.relative_to(ROOT)), 'question': r.get('question'),
            'type':r.get('type'),'answer':r.get('answer'),'gen_answer':r.get('gen_answer'),
            'EAC':r.get('EAC'),'step':step,'path_len':num(r.get('path_len')),'geodesic':num(r.get('geodesic_distance')),
            'goal_dis':num(r.get('goal_dis')),'start_image':image_uri(directory / '0.png'),
            'final_image':image_uri(final), 'final_filename':final.name if final.exists() else None,
            'path_svg':path_svg(r.get('path'), f'{key} #{q}')}


def table(headers, rows):
    return '<div class="tablewrap"><table><thead><tr>' + ''.join(f'<th>{esc(x)}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def meter(value, maximum=100):
    v = max(0,min(100,(value or 0)/maximum*100))
    return f'<div class="meter"><i style="width:{v:.1f}%"></i></div>'

CONDITIONS = [
    ('qwen', 'Qwen baseline', '原始 Fine-EQA 的 Prismatic 感知、TSDF 地图和 FBE/GOE 导航；本地 Qwen3-VL-8B 负责相关 VLM 调用、回答与 EAC 评分。', '公平输入；与论文 GPT-4o-mini 评估条件不同。'),
    ('jev_fair', 'JEV fair · 8 GPU', 'JEV 接收当前 VLM/TSDF 候选和场景摘要，决定停止、FBE/GOE 模式及目标；仍由 Qwen 回答和评分。', '公平输入；多 GPU 分片全量运行。'),
    ('jev_fair_single', 'JEV fair · 单卡', '与 JEV fair 相同的路由设置，单卡顺序运行；仅保存前 42 题。', '小样本历史运行；不可直接与全量均值比较。'),
    ('jev_oracle', 'JEV semantic oracle · 8 GPU', 'JEV 额外接收当前 Habitat 语义传感器视野内的物体类别；不是全场景语义图，回答和 EAC 仍由 Qwen 完成。', '特权感知条件；HTTP 402 大量回退。'),
    ('jev_oracle_single', 'JEV semantic oracle · 单卡', '与语义 oracle 相同的当前视野语义输入，单卡顺序运行；仅保存前 38 题。', '小样本历史运行。'),
    ('image', 'Intern · decision_image', 'Intern-Decision-4B 读取当前 RGB 画面，同时接收规划器生成的候选；输出停止、FBE/GOE 模式和目标 ID。', '公平 RGB 输入；Qwen 负责回答和 EAC；已完成 2044 题。'),
    ('state', 'Intern · vlm_state', 'Prismatic/TSDF 先形成场景状态与候选，Intern-Decision-4B 基于文字化状态做规划选择。', '公平输入；Qwen 负责回答和 EAC；已完成 2044 题。'),
    ('objects', 'Intern · decision_objects', 'Intern-Decision-4B 接收当前 Habitat 语义视野内的物体类别与相对信息，再从规划器候选中选择。', '特权语义输入；2044 题已完成。'),
    ('direct', 'Intern · direct_actions', 'Intern-Decision-4B 读取当前 RGB，直接选择 move_forward、turn_left、turn_right 或 stop，每次最多执行一个 Habitat 动作。', '不使用 TSDF 目标规划；Qwen 负责回答和 EAC；已完成 2044 题。'),
]

PATHS = {
    'qwen': ROOT / 'experiment_result/experiment_result_qwen',
    'jev_fair': ROOT / 'experiment_result/experiment_result_jev_8gpu',
    'jev_fair_single': ROOT / 'experiment_result/experiment_result_jev',
    'jev_oracle': ROOT / 'experiment_result/experiment_result_jev_oracle_8gpu',
    'jev_oracle_single': ROOT / 'experiment_result/experiment_result_jev_oracle',
    'image': ROOT / 'experiment_result_intern_decision_image_fixed',
    'state': ROOT / 'experiment_result_intern_vlm_state_fixed',
    'objects': ROOT / 'experiment_result_intern_decision_objects_fixed',
    'direct': ROOT / 'experiment_result_intern_direct_actions_fixed',
}


def pct(part, whole): return (part / whole * 100) if whole else 0.0


def qstats(rows_by_key, common):
    return {k: metric_summary([v[i] for i in sorted(common)]) for k,v in rows_by_key.items() if common <= set(v)}


def text_card(title, body, color='blue'):
    return f'<div class="callout {color}"><h3>{esc(title)}</h3><p>{body}</p></div>'


def make_example_card(e, title=None, open_=False):
    if e is None: return ''
    a = esc(e['answer']); b = esc(e['gen_answer']); question = esc(e['question'])
    g = '不可达 / ∞' if e['goal_dis'] is None else fmt(e['goal_dis']) + ' m'
    imgs = ''
    for label,src in [('起始画面',e['start_image']),('终止画面',e['final_image'])]:
        imgs += f'<figure><figcaption>{label}</figcaption>' + (f'<img loading="lazy" src="{src}" alt="{esc(title or e["key"])} {label}">' if src else '<p>未保存图像</p>') + '</figure>'
    return f'''<details class="case" {'open' if open_ else ''}>
      <summary><span>{esc(title or e['key'])}</span><small>题 #{e['q']} · {esc(e['type'])} · EAC {esc(e['EAC'])} · 路径 {fmt(e['path_len'])} m</small></summary>
      <div class="casebody"><p class="question">{question}</p>
      <div class="answers"><div><b>标准答案</b><p>{a}</p></div><div><b>实际答案</b><p>{b}</p></div></div>
      <div class="casemeta"><span>停止步：{e['step']}</span><span>累计路径：{fmt(e['path_len'])} m</span><span>参考路径：{fmt(e['geodesic'])} m</span><span>终点距目标：{g}</span><span>EAC：{esc(e['EAC'])}</span></div>
      <div class="images">{imgs}</div><div class="pathbox"><h4>保存的逐步位置（俯视 X–Z）</h4>{e['path_svg']}</div>
      <p class="source">来源：{esc(e['directory'])}/result.pkl；终止画面 {esc(e['final_filename'])}。折线连接逐步保存的位置，不等同于导航网格中的完整最短路径。</p></div></details>'''


def build_report():
    rows = {k: read_rows(p) for k,p in PATHS.items()}
    metrics = {k: metric_summary(list(v.values())) for k,v in rows.items()}
    traces = {k: read_traces(PATHS[k]/'intern_decisions.jsonl','question_index') for k in ['image','state','objects','direct']}
    efficiency = {k: efficiency_summary(rows[k], traces[k]) for k in ['image','state','objects','direct']}
    jev_traces = {k: read_traces(PATHS[k]/'jev_decisions.jsonl','episode_id') for k in ['jev_fair','jev_oracle']}
    now = datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
    active = {}
    try:
        import subprocess
        ps = subprocess.run(['ps','-eo','args'],capture_output=True,text=True,check=True).stdout
    except Exception: ps = ''
    for k in ['image','state','objects','direct']:
        p = PATHS[k]/'progress.json'
        progress = json.loads(p.read_text()) if p.exists() else {}
        active[k] = {'progress': progress, 'process_alive': 'InternDecision_scripts.run_intern_decision' in ps and f'--output-dir {PATHS[k].name}' in ps}
    shared = set.intersection(*(set(rows[k]) for k in ['qwen','image','state','objects','direct']))
    shared_metrics = qstats({k:rows[k] for k in ['qwen','image','state','objects','direct']}, shared)
    objects_lengths = sorted(num(x.get('path_len')) for x in rows['objects'].values())
    long = {'median':statistics.median(objects_lengths), 'p90':objects_lengths[int(.9*(len(objects_lengths)-1))],
            'p95':objects_lengths[int(.95*(len(objects_lengths)-1))],
            'over200':sum(x>200 for x in objects_lengths),'over500':sum(x>500 for x in objects_lengths)}
    def trflat(k): return [x for q,seq in traces[k].items() if q in rows[k] for x in seq]
    invalid = {k:diagnose_invalid_targets(trflat(k)) for k in ['image','state','objects']}
    action_counts = {k:Counter(x.get('action') for x in trflat(k)) for k in ['image','state','objects','direct']}
    direct_zero = diagnose_direct_zero_paths(rows['direct'],traces['direct'])
    direct_under_ref = sum(num(x.get('path_len')) is not None and num(x.get('geodesic_distance')) is not None and num(x['path_len']) < num(x['geodesic_distance']) for x in rows['direct'].values())
    oracle_402 = sum(x.get('fallback_reason')=='jev_http_402' for seq in jev_traces['jev_oracle'].values() for x in seq)
    oracle_402_eps = sum(any(x.get('fallback_reason')=='jev_http_402' for x in seq) for seq in jev_traces['jev_oracle'].values())
    fair_invalid = sum(x.get('fallback_reason')=='invalid_target' for seq in jev_traces['jev_fair'].values() for x in seq)
    fair_trace_n = sum(map(len,jev_traces['jev_fair'].values()))
    missing = {k:{'count':metrics[k]['n']-metrics[k]['goal_n'],
                  'overlap_qwen':len({q for q,r in rows[k].items() if num(r.get('goal_dis')) is None} & {q for q,r in rows['qwen'].items() if num(r.get('goal_dis')) is None})} for k in rows}
    examples = [(key,example(key,4)) for key,_title,*_ in CONDITIONS]
    extras = [('objects_long',example('objects',1277)),('direct_zero',example('direct',1232)),('missing_goal',example('image',0))]
    affected_402 = next((q for q,seq in jev_traces['jev_oracle'].items() if any(x.get('fallback_reason')=='jev_http_402' for x in seq) and q in rows['jev_oracle']),None)
    if affected_402 is not None: extras.append(('oracle_402',example('jev_oracle',affected_402)))

    paper_metrics = {'C':40.55,'C_star':63.95,'E_path':16.22,'d_T':6.43,'NPL':.34}
    full_keys = ['qwen','jev_fair','jev_oracle','image','state','objects','direct']
    partial_keys = ['jev_fair_single','jev_oracle_single']
    def metric_rows(keys):
        out=[]
        for k in keys:
            x=metrics[k]; name=next(t for key,t,*_ in CONDITIONS if key==k)
            status='完成' if x['n']==2044 else '进行中' if k in active and active[k]['process_alive'] else '历史部分结果'
            out.append([f'<b>{esc(name)}</b><br><small>{status}</small>',f'{x["n"]}/2044',fmt(x['answer_success'])+'%',fmt(x['C']),fmt(x['C_star']),fmt(x['E_path']),f'{fmt(x["d_T"])} <small>n={x["goal_n"]}</small>',fmt(x['NPL'],3)])
        return out
    heads=['设置','结果覆盖','严格准确率','C ↑','C* ↑','E_path ↑','d_T ↓（m）','NPL ↑']
    paper_row=['<b>论文 Fine-EQA</b><br><small>Table 2 / 7</small>','2044 / 2044','—',fmt(paper_metrics['C']),fmt(paper_metrics['C_star']),fmt(paper_metrics['E_path']),fmt(paper_metrics['d_T']),fmt(paper_metrics['NPL'],3)]
    full_table=table(heads,[paper_row]+metric_rows(full_keys))
    partial_table=table(heads,metric_rows(partial_keys))
    efficiency_table=table(['设置','决策步','每题决策','回退率','平均延迟 ms','P50 / P95 ms','输入 token/次','输出 token/次','平均步数','平均路径 m'],[
        [esc(next(t for key,t,*_ in CONDITIONS if key==k)),str(efficiency[k]['decisions']),fmt(efficiency[k]['decisions_per_episode']),fmt(efficiency[k]['fallback_pct'])+'%',fmt(efficiency[k]['lat_mean']),f"{fmt(efficiency[k]['lat_p50'])} / {fmt(efficiency[k]['lat_p95'])}",fmt(efficiency[k]['input_mean']),fmt(efficiency[k]['output_mean']),fmt(efficiency[k]['steps_mean']),fmt(efficiency[k]['path_mean'])] for k in ['image','state','objects','direct']])
    common_table=table(['设置','共同题数','严格准确率','C','C*','E_path','d_T（有效 n）','NPL'],[
        [esc(next(t for key,t,*_ in CONDITIONS if key==k)),str(len(shared)),fmt(shared_metrics[k]['answer_success'])+'%',fmt(shared_metrics[k]['C']),fmt(shared_metrics[k]['C_star']),fmt(shared_metrics[k]['E_path']),f'{fmt(shared_metrics[k]["d_T"])} <small>n={shared_metrics[k]["goal_n"]}</small>',fmt(shared_metrics[k]['NPL'],3)] for k in ['qwen','image','state','objects','direct']])
    type_table=table(['题型','共同 n','Qwen C','图像 C','状态 C','物体 C','直接动作 C'],[
        [esc(t),str(sum((rows['qwen'][q].get('type') or 'unknown')==t for q in shared))]+[fmt(metric_summary([rows[k][q] for q in shared if (rows[k][q].get('type') or 'unknown')==t])['C']) for k in ['qwen','image','state','objects','direct']]
        for t in sorted({rows['qwen'][q].get('type') or 'unknown' for q in shared})])
    setting_cards=''.join(f'<article class="setting"><div><h3>{esc(title)}</h3><p>{esc(desc)}</p></div><p class="note">{esc(note)}</p></article>' for _key,title,desc,note in CONDITIONS)
    status_cards=''.join(f'<div class="statuscard"><strong>{esc(next(t for key,t,*_ in CONDITIONS if key==k))}</strong><b>{metrics[k]["n"]} / 2044</b>{meter(metrics[k]["n"],2044)}<small>{"进程运行中" if active[k]["process_alive"] else "已完成" if metrics[k]["n"]==2044 else "无对应进程"} · progress.json {active[k]["progress"].get("completed_questions","—")}</small></div>' for k in ['image','state','objects','direct'])
    missing_table=table(['设置','有限 d_T / 已完成','排除的 ∞','与 baseline ∞ 重叠'],[[esc(next(t for key,t,*_ in CONDITIONS if key==k)),f'{metrics[k]["goal_n"]}/{metrics[k]["n"]}',str(missing[k]['count']),str(missing[k]['overlap_qwen'])] for k in ['qwen','jev_fair','jev_oracle','image','state','objects','direct']])
    invalid_table=table(['Intern 设置','同时有 GOE/FBE 的步数','invalid_target','该条件下回退率','仅有 FBE 时 invalid_target'],[[esc(next(t for key,t,*_ in CONDITIONS if key==k)),str(invalid[k].get('both',{}).get('total',0)),str(invalid[k].get('both',{}).get('invalid_target',0)),fmt(pct(invalid[k].get('both',{}).get('invalid_target',0),invalid[k].get('both',{}).get('total',0)))+'%',str(invalid[k].get('fbe_only',{}).get('invalid_target',0))] for k in ['image','state','objects']])
    examples_html=''.join(make_example_card(e,next(t for key,t,*_ in CONDITIONS if key==k),open_=(k=='qwen')) for k,e in examples)
    extra_titles={'objects_long':'超长路径实例：decision_objects #1277','direct_zero':'零路径实例：direct_actions #1232','missing_goal':'终点不可达实例：decision_image #0','oracle_402':f'HTTP 402 实例：JEV oracle #{affected_402}'}
    extras_html=''.join(make_example_card(e,extra_titles[k]) for k,e in extras)
    deltas = {k:shared_metrics[k]['C']-shared_metrics['qwen']['C'] for k in ['image','state','objects','direct']}
    overall = f'''<div class="insights">
      {text_card('当前最好看的 Intern C',f'共同 {len(shared)} 题中，decision_image 的 C 为 <b>{fmt(shared_metrics["image"]["C"])}</b>，较同题 Qwen baseline 低 <b>{fmt(-deltas["image"])}</b> 点；约半数双候选决策进入回退，因此不能把全部结果归于 Intern 有效选择。','teal')}
      {text_card('物体语义设置的路径代价',f'全量 2044 题平均路径 <b>{fmt(metrics["objects"]["path_mean"])} m</b>，中位数 <b>{fmt(long["median"])} m</b>；{long["over500"]} 题超过 500 m。它的 C 为 {fmt(metrics["objects"]["C"])}，E_path 仅 {fmt(metrics["objects"]["E_path"])}。','amber')}
      {text_card('直接动作的指标陷阱',f'direct_actions 已完成 {metrics["direct"]["n"]} 题，{direct_zero["zero_path"]} 题路径为 0；{direct_under_ref} 题走得比参考路径短。E_path 的路径比在这些题上会饱和到 1，不能把较高的 E_path 当作导航优势。','red')}
      {text_card('Oracle 服务污染',f'JEV oracle 8GPU 有 <b>{oracle_402:,}</b> 次 HTTP 402 回退，涉及 <b>{oracle_402_eps:,}/2044</b> 题。当前 oracle 和 fair 的差别混有服务故障影响。','blue')}
    </div>'''
    io_audit = '''<div class="diagnosis"><h3>输入 / 输出审计：四种配置实际传了什么</h3>
<p>四种配置都把 <code>question</code>、题型、当前步数、最大步数、累计路径长度和候选快照放进同一个结构化状态；决策输出先必须包含 <code>answers.stop</code>，再按动作模式验证 <code>mode + target</code> 或 <code>action</code>。未知选项、缺字段、低置信度和模型异常会回退到基线动作。四种配置的最终答案仍由 <code>answer_backend: qwen_vl</code> 生成，Intern-Decision 的结构化输出并不直接承担答案文字准确率。</p>
<div class="tablewrap"><table><thead><tr><th>配置</th><th>决策输入</th><th>输出空间</th><th>已验证的缺口 / 风险</th></tr></thead><tbody>
<tr><td><b>decision_image</b></td><td>当前 RGB 文件 + GOE/FBE 候选 + 问题/历史</td><td>stop → mode(goe/fbe) → target</td><td>不提供上游语义摘要；当前候选同时列出两种模式，但 target 只允许已选 mode，造成跨模式选择即 <code>invalid_target</code>。日志不保存原始 target。</td></tr>
<tr><td><b>vlm_state</b></td><td>上游 Prismatic/TSDF 的 LSV、GSV、SV、可见区域/置信度 + 候选 + 历史</td><td>stop → mode → target</td><td>没有原始 RGB 和语义对象，无法纠正上游感知错误；上游摘要字段在异常步可能为空，但没有字段完整性计数。</td></tr>
<tr><td><b>decision_objects</b></td><td>当前语义传感器可见对象的 id、类别、中心/相对中心、尺寸 + 候选 + 历史</td><td>stop → mode → target</td><td>只是一帧当前视野对象，不是全场景图；不含 RGB、目标元数据或参考答案。语义 id 映射依赖 index/id 两套规则，需增加可见对象数量和类别覆盖审计。</td></tr>
<tr><td><b>direct_actions</b></td><td>当前 RGB + 问题/历史；候选为空</td><td>stop → move_forward / turn_left / turn_right</td><td>动作输出可执行且有白名单；碰撞后下一步强制右转。路径只累计成功前进，转向/停止为 0 m，导致 NPL/E_path 偏乐观。</td></tr>
</tbody></table></div>
<p><b>当前最硬的证据：</b>planner 三种设置的目标校验错误只在 GOE/FBE 同时存在时出现；decision_image 回退率最高，说明问题首先在 mode-target 接口一致性，而不是单纯输入模态差异。</p></div>'''
    next_steps = '<div class="diagnosis"><h3>下一步改进计划：先修接口，再做公平效率实验</h3>'
    next_steps += '<ol>'
    next_steps += '<li><b>P0：修复 planner 的 mode-target 接口。</b>把 target 题目改为只展示已选 mode 的候选，或拆成两次调用；同时记录 <code>raw_response</code> 的受控摘要、候选 ID、选中 mode、选中 target 和校验失败原因。修复后先做固定 100 题回归，目标是把 <code>invalid_target</code> 降到 0，并比较修复前后同题 C、d_T 和路径。</li>'
    next_steps += '<li><b>P0：建立输入完整性审计。</b>每个决策步记录 question/type、history、候选数、对象数、图像可读性、关键 perception 字段是否存在、schema 版本和输入哈希；对 decision_objects 统计语义 id 映射成功率、可见对象数分布和类别覆盖。当前数据能证明“有输入且能运行”，不能证明每一步输入都包含了足够的任务相关信息。</li>'
    next_steps += '<li><b>P1：补齐输出和答案链路审计。</b>记录 stop/mode/target/action 的原始结构化字段、概率、置信度、校验结果、执行动作和 fallback；记录停止帧文件、Qwen answer 状态以及 EAC 评分输入。当前 EAC 仍由 Qwen 负责，因而不能把四种配置的准确率解释成 Intern 的答案能力。</li>'
    next_steps += '<li><b>P1：加入总墙钟效率。</b>现有 JSONL 只覆盖 Intern 调用延迟和 token；下一轮在主循环记录 TSDF/VLM、候选生成、Habitat shortest-path、Qwen answer/EAC 和总 episode 时间，并报告每题延迟 P50/P95、GPU 峰值显存、token、回退比例、成功答案每题成本。只有这样才能判断“更准是否值得更慢”。</li>'
    next_steps += '<li><b>P1：重定义 direct_actions 的导航效率对照。</b>保留物理位移路径，同时单独报告转向次数、碰撞率、有效前进率、停止距目标和达到目标阈值的比例；不要用 p=0 带来的 NPL=1 直接和 planner 的 E_path 排名。</li>'
    next_steps += '<li><b>P2：控制 decision_objects 的长路径。</b>对 GOE 连续重复、候选距离、停止概率和步数上限做分层分析；增加“已观察对象/目标相关对象”覆盖，给 GOE 设置无进展预算和回退到 FBE 的规则。若仍显著低于 RGB/state，应再做 RGB+objects 融合消融，而不是只增加语义对象字段。</li>'
    next_steps += '<li><b>P2：补论文 ACE/WCE。</b>在终止帧上保存与论文一致的置信度 <code>ce_i</code> 及其评估模型版本，重新计算 ACE/WCE；Intern 的 stop_probability 只能作为决策置信度，不能替代论文的图像证据置信度。</li>'
    next_steps += '</ol></div>'
    doc = render_html(locals())
    OUT.write_text(doc, encoding='utf-8')
    print(json.dumps({'html':str(OUT),'bytes':OUT.stat().st_size,'time':now,'counts':{k:len(v) for k,v in rows.items()},'common':len(shared),
                      'invalid':invalid,'long':long,'direct_zero':direct_zero,'oracle_402':oracle_402,'oracle_402_eps':oracle_402_eps,
                      'examples':[(k,e['q'] if e else None) for k,e in examples+extras]},ensure_ascii=False,indent=2))


def render_html(c):
    html_doc = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EXPRESS-Bench 扩展实验分析</title>
<style>
:root{--ink:#17243c;--muted:#61718c;--line:#dbe4ef;--bg:#f4f7fb;--card:#fff;--blue:#315db8;--teal:#087f70;--amber:#ac6717;--red:#b74343}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 system-ui,-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}header{background:linear-gradient(125deg,#14243d,#213e69);color:#fff;padding:48px max(28px,calc((100vw - 1260px)/2)) 40px}header h1{font-size:clamp(32px,4.5vw,54px);line-height:1.15;margin:0 0 14px;letter-spacing:-.025em}header p{max-width:900px;margin:0;color:#d6e3f5}header .stamp{display:inline-block;margin-top:20px;font-size:13px;color:#d0e7ff;border:1px solid #53729e;padding:4px 10px;border-radius:999px}nav{position:sticky;top:0;z-index:20;background:#fff;border-bottom:1px solid var(--line);overflow-x:auto;white-space:nowrap;padding:10px max(24px,calc((100vw - 1260px)/2))}nav a{display:inline-block;color:#385477;text-decoration:none;padding:7px 11px;border-radius:8px;font-weight:650;font-size:14px}nav a:hover{background:#eaf1fb;color:#1b438c}main{max-width:1260px;margin:auto;padding:30px 24px 80px}section{scroll-margin-top:78px;margin:0 0 54px}h2{font-size:29px;line-height:1.2;margin:0 0 11px}h3{font-size:19px;margin:0 0 8px}h4{font-size:16px;margin:0 0 10px}p{margin:8px 0 14px}small,.muted,.source{color:var(--muted)}.sub{color:var(--muted);max-width:950px}.eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--blue);font-weight:800;margin:0 0 9px}.statusgrid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:20px 0}.statuscard,.setting,.metricbox,.callout,.diagnosis,.case{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:0 4px 18px rgba(25,47,80,.04)}.statuscard{padding:19px}.statuscard strong{display:block;font-size:14px;color:#385477;min-height:44px}.statuscard b{display:block;font-size:29px;margin:7px 0}.statuscard small{display:block;margin-top:8px}.meter{height:9px;border-radius:20px;background:#e4ebf4;overflow:hidden}.meter i{display:block;height:100%;background:linear-gradient(90deg,#4a9fca,#126f9a)}.insights{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:22px 0}.callout{padding:20px;border-left:5px solid var(--blue)}.callout h3{margin-bottom:6px}.callout p{margin:0}.callout.teal{border-left-color:var(--teal)}.callout.amber{border-left-color:var(--amber)}.callout.red{border-left-color:var(--red)}.tablewrap{overflow:auto;background:#fff;border:1px solid var(--line);border-radius:15px;margin:16px 0}table{border-collapse:collapse;min-width:900px;width:100%;font-variant-numeric:tabular-nums}th,td{padding:11px 13px;border-bottom:1px solid #e8edf4;text-align:right;vertical-align:top}th{background:#e9f0f9;color:#344b70;font-size:13px;position:sticky;top:0}td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:0}tbody tr:hover{background:#f8fbff}td small{display:block;font-size:12px}.metricgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.metricbox{padding:20px}.metricbox .formula{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:#f0f5fb;padding:8px 11px;border-radius:7px;display:block;overflow:auto;margin:10px 0;color:#193f72}.metricbox p{margin:6px 0}.settinggrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.setting{padding:19px;display:flex;flex-direction:column;justify-content:space-between}.setting .note{font-size:13px;color:#705127;background:#fff7e8;padding:9px 11px;border-radius:8px;margin:5px 0 0}.diagnosis{padding:22px;margin:18px 0}.diagnosis h3{color:#254f84}.diagnosis p:last-child{margin-bottom:0}.tag{display:inline-block;color:#23496a;background:#e8f2fa;border-radius:999px;padding:2px 9px;font-size:12px;font-weight:700}.case{margin:13px 0;overflow:hidden}.case summary{list-style:none;cursor:pointer;padding:17px 20px;display:flex;justify-content:space-between;gap:12px;align-items:center}.case summary::-webkit-details-marker{display:none}.case summary:after{content:'＋';color:#47719e;font-size:21px}.case[open] summary:after{content:'−'}.case summary span{font-size:18px;font-weight:750}.case summary small{text-align:right}.casebody{border-top:1px solid var(--line);padding:20px}.question{font-size:18px;font-weight:700}.answers{display:grid;grid-template-columns:1fr 1fr;gap:12px}.answers>div{background:#f4f8fd;border:1px solid #e2ebf7;border-radius:10px;padding:10px 13px}.answers p{margin:3px 0}.casemeta{display:flex;gap:8px;flex-wrap:wrap;margin:15px 0}.casemeta span{background:#eaf1f8;border-radius:99px;padding:3px 9px;color:#375574;font-size:13px}.images{display:grid;grid-template-columns:1fr 1fr;gap:14px}.images figure{margin:0;background:#eef3f8;border-radius:12px;overflow:hidden}.images figcaption{font-size:13px;font-weight:700;color:#425a79;padding:8px 11px}.images img{display:block;width:100%;height:320px;object-fit:contain;background:#1f2630}.pathbox{margin:16px 0;background:#f6f9fd;border-radius:12px;padding:15px}.pathplot{display:block;width:100%;max-width:750px;height:auto;margin:auto}.source{font-size:12px;overflow-wrap:anywhere}.methodnote{background:#edf5fa;border-left:4px solid #4785a8;padding:13px 17px;border-radius:8px;margin:14px 0}.warning{background:#fff7ec;border-left:4px solid #c07b29;padding:13px 17px;border-radius:8px;margin:14px 0}.foot{font-size:13px;color:#68788e;border-top:1px solid var(--line);padding-top:20px}a{color:#225baa}button{font:inherit;border:1px solid #b8cae2;background:#fff;color:#234b7a;border-radius:8px;padding:7px 11px;cursor:pointer}button:hover{background:#ecf4ff}.toolbar{display:flex;gap:8px;flex-wrap:wrap;margin:13px 0}@media(max-width:900px){.statusgrid,.insights,.metricgrid,.settinggrid{grid-template-columns:1fr 1fr}.images img{height:260px}}@media(max-width:650px){header{padding:35px 22px}main{padding:24px 14px}.statusgrid,.insights,.metricgrid,.settinggrid,.answers,.images{grid-template-columns:1fr}.case summary{display:block}.case summary small{display:block;text-align:left}.images img{height:260px}}@media print{nav,.toolbar{display:none}body{background:#fff}.case:not([open]) .casebody{display:block}.case summary:after{display:none}section{break-inside:avoid}.case{break-inside:avoid}}
</style></head><body>
<header><h1>EXPRESS-Bench<br>实验结果与异常诊断</h1><p>逐题重算论文指标，审计正在运行的设置，用真实画面和保存的逐步位置解释差异。所有数据和图片都内嵌在此文件中。</p><span class="stamp">数据快照：__TIME__ · 2044 题</span></header>
<nav><a href="#overview">总览</a><a href="#metrics">指标含义</a><a href="#settings">设置说明</a><a href="#compare">对比</a><a href="#efficiency">效率</a><a href="#diagnose">异常诊断</a><a href="#examples">真实案例</a><a href="#sources">口径与来源</a></nav>
<main>
<section id="overview"><p class="eyebrow">01 / 当前状态</p><h2>先看结论，再看证据</h2><p class="sub">完成度来自逐题 result.pkl；运行状态同时核对 progress.json 与进程。运行中均值只覆盖已完成题，不能视为最终成绩。</p><div class="statusgrid">__STATUS_CARDS__</div>__OVERALL__</section>
<section id="metrics"><p class="eyebrow">02 / 指标</p><h2>每个数字到底在衡量什么</h2><p class="sub">每题评分包含正确性 σ（1–5）和视觉依据 δ（0、0.5、1）。l 是数据集参考路径长度，p 是本次运行累计路径长度，d_T 是终止位置到目标的测地距离。</p>
<div class="metricgrid">
<div class="metricbox"><h3>严格准确率 ↑</h3><span class="formula">count(σ = 5) / 已完成题数 × 100%</span><p>在本地 Qwen EAC 评分器中拿到满分的题目比例。它是“满分率”，不等于答案文字完全相同，也不等于人工准确率。</p></div>
<div class="metricbox"><h3>C*：不要求视觉依据的答案分 ↑</h3><span class="formula">mean(σ / 5) × 100%</span><p>允许 1–5 的部分分，因此通常高于严格准确率。不能单靠它判断是否真的看见了目标。</p></div>
<div class="metricbox"><h3>C：探索与答案一致性 ↑</h3><span class="formula">mean(σ × δ / 5) × 100%</span><p>同样的正确答案若终止图像没有相关证据，δ=0 会让该题 C=0。δ=0.5 表示图像相关但描述有误。C 和 C* 的差距反映视觉依据扣分。</p></div>
<div class="metricbox"><h3>E_path：答案分乘路径效率 ↑</h3><span class="formula">mean[(σ × δ / 5) × l / max(p,l)] × 100%</span><p>长路径会压低得分；当 p≤l 时路径因子恒为 1。它奖励短路径，但在几乎没有移动的直接动作设置中可能显得过高。</p></div>
<div class="metricbox"><h3>d_T：终点距目标 ↓</h3><span class="formula">mean(有限的 goal_dis)，单位 m</span><p>越低说明终止位置越接近参考目标。代码对无可用最短路的 ∞ 值不计入平均，因此表中同时标出有效题数；它不是到达成功率。</p></div>
<div class="metricbox"><h3>NPL：仅看路径比 ↑</h3><span class="formula">mean[l / max(p,l)]</span><p>取值 0–1，越高表示累计路径相对参考路径越短；不考虑答案和视觉依据。p=0、l&gt;0 时 NPL=1，因此不能单独表征有效探索。</p></div>
</div><div class="methodnote"><b>论文 Table 7 还给出 ACE 与 WCE。</b> ACE 是终止图像的 VLM 平均置信度，WCE 再乘路径比。当前 result.pkl/日志未保存论文所需的图像置信度 ceᵢ；Intern 的停止/目标概率是另一种量，不能替代。论文 Fine-EQA 参考值为 NPL 0.34、ACE 0.59、WCE 0.22。</div></section>
<section id="settings"><p class="eyebrow">03 / 实验条件</p><h2>各设置改变了哪一步</h2><p class="sub">所有本地设置使用同一批 EXPRESS 问题；不同之处主要是决策所见证据与动作空间。Intern 设置仍由 Qwen 负责最终回答和 EAC 打分。</p><div class="settinggrid">__SETTING_CARDS__</div></section>
<section id="compare"><p class="eyebrow">04 / 对比</p><h2>完整运行与历史小样本分开读</h2><h3>全量 2044 题</h3>__FULL_TABLE__<p class="warning"><b>可比性：</b>论文 Fine-EQA 使用不同的问答及评分 VLM；本地 Qwen baseline 是模型替换后的复现。JEV oracle 和 Intern decision_objects 使用特权语义输入。oracle 8GPU 还有大量 HTTP 402 回退。</p><h3>历史小样本（仅用于流程参考）</h3>__PARTIAL_TABLE__<p>单卡 JEV 的 42/38 题是历史小样本，不参与全量排名；四个 Intern 配置均已完成 2044 题，下面的共同题切片因此是全量配对比较。</p><h3>共同完成题的公平切片：前 __COMMON_N__ 题</h3>__COMMON_TABLE__<p class="methodnote">同一题切片上，图像设置 C 比 Qwen baseline 低 __IMAGE_GAP__ 点；状态、直接动作、物体语义设置分别低 __STATE_GAP__、__DIRECT_GAP__、__OBJECTS_GAP__ 点。路径统计仍受动作空间和路径记录方式影响。</p><h3>同一切片按题型的 C</h3>__TYPE_TABLE__</section>
<section id="efficiency"><p class="eyebrow">05 / 效率</p><h2>效率、回退与动作成本</h2><p class="sub">延迟和 token 来自每次 Intern-Decision 调用的 JSONL trace；路径与步数来自逐题 result.pkl。它们衡量系统开销，不是论文 E_path 的替代品。</p>__EFFICIENCY_TABLE__<div class="methodnote"><b>读法：</b>decision_image/direct_actions 的单次推理延迟约为数秒级，vlm_state/decision_objects 为数百毫秒级；但 planner 设置还要承担 TSDF/VLM/导航计算，单看 Intern 延迟不能代表总墙钟时间。回退率高时，调用仍付出了模型成本，却由基线动作执行。</div></section>
<section id="diagnose"><p class="eyebrow">06 / 异常诊断</p><h2>把异常追到可观察的原因</h2>
__IO_AUDIT__
<div class="diagnosis"><h3>1. 为什么 d_T 的有效题数少于结果数</h3><p>每题结束时，程序调用 Habitat <code>pathfinder.find_path(终点, goal_position)</code>，随后保存 <code>path.geodesic_distance</code>；没有找到路径时该值为 ∞。<code>evaluation.py</code> 计算 d_T 时排除 ∞，但该题仍保留在 C、C* 等统计中。不同设置的 ∞ 题目仅部分重叠，说明终止位置不同是重要因素，不能把缺失全部归为数据集目标错误。</p>__MISSING_TABLE__<p>例如题 #0：decision_image 的目标距离为 ∞，而本地 baseline 为 6.52 m、JEV fair 为 0.90 m。仅凭保存的结果无法进一步区分终点所在导航连通分量、楼层或目标点投影哪一个导致寻路失败。</p></div>
<div class="diagnosis"><h3>2. <code>invalid_target</code> 的确切触发条件</h3><p>Intern 路由器先让模型选 GOE/FBE 模式，再要求目标 ID 属于<b>所选模式</b>的当前候选集；目标缺失、类型不符或 ID 不在该集合都会记录 <code>invalid_target</code> 并执行基线路由。候选列表在模型请求中同时包含 GOE 和 FBE，而目标校验只允许已选模式，形成潜在的不一致入口。</p>__INVALID_TABLE__<p>实际日志中的 invalid_target 全部发生在两类候选同时存在时；仅有 FBE 的步数为 0 次。这与跨模式选择不一致相符，但日志没有保存模型原始 target 字符串，无法判定每次到底是跨模式、空值还是无效格式。回退步使用基线动作，因此这些运行的成绩含有基线贡献。</p></div>
<div class="diagnosis"><h3>3. <code>decision_objects</code> 为什么走得很长</h3><p>全量路径均值 <b>__OBJ_MEAN__ m</b>、中位数 <b>__OBJ_MEDIAN__ m</b>、P90 <b>__OBJ_P90__ m</b>、P95 <b>__OBJ_P95__ m</b>；<b>__OBJ_OVER200__</b> 题超过 200 m，<b>__OBJ_OVER500__</b> 题超过 500 m。决策日志中 GOE 占 <b>__OBJ_GOE_PCT__%</b>，许多超长题反复执行 GOE 直到场景步数上限。题 #1277 的 102 步全部为 GOE，累计 <b>2044.53 m</b>；题 #4 的 60 步也全部为 GOE，累计 <b>796.85 m</b>，却回答“artwork is not visible”。</p><p>这里的 p 是规划点之间的测地距离累计，不是页面路径图折线的直线长度。频繁选择远处候选和迟迟不停止会推高 p，从而压低 NPL/E_path；现有日志不能证明某一次具体 GOE 选择为什么未停止。</p></div>
<div class="diagnosis"><h3>4. <code>direct_actions</code> 的零路径从哪里来</h3><p>已完成题中 <b>__ZERO_N__</b> 题 p=0：<b>__ZERO_STOP__</b> 题第一步就停止，<b>__ZERO_TURNSTOP__</b> 题只原地转向后停止，<b>__ZERO_TURNLIMIT__</b> 题只原地转向直到步数上限；这些题都未执行 move_forward。不是碰撞引起。路径累计函数只把成功前进造成的位移计入 p，转向和停止计 0。</p><p>已有 <b>__DIRECT_UNDERREF__ / __DIRECT_N__</b> 题的 p 小于参考路径 l，因此路径因子取满 1；直接动作 E_path 的高值不能独立说明导航有效，必须连同 d_T 和终止图像看。题 #1232 是第一步停止、p=0 的真实例子。</p></div>
<div class="diagnosis"><h3>5. JEV oracle 的服务回退</h3><p>oracle 8GPU 日志记录 <b>__ORACLE_402__</b> 次 HTTP 402，影响 <b>__ORACLE_402_EPS__ / 2044</b> 题；这些步由回退策略接管。JEV fair 也有 <b>__FAIR_INVALID__ / __FAIR_TRACE_N__</b> 次 invalid_target。当前 oracle 的低分混合了语义输入效果与服务失败，不能据此对语义 oracle 作上界结论。</p></div>
</section>
<section id="next"><p class="eyebrow">07 / 下一步</p><h2>改进方向</h2><p class="sub">下面区分了已有结果能直接支持的诊断，以及需要下一轮实验才能验证的假设。</p>__NEXT_STEPS__</section>
<section id="examples"><p class="eyebrow">08 / 真实样本</p><h2>同一道题在每种设置中的画面、路径与回答</h2><p>主案例均为题 #4：“What is the color scheme of the artwork displayed in the living room area?” 标准答案为 “The artwork displayed features a vibrant array of colors.” 相同问题便于直接比较终止图像与回答。每张卡片包括起始/终止画面、保存的逐步位置、标准答案、实际答案和原始文件路径。</p><div class="toolbar"><button id="openAll" type="button">展开全部案例</button><button id="closeAll" type="button">收起全部案例</button></div>__EXAMPLES__<h3>异常案例补充</h3>__EXTRAS__</section>
<section id="sources"><p class="eyebrow">09 / 方法与来源</p><h2>如何复查</h2><p>指标按仓库 <code>evaluation.py</code> 与逐题 <code>result.pkl</code> 重算；NPL 按论文补充材料公式计算。路由异常来自 <code>intern_decisions.jsonl</code> / <code>jev_decisions.jsonl</code>；病例图像直接取各题目录下的 PNG。动态运行可能在本报告生成后继续增加题目，所有数值都只代表页首时间的快照。</p><p>论文：<a href="https://arxiv.org/pdf/2503.11117">Beyond the Destination: A Novel Benchmark for Exploration-Aware Embodied Question Answering</a>。核心依据：<code>evaluation.py</code>、<code>main.py</code>、<code>InternDecision_scripts/decision_router.py</code>、<code>InternDecision_scripts/action_executor.py</code>。本 HTML 不依赖网络或旁边文件；论文链接只是供联网时复查。</p><p class="foot">轨迹图是 X–Z 俯视投影的逐步保存位置；点间折线不代表 Habitat 实际导航网格路径。它用于看方向、回访和是否移动；指标 p 使用结果文件里的累计路径字段。</p></section>
</main><script>document.getElementById('openAll').onclick=()=>document.querySelectorAll('.case').forEach(x=>x.open=true);document.getElementById('closeAll').onclick=()=>document.querySelectorAll('.case').forEach(x=>x.open=false);</script></body></html>'''
    replace = {
      '__TIME__':esc(c['now']),'__STATUS_CARDS__':c['status_cards'],'__OVERALL__':c['overall'],
      '__SETTING_CARDS__':c['setting_cards'],'__FULL_TABLE__':c['full_table'],'__PARTIAL_TABLE__':c['partial_table'],
      '__COMMON_TABLE__':c['common_table'],'__TYPE_TABLE__':c['type_table'],'__COMMON_N__':str(len(c['shared'])),
      '__IMAGE_GAP__':fmt(-c['deltas']['image']),'__STATE_GAP__':fmt(-c['deltas']['state']),
      '__DIRECT_GAP__':fmt(-c['deltas']['direct']),'__OBJECTS_GAP__':fmt(-c['deltas']['objects']),
      '__MISSING_TABLE__':c['missing_table'],'__INVALID_TABLE__':c['invalid_table'],'__EFFICIENCY_TABLE__':c['efficiency_table'],'__IO_AUDIT__':c['io_audit'],'__NEXT_STEPS__':c['next_steps'],
      '__OBJ_MEAN__':fmt(c['metrics']['objects']['path_mean']),'__OBJ_MEDIAN__':fmt(c['long']['median']),
      '__OBJ_P90__':fmt(c['long']['p90']),'__OBJ_P95__':fmt(c['long']['p95']),
      '__OBJ_OVER200__':str(c['long']['over200']),'__OBJ_OVER500__':str(c['long']['over500']),
      '__OBJ_GOE_PCT__':fmt(pct(c['action_counts']['objects']['goe'],sum(c['action_counts']['objects'].values()))),
      '__ZERO_N__':str(c['direct_zero']['zero_path']),'__ZERO_STOP__':str(c['direct_zero']['immediate_stop']),
      '__ZERO_TURNSTOP__':str(c['direct_zero']['turns_then_stop']),'__ZERO_TURNLIMIT__':str(c['direct_zero']['turns_until_limit']),
      '__DIRECT_UNDERREF__':str(c['direct_under_ref']),'__DIRECT_N__':str(c['metrics']['direct']['n']),
      '__ORACLE_402__':f"{c['oracle_402']:,}",'__ORACLE_402_EPS__':f"{c['oracle_402_eps']:,}",
      '__FAIR_INVALID__':f"{c['fair_invalid']:,}",'__FAIR_TRACE_N__':f"{c['fair_trace_n']:,}",
      '__EXAMPLES__':c['examples_html'],'__EXTRAS__':c['extras_html'],
    }
    for token,value in replace.items(): html_doc=html_doc.replace(token,value)
    return html_doc


if __name__ == '__main__':
    build_report()
