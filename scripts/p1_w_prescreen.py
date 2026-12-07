import collections
import hashlib
import json
import re
import shutil
from fnmatch import fnmatch
from pathlib import Path

root = Path('/root/autodl-tmp/airline')
config_path = root / 'configs/p1/w-screening.json'
config = json.loads(config_path.read_text())
train_path = root / config['train_ids_path']
out = root / config['output']

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def normalize(messages):
    items = []
    for m in messages or []:
        item = {
            'role': m.get('role'),
            'content': re.sub(r'\s+', ' ', str(m.get('content') or '')).strip(),
        }
        if m.get('tool_calls'):
            item['tool_calls'] = [
                {
                    'name': (tc.get('function') or {}).get('name'),
                    'arguments': (tc.get('function') or {}).get('arguments'),
                }
                for tc in m['tool_calls']
            ]
        items.append(item)
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def diagnostics(messages):
    mixed = parallel = unprocessed = tool_error = 0
    for m in messages or []:
        if m.get('role') != 'assistant':
            continue
        calls = m.get('tool_calls') or []
        content = str(m.get('content') or '').strip()
        if calls and content:
            mixed += 1
        if len(calls) > 1:
            parallel += 1
        if '<tool_call>' in content:
            unprocessed += 1
    for m in messages or []:
        if m.get('role') == 'tool' and str(m.get('content') or '').startswith(('Error:', 'Unknown action')):
            tool_error += 1
    return {
        'mixed_text_and_tool_turns': mixed,
        'parallel_tool_turns': parallel,
        'unprocessed_tool_text_turns': unprocessed,
        'tool_reported_errors': tool_error,
    }


assert sha(root / config['plan_path']) == config['plan_sha256']
train_ids = set(json.loads(train_path.read_text()))
assert sha(train_path) == config['train_sha256']

records = []
if config['source_type'] == 'upstream_sft_collect':
    source_dir = root / config['source_dir']
    assert sha(source_dir / 'collect_config.yaml') == config['source_config_sha256']
    assert sha(source_dir / 'summary.json') == config['source_summary_sha256']
    for path in sorted(source_dir.glob(config['source_glob'])):
        if fnmatch(path.name, config['source_exclude']):
            continue
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            messages = raw.get('messages') or []
            records.append({
                'id': f"task_{raw['task_id']:04d}-sample-{raw['sample_idx']:02d}",
                'task_id': raw['task_id'],
                'sample_idx': raw['sample_idx'],
                'temperature': raw['temperature'],
                'source_file': str(path.relative_to(root)),
                'source_line': line_no,
                'source_sha256': hashlib.sha256(line.encode()).hexdigest(),
                'success': bool(raw.get('success')),
                'reward': raw.get('reward'),
                'was_contaminated_from_turn': raw.get('was_contaminated_from_turn', None),
                'messages': messages,
            })
elif config['source_type'] == 'behavior_raw':
    source_dir = root / config['source_run'] / 'raw'
    for path in sorted(source_dir.glob('*.json')):
        raw = json.loads(path.read_text())
        records.append({
            'id': path.stem,
            'task_id': raw['task_id'],
            'sample_idx': raw['repeat'],
            'temperature': raw['temperature'],
            'source_file': str(path.relative_to(root)),
            'source_line': None,
            'source_sha256': sha(path),
            'success': bool(raw.get('success')),
            'reward': raw.get('reward'),
            'was_contaminated_from_turn': raw.get('was_contaminated_from_turn'),
            'messages': raw.get('raw_messages') or [],
        })
else:
    raise SystemExit(f"Unsupported source_type: {config['source_type']}")

eligible = []
for row in records:
    reasons = []
    if config['eligibility'].get('task_in_train') and row['task_id'] not in train_ids:
        reasons.append('task_not_in_train')
    if config['eligibility'].get('success') and not row['success']:
        reasons.append('not_success')
    if config['eligibility'].get('official_reward') is not None and row['reward'] != config['eligibility']['official_reward']:
        reasons.append('reward_not_1')
    expected = config['eligibility'].get('was_contaminated_from_turn', 'absent')
    if expected is None and row['was_contaminated_from_turn'] is not None:
        reasons.append('contaminated')
    if not row['messages']:
        reasons.append('empty_messages')
    row['eligible'] = not reasons
    row['exclusion_reasons'] = reasons
    row['normalized_sha256'] = normalize(row['messages'])
    row['diagnostics'] = diagnostics(row['messages'])
    if row['eligible']:
        eligible.append(row)

eligible_before_dedupe = len(eligible)

# Exact normalized-message de-duplication, keeping the first in sorted order.
seen = {}
unique = []
for row in sorted(eligible, key=lambda r: (r['task_id'], r['temperature'], r['sample_idx'])):
    if row['normalized_sha256'] in seen:
        row['duplicate_of'] = seen[row['normalized_sha256']]
        row['eligible'] = False
        row['exclusion_reasons'].append('duplicate')
        continue
    seen[row['normalized_sha256']] = row['id']
    row['duplicate_of'] = None
    unique.append(row)

by_task = collections.defaultdict(list)
for row in unique:
    by_task[row['task_id']].append(row)

selected = []
per_task = {}
for task in sorted(by_task):
    groups = collections.defaultdict(list)
    for row in by_task[task]:
        groups[row['temperature']].append(row)
    for temp in groups:
        groups[temp].sort(key=lambda r: r['sample_idx'])
    order = sorted(groups)
    chosen = []
    while len(chosen) < config['max_retained_per_task']:
        progressed = False
        for temp in order:
            if groups[temp] and len(chosen) < config['max_retained_per_task']:
                chosen.append(groups[temp].pop(0))
                progressed = True
        if not progressed:
            break
    ids = {r['id'] for r in chosen}
    for row in by_task[task]:
        row['retained'] = row['id'] in ids
        if row['retained']:
            selected.append(row)
    per_task[str(task)] = {
        'eligible_unique': len(by_task[task]),
        'retained': len(chosen),
        'retained_ids': [r['id'] for r in chosen],
        'temperatures': sorted({r['temperature'] for r in chosen}),
    }

if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
(out / 'plan.md').write_text((root / config['plan_path']).read_text())
(out / 'resolved_config.json').write_text(json.dumps({
    **config,
    'source_verified': True,
    'source_records': len(records),
    'train_task_count': len(train_ids),
}, indent=2, ensure_ascii=False) + '\n')

selected.sort(key=lambda r: (r['task_id'], r['temperature'], r['sample_idx']))
source_label = config.get('source_dir') or config.get('source_run')
summary = {
    'source_type': config['source_type'],
    'source_dir': source_label,
    'source_records': len(records),
    'train_task_count': len(train_ids),
    'eligible': eligible_before_dedupe,
    'eligible_unique': len(unique),
    'duplicates_removed': sum(1 for r in records if 'duplicate' in r['exclusion_reasons']),
    'retained': len(selected),
    'tasks_with_eligible': len(by_task),
    'tasks_covered': len([t for t in per_task if per_task[t]['retained']]),
    'per_task': per_task,
    'diagnostics_on_eligible': {
        'mixed_text_and_tool_turns': sum(r['diagnostics']['mixed_text_and_tool_turns'] for r in unique),
        'parallel_tool_turns': sum(r['diagnostics']['parallel_tool_turns'] for r in unique),
        'tool_reported_errors': sum(r['diagnostics']['tool_reported_errors'] for r in unique),
    },
    'rule': config['eligibility'],
}
(out / 'screening-summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')

details = sorted(records, key=lambda r: (r['task_id'], r['temperature'], r['sample_idx']))
(out / 'screening-details.json').write_text(json.dumps(details, indent=2, ensure_ascii=False) + '\n')

with (out / 'selected.jsonl').open('w') as stream:
    for row in selected:
        stream.write(json.dumps({
            'id': row['id'],
            'task_id': row['task_id'],
            'sample_idx': row['sample_idx'],
            'temperature': row['temperature'],
            'source_file': row['source_file'],
            'source_sha256': row['source_sha256'],
            'was_contaminated_from_turn': row['was_contaminated_from_turn'],
            'messages': row['messages'],
        }, ensure_ascii=False) + '\n')

log = [
    f"source={config['source_type']}:{source_label}",
    f"rule=task in 32 train, success, reward==1, was_contaminated_from_turn is null",
    f"records={len(records)} eligible={eligible_before_dedupe} unique={len(unique)} retained={len(selected)}",
    f"duplicates_removed={summary['duplicates_removed']} tasks={summary['tasks_covered']}",
    "per_task=" + json.dumps(per_task, ensure_ascii=False),
]
(out / 'run.log').write_text('\n'.join(log) + '\n')
(root / 'runs/p1/w-sft-input-screening.log').write_text('\n'.join(log) + '\n')

with (out / 'sha256sums.txt').open('w') as stream:
    for p in sorted(out.iterdir()):
        if p.name != 'sha256sums.txt' and p.is_file():
            stream.write(f'{sha(p)}  {p.name}\n')

print('\n'.join(log))
