#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/airline
r=$1
start=$(date +%s)
printf '%s\n' "$(date -Is)" > "$r/started.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$r/device.txt"
/root/autodl-tmp/env/bin/python --version >> "$r/device.txt" 2>&1
cp /etc/os-release "$r/runtime-os.txt"
printf '%s\n' 'runtime=Docker' >> "$r/device.txt"
set +e
timeout -s INT -k 20s 700s /root/autodl-tmp/env/bin/python -u scripts/p1_behavior_policy_check.py --run "$r"
rc=$?
set -e
/root/autodl-tmp/env/bin/python - "$r" "$rc" "$start" <<'PY'
from pathlib import Path
import sys,json,time
p=Path(sys.argv[1]); cfg=json.loads((p/'resolved_config.json').read_text()) if (p/'resolved_config.json').exists() else {}
rows=[]
for f in sorted((p/'raw').glob('*.json')):
 r=json.loads(f.read_text()); e=r['teacher_raw_tool_turns']; m=[x for x in r['raw_messages'] if x['role']=='assistant']; 
 rows.append(dict(task=r['task_id'],reward=r['reward'],error=bool(r['error']),turns=r['num_turns'],tool_calls=r['num_tool_calls'],raw_mixed=sum(bool(x['tool_calls'] and x['content'].strip()) for x in e),raw_parallel=sum(len(x['tool_calls'])>1 for x in e),execution_mixed=sum(bool(x.get('tool_calls') and str(x.get('content') or '').strip()) for x in m),execution_parallel=sum(len(x.get('tool_calls') or [])>1 for x in m),contaminated=r['was_contaminated_from_turn'] is not None))
secs=int(time.time())-int(sys.argv[3]); result=dict(exit=int(sys.argv[2]), rows=rows, target=4, elapsed_s=secs,estimated_compute_cny=round(secs*16.72/3600,2),actual_billed_cny=None)
(p/'validation-summary.json').write_text(json.dumps(result,indent=2)+'\n')
for row in rows: print('POLICY_CASE',row,flush=True)
print('POLICY_FINAL',len(rows),'/',4,'official',sum(r['reward']==1 for r in rows),'exit',sys.argv[2],'seconds',secs,'estimate',result['estimated_compute_cny'],flush=True)
PY
sync -f "$r"
sleep 12
/usr/bin/shutdown
