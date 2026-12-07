import argparse
import contextvars
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

root = Path(__file__).resolve().parents[1]
grpo = root / 'vendor/agentic-grpo-longhorizon'
source = grpo / 'tau-bench/tau_bench/envs/airline/tasks_test.py'
sys.path[:0] = [str(grpo / 'agentic-grpo-longhorizon'), str(grpo / 'tau-bench')]
p = argparse.ArgumentParser()
p.add_argument('--run', required=True, type=Path)
a = p.parse_args()
run = a.run.resolve()
config = root / 'configs/p1/behavior-policy-check.json'
c = json.loads(config.read_text())
train_file = root / 'runs/p1' / c['split_run'] / 'train_ids.json'
for path, expected in [(train_file, c['train_sha256']), (source, c['task_sha256']), (root / 'docs/tau-bench-seed-experiment-plan.md', c['plan_sha256'])]:
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f'Pinned input mismatch: {path}')
ids = json.loads(train_file.read_text())
assert len(ids) == len(set(ids)) == c['task_count'] == 32
assert c['temperatures'] == [0, .5, .8, 1] and c['repeats'] == 4
assert c['domain'] == 'airline' and c['upstream_split'] == 'test'
model = Path('/root/autodl-tmp/models') / c['model'].split('/')[-1] / c['revision']
for name in {'config.json','tokenizer.json','tokenizer_config.json', *json.loads((model / 'model.safetensors.index.json').read_text())['weight_map'].values()}:
    assert (model / name).stat().st_size > 0


def save(path, data):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


run.mkdir(parents=True, exist_ok=True)
raw = run / 'raw'
raw.mkdir(exist_ok=True)
resolved = run / 'resolved_config.json'
if resolved.exists():
    assert json.loads(resolved.read_text()) == c
else:
    save(resolved, c)
    save(run / 'train_ids.json', ids)
    (run / 'collector_source.py').write_bytes(Path(__file__).read_bytes())
    save(run / 'provenance.json', {'task_path': str(source), 'train_input': str(train_file), 'model_path': str(model), 'collector_sha256': sha256(Path(__file__).read_bytes()).hexdigest()})
assert (run / 'collector_source.py').read_bytes() == Path(__file__).read_bytes()
os.environ.update(OPENAI_API_KEY='EMPTY', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', LITELLM_LOCAL_MODEL_COST_MAP='True', NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1')

from openai import OpenAI
from src.envs.tau_bench_wrapper import TauBenchWrapper
from src.models.vllm_policy import VLLMPolicy
from tau_bench.envs import user as simulator_module

trial_seed = contextvars.ContextVar('trial_seed')
original_completion = simulator_module.completion


def seeded_simulator(**kwargs):
    assert kwargs.get('api_base') == endpoint('simulator')
    return original_completion(**kwargs, seed=trial_seed.get(), timeout=c['request_timeout'], num_retries=0)


def endpoint(role):
    return f"http://127.0.0.1:{c[role]['port']}/v1"


simulator_module.completion = seeded_simulator


def path_for(task, t, i):
    return raw / f'{task:02d}-{t}-{i}.json'


def metadata(task, t, i):
    return {'task_id': task, 'temperature': c['temperatures'][t], 'repeat': i, 'seed': c['seed'] + task * 16 + t * 4 + i}


from tau_bench.envs.airline.wiki import WIKI

events = contextvars.ContextVar('validation_events')

class CheckedPolicy(VLLMPolicy):
    def __call__(self, messages):
        if not messages[0]['content'].startswith(WIKI):
            messages[0] = {**messages[0], 'content': WIKI + '\n\n' + c['added_policy_instruction']}
        raw = super().__call__(messages)
        calls = raw.get('tool_calls') or []
        content = str(raw.get('content') or '')
        if calls or '<tool_call>' in content:
            events.get().append({'message_index': len(messages), 'content': content, 'tool_calls': calls})
        if calls:
            return type(raw)(role='assistant', content='', tool_calls=calls[:1])
        return raw


def sample(task, t, i):
    path = path_for(task, t, i)
    meta = metadata(task, t, i)
    assert task in ids
    if path.exists():
        prior = json.loads(path.read_text())
        assert all(prior[key] == value for key, value in meta.items())
        return prior
    trial_seed.set(meta['seed'])
    events.set([])
    tic = time.monotonic()
    messages = []
    try:
        with OpenAI(base_url=endpoint('teacher'), api_key='EMPTY', timeout=c['request_timeout'], max_retries=0) as client:
            client.chat.completions.create = partial(client.chat.completions.create, seed=meta['seed'])
            policy = CheckedPolicy(model_name=c['model'], base_url=endpoint('teacher'), temperature=meta['temperature'], top_p=c['top_p'], max_tokens=c['max_tokens'])
            policy.client.close()
            policy.client = client
            wrapper = TauBenchWrapper(env_name=c['domain'], task_split=c['upstream_split'], user_strategy='llm', user_model=c['model'], user_provider='openai', user_base_url=endpoint('simulator'))
            record = wrapper.run_single_task(task, policy, max_turns=c['max_turns']).to_dict()
            messages = record.get('raw_messages', [])
    except Exception as error:
        record = {'error': f'{type(error).__name__}: {error}', 'reward': None, 'num_turns': 0}
    request_error = any(m['role'] == 'assistant' and str(m.get('content')).startswith('Error:') for m in messages)
    error_text = str(record.get('error') or '').lower()
    infra_error = request_error or any(k in error_text for k in ('connection', 'timeout', 'apiconnection', 'badrequest', 'internalservererror', 'serviceunavailable', 'apierror'))
    basic_pass = record.get('reward') == 1 and bool(messages) and not record.get('error') and not request_error and record.get('was_contaminated_from_turn') is None
    full = {**record, **meta, 'seconds': round(time.monotonic() - tic, 3), 'teacher_raw_tool_turns': events.get(), 'basic_pass': basic_pass, 'request_error': request_error, 'infrastructure_error': infra_error}
    if infra_error:
        attempts = run / 'infrastructure-errors'
        attempts.mkdir(exist_ok=True)
        save(attempts / f'{path.stem}-{time.time_ns()}.json', full)
    else:
        save(path, full)
    print(f"task={task} T={meta['temperature']} rep={i} reward={record.get('reward')} infra_error={infra_error} seconds={full['seconds']}", flush=True)
    return full


def start(role, log):
    r = c[role]
    cmd = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(model), '--served-model-name', c['model'], '--host','127.0.0.1','--port',str(r['port']),'--tensor-parallel-size','1','--seed',str(c['seed']),'--enforce-eager','--enable-auto-tool-choice','--tool-call-parser','hermes','--dtype','float16','--quantization','awq']
    for name in ('max_model_len','max_num_seqs','gpu_memory_utilization'):
        cmd += ['--' + name.replace('_','-'), str(c[name])]
    save(run / f'{role}-command.json', cmd)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(r['gpu']), 'VLLM_USE_V1': '1', 'VLLM_ATTENTION_BACKEND': c['attention_backend']}
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def wait(servers):
    pending = dict(servers)
    limit = time.monotonic() + c['server_start_timeout']
    while pending and time.monotonic() < limit:
        for role, process in list(pending.items()):
            if process.poll() is not None:
                raise RuntimeError(f'{role} exited with {process.returncode}')
            try:
                with urlopen(endpoint(role) + '/models', timeout=2) as response:
                    if c['model'] in {item['id'] for item in json.load(response)['data']}:
                        del pending[role]
            except OSError:
                pass
        if pending:
            time.sleep(2)
    if pending:
        raise TimeoutError(f'vLLM startup timeout: {list(pending)}')


def summarize(elapsed, status):
    records = [json.loads(path.read_text()) for path in sorted(raw.glob('*.json'))]
    passed = [r for r in records if r['basic_pass']]
    save(run / 'progress.json', {'status': status, 'completed': len(records), 'target': len(c['validation_cases']), 'official_successes': sum(r.get('reward') == 1 for r in records), 'pending_policy_audit': len(passed), 'elapsed_this_launch_s': round(elapsed), 'this_launch_estimate_cny': round(elapsed*c['hourly_cny']/3600,2)})
    save(run / 'audit_queue.json', [{'task_id': r['task_id'], 'temperature': r['temperature'], 'repeat': r['repeat'], 'seed': r['seed']} for r in passed])


started = time.monotonic()
servers = {}
logs = []
status = 'failed'
try:
    for role in ('teacher','simulator'):
        log = (run / f'{role}.log').open('a')
        logs.append(log)
        servers[role] = start(role, log)
    print('Started teacher/simulator processes', {role: process.pid for role,process in servers.items()}, flush=True)
    wait(servers)
    print('Both pinned 72B endpoints ready; starting four policy validation candidates', flush=True)
    jobs = [tuple(case) for case in c['validation_cases']]
    assert len(set(jobs))==4 and all(task in ids for task, _, _ in jobs)
    pending = [job for job in jobs if not path_for(*job).exists()]
    with ThreadPoolExecutor(max_workers=c['parallel']) as pool:
        for idx in range(0, len(pending), c['parallel']):
            batch = pending[idx:idx+c['parallel']]
            results = list(pool.map(lambda job: sample(*job), batch))
            summarize(time.monotonic()-started, 'collecting')
            if all(r['infrastructure_error'] for r in results):
                raise RuntimeError('All candidates in this batch had infrastructure errors; resume after diagnosis')
    if sum(1 for _ in raw.glob('*.json')) != len(jobs):
        raise RuntimeError('Some candidates have infrastructure failures; resume to fill missing IDs')
    status = 'raw_collected_policy_audit_pending'
finally:
    for proc in servers.values():
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    for proc in servers.values():
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    for log in logs:
        log.close()
    summarize(time.monotonic()-started, status)
