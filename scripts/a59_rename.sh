set -euo pipefail
cd /root/autodl-tmp/airline
case "$(hostname)" in *5yjt3rh51w-bdaee3dc*) ;; *) exit 61;; esac
mkdir -p runs/p0/host-setup
python3 - <<'PYRENAME'
from pathlib import Path
import os
base = Path('/root/autodl-tmp')
for old, new in (('airline-models', 'models'), ('airline-p0-env', 'env')):
    src, dst = base / old, base / new
    if src.is_dir() and not src.is_symlink() and not dst.exists() and not dst.is_symlink():
        src.rename(dst)
    assert dst.is_dir() and not dst.is_symlink() and not src.exists() and not src.is_symlink(), (src, dst)
replacements = {b'/root/autodl-tmp/models': b'/root/autodl-tmp/models', b'/root/autodl-tmp/env': b'/root/autodl-tmp/env', b'$PWD/models': b'$PWD/models', b'$PWD/env': b'$PWD/env'}
def rewrite(path):
    if path.is_symlink():
        link = os.readlink(path)
        new_link = replacements.get(os.fsencode(link))
        for before, after in replacements.items():
            if os.fsencode(link).startswith(before + b'/'):
                new_link = after + os.fsencode(link)[len(before):]
                break
        if new_link:
            path.unlink()
            path.symlink_to(os.fsdecode(new_link))
        return
    if not path.is_file() or path.stat().st_size > 1000000:
        return
    raw = updated = path.read_bytes()
    if b'\x00' in raw[:4096]:
        return
    for before, after in replacements.items():
        updated = updated.replace(before, after)
    if updated != raw:
        path.write_bytes(updated)
env = base / 'env'
for path in [env / 'pyvenv.cfg', *sorted((env / 'bin').iterdir()), *env.glob('lib/python*/site-packages/*.pth'), *env.glob('lib/python*/site-packages/*.egg-link')]:
    rewrite(path)
for directory in ('scripts', 'configs'):
    for path in sorted(Path(directory).rglob('*')):
        rewrite(path)
archive = Path('runs/p0/host-setup')
for path in sorted(archive.rglob('airline-*'), key=lambda item: -len(item.parts)):
    target = path.with_name(path.name.removeprefix('airline-'))
    assert not target.exists(), target
    path.rename(target)
for pointer in sorted(archive.glob('p0-*-current.txt')):
    target = Path(pointer.read_text().strip())
    renamed = target.with_name(target.name.removeprefix('airline-'))
    if renamed != target and renamed.is_dir():
        pointer.write_text(str(renamed) + '\n')
print('models / env 移动完成，旧 P0 生成文件名已整理')
PYRENAME
/root/autodl-tmp/env/bin/python -c 'import torch,vllm,verl; print("Python dependencies",torch.__version__,vllm.__version__,torch.cuda.device_count())'
/root/autodl-tmp/env/bin/pip check
ls -A /root/autodl-tmp
p=$(cat runs/opencode/latest-v2.txt)
ls -lh "$p" | tail -n 8
tail -n 8 runs/opencode/resume-v2.log
curl --noproxy '*' -fsS --max-time 30 -H 'Content-Type: application/json' -d '{"model":"qwen7b","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":8,"temperature":0}' http://127.0.0.1:8000/v1/chat/completions
printf '\nA59_RENAMED_OK\n'
