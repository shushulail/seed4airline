set -euo pipefail
cd /root/autodl-tmp
case "$(hostname)" in *5yjt3rh51w-bdaee3dc*) ;; *) exit 61;; esac
root=$PWD
proj=$root/airline
archive=$proj/runs/p0/host-setup
mkdir -p "$archive" "$root/airline-finetuning/code" "$root/airline-finetuning/weights"
if [ -L airline-models ] && [ "$(readlink airline-models)" = models ] && [ -d models ] && [ ! -L models ]; then
 test "$(find models -name .p0-complete -type f | wc -l)" -eq 2
 mv -T models airline-models.real
 unlink airline-models
 if ! mv -T airline-models.real airline-models; then mv -T airline-models.real models; ln -s models airline-models; exit 62; fi
fi
test -d airline-models && test ! -L airline-models && test ! -e models
python3 - <<'PYMODELS'
import json
from pathlib import Path
root = Path('airline-models')
indexes = sorted(root.glob('*/*/model.safetensors.index.json'))
assert len(indexes) == 2, indexes
for index in indexes:
    shards = set(json.loads(index.read_text())['weight_map'].values())
    assert all((index.parent / shard).stat().st_size > 0 for shard in shards)
    print(index.parent.parent.name, 'verified shards', len(shards))
PYMODELS
sed -i 's@^models=$PWD/models$@models=$old@' "$proj/scripts/a59_opencode_setup.sh"
for dir in airline-p0-nogpu-*; do
 if [ -d "$dir" ] && [ ! -L "$dir" ] && [ ! -e "$archive/$dir" ]; then mv -- "$dir" "$archive/"; fi
done
for pointer in airline-p0-{gpu,nogpu,preflight}-current.txt; do
 if [ -f "$pointer" ] && [ ! -e "$archive/$pointer" ]; then
  target=$(head -n1 "$pointer")
  if [ -d "$archive/$(basename "$target")" ]; then printf '%s\n' "$archive/$(basename "$target")" > "$pointer"; fi
  mv -- "$pointer" "$archive/"
 fi
done
if [ -f airline-cleanup.sh.hex ]; then rm -- airline-cleanup.sh.hex; fi
ls -lad "$root"/{airline,airline-models,airline-p0-env,airline-finetuning}
cd "$proj"
python3 - <<'PYSPLIT'
from pathlib import Path
import hashlib, json
cfg = Path('configs/p1/manifest.json')
parsed = json.loads(cfg.read_text())
pinned = parsed['task_source_sha256']
sources = sorted(Path('vendor').rglob('tasks_test.py'))
verified = [p for p in sources if p.parent.name == 'airline' and hashlib.sha256(p.read_bytes()).hexdigest() == pinned]
assert verified, 'Cannot find pinned Airline tasks under A59 project vendor directory'
parsed['task_source'] = str(verified[0])
cfg.write_text(json.dumps(parsed, indent=2) + '\n')
print('P1 input:', verified[0])
PYSPLIT
python3 scripts/p1_manifest.py --output "runs/p1/data-split-$(date +%Y%m%dT%H%M%S)"
if [ -f ../airline-p1-20261204.tgz ]; then rm -- ../airline-p1-20261204.tgz; fi
printf 'A59_LAYOUT_AND_SPLIT_OK\n'
