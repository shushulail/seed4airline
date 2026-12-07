set -euo pipefail
cd /root/autodl-tmp
case "$(hostname)" in *5yjt3rh51w-bdaee3dc*) ;; *) exit 61;; esac
project=$PWD/airline
py=$PWD/env/bin/python
old=$PWD/models
models=$old
mkdir -p "$project/runs/p0/host-setup" "$project/runs/opencode" "$project/tools/opencode"
if [ ! -e "$models" ]; then test -d "$old" && mv "$old" "$models" && ln -s models "$old"; fi
test "$(realpath "$old")" = "$models"
model=$(find "$models" -type f -name config.json -path '*/Qwen2.5-7B-Instruct/*' -printf '%h\n' | sort | head -n1)
test -n "$model"
"$py" -c 'import vllm,torch; print(vllm.__version__, torch.__version__,torch.cuda.device_count())'
for f in "$PWD"/airline-*.log; do if [ -f "$f" ] && [ ! -e "$project/runs/p0/host-setup/$(basename "$f")" ]; then mv "$f" "$project/runs/p0/host-setup/"; fi; done
for d in airline-pip-cache airline-wheelhouse; do if [ -d "$PWD/$d" ] && [ ! -L "$PWD/$d" ]; then du -sh "$PWD/$d"; rm -r -- "$PWD/$d"; fi; done
ls -ld "$models" "$old" "$project"
run=$(mktemp -d "$project/runs/opencode/check-XXXXXX")
printf '%s\n' "$run" > "$project/runs/opencode/latest.txt"
printf '%s\n' "$model" > "$run/model-path.txt"
prefix=$project/tools/opencode
if command -v npm >/dev/null; then timeout 240 npm install --registry=https://registry.npmjs.org --prefix "$prefix" opencode-ai; bin=$prefix/node_modules/.bin/opencode; else
 mkdir -p "$prefix/bin"
 "$py" - "$run" <<'PYINSTALL'
import base64, hashlib, json, pathlib, sys, urllib.request
run = pathlib.Path(sys.argv[1])
registry = 'https://registry.npmjs.org/opencode-linux-x64'
with urllib.request.urlopen(registry + '/latest', timeout=20) as response:
    package = json.load(response)
assert package['name'] == 'opencode-linux-x64' and package['version'].startswith('1.')
with urllib.request.urlopen(package['dist']['tarball'], timeout=45) as response:
    data = response.read()
assert 'sha512-' + base64.b64encode(hashlib.sha512(data).digest()).decode() == package['dist']['integrity']
(run / 'opencode-npm.tgz').write_bytes(data)
(run / 'download.json').write_text(json.dumps({'version': package['version'], 'dist': package['dist']}, indent=2))
PYINSTALL
 tar -xOzf "$run/opencode-npm.tgz" package/bin/opencode > "$prefix/bin/opencode"
 chmod 755 "$prefix/bin/opencode"
 rm -- "$run/opencode-npm.tgz"
 bin=$prefix/bin/opencode
fi
"$bin" --version | tee "$run/version.txt"
cat > "$project/tools/opencode/opencode.json" <<'EOF'
{"$schema":"https://opencode.ai/config.json","model":"a59/qwen7b","provider":{"a59":{"npm":"@ai-sdk/openai-compatible","name":"A59 vLLM","options":{"baseURL":"http://127.0.0.1:8000/v1","apiKey":"loopback"},"models":{"qwen7b":{"name":"Qwen2.5 7B Instruct","limit":{"context":24576,"output":4096}}}}},"permission":"deny","autoupdate":false}
EOF
printf '%s\n' "$bin" > "$run/opencode-path.txt"
CUDA_VISIBLE_DEVICES=0 VLLM_USE_V1=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nohup "$py" -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name qwen7b --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 --seed 42 --enforce-eager --enable-auto-tool-choice --tool-call-parser hermes --dtype bfloat16 --max-model-len 24576 --max-num-seqs 8 --gpu-memory-utilization 0.5 > "$run/vllm.log" 2>&1 &
printf '%s\n' "$!" > "$run/vllm.pid"
for n in $(seq 1 60); do if curl -fsS --max-time 3 http://127.0.0.1:8000/v1/models > "$run/models.json" 2>/dev/null; then break; fi; sleep 3; done
test -s "$run/models.json"
cd "$project/tools/opencode"
OPENCODE_CONFIG="$project/tools/opencode/opencode.json" timeout 120 "$bin" run --model a59/qwen7b 'Reply with exactly A59_OPENCODE_OK and use no tools.' | tee "$run/probe.log"
grep -q A59_OPENCODE_OK "$run/probe.log"
echo A59_SETUP_OK
