"""Stage pinned local models or run a bounded, offline P0 AutoDL probe."""

import argparse
from contextlib import ExitStack
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from p0_audit import GRPO, ROOT, TRAINING


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def model_path(root, model):
    return root / model["repo"].split("/")[-1] / model["public_candidate_revision"]


def verify_snapshot(path):
    index = read_json(path / "model.safetensors.index.json")
    for name in {"config.json", "tokenizer_config.json", "tokenizer.json", *index["weight_map"].values()}:
        if not (path / name).is_file() or not (path / name).stat().st_size:
            raise RuntimeError(f"Missing model file: {path / name}")


def stage_models(root, models, min_free_gib):
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    for model in models.values():
        path = model_path(root, model)
        if (path / ".p0-complete").is_file():
            verify_snapshot(path)
            continue
        # The floor applies to the first download. Resume lets HF reuse staged shards.
        if not any(root.glob("*/**/.cache/huggingface")) and shutil.disk_usage(root).free < min_free_gib * 2**30:
            raise RuntimeError(f"Need {min_free_gib} GiB free on the destination before staging")
        snapshot_download(repo_id=model["repo"], revision=model["public_candidate_revision"],
                          local_dir=path, allow_patterns=["*.json", "*.txt", "*.safetensors"],
                          max_workers=2)
        verify_snapshot(path)
        (path / ".p0-complete").touch()


def server_command(config, model, server, root, seed):
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_path(root, model)), "--served-model-name", model["repo"],
        "--host", "127.0.0.1", "--tensor-parallel-size", "1",
        "--seed", str(seed), "--enforce-eager",
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
    ]
    for key in ("port", "dtype", "max_model_len", "max_num_seqs", "gpu_memory_utilization", "quantization"):
        if key in server:
            command += ["--" + key.replace("_", "-"), str(server[key])]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(server["device"]), "VLLM_USE_V1": "1",
           "VLLM_ATTENTION_BACKEND": config["runtime"]["vllm_attention_backend"],
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    return command, env


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def wait_for_servers(processes, timeout):
    deadline = time.monotonic() + timeout
    pending = dict(processes)
    while pending and time.monotonic() < deadline:
        for port, process in list(pending.items()):
            if process.poll() is not None:
                raise RuntimeError(f"Server on port {port} exited with {process.returncode}. See its log.")
            try:
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                    if response.status == 200:
                        pending.pop(port)
            except (URLError, TimeoutError):
                continue
        if pending:
            time.sleep(1)
    if pending:
        raise TimeoutError(f"Servers did not become ready on ports {sorted(pending)}")


def probe_runtime(config, output):
    import torch

    versions = {package: importlib.metadata.version(package) for package in config["core_versions"]}
    devices = [list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]
    write_json(output / "runtime.json", {"packages": versions, "cuda": torch.version.cuda,
                                         "devices": devices})
    if versions != config["core_versions"] or torch.version.cuda != config["runtime"]["cuda_build"]:
        raise RuntimeError("Installed packages or CUDA build differ from the P0 configuration")
    if devices != [config["runtime"]["compute_capability"]] * 2:
        raise RuntimeError("Expected exactly two visible Blackwell SM 12.0 GPUs")
    if not all("RTX PRO 6000" in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError("Expected an RTX PRO 6000 on each device")
    query = torch.ones((1, 4, 128, 128), device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
    torch.nn.functional.scaled_dot_product_attention(query, query, query, is_causal=True).sum().backward()
    if not torch.isfinite(query.grad).all().item():
        raise RuntimeError("BF16 SDPA backward produced nonfinite gradients")


def run_probe(config, audit, root, output):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    write_json(output / "inputs.json", audit)
    models = audit["models"]
    for model in models.values():
        verify_snapshot(model_path(root, model))
    probe_runtime(config, output)
    resolve_training_configs(config, audit, root, output)
    for name, command in {
        "nvidia-smi.log": ["nvidia-smi"],
        "gpu-topology.log": ["nvidia-smi", "topo", "-m"],
        "requirements-resolved.txt": [sys.executable, "-m", "pip", "freeze"],
    }.items():
        with (output / name).open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=30)
    launched = {}
    with ExitStack() as stack:
        for role, server in config["servers"].items():
            command, env = server_command(config, models[role], server, root, config["probe"]["seed"])
            write_json(output / f"{role}-command.json", command)
            log = stack.enter_context((output / f"{role}.log").open("w"))
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            stack.callback(stop_process, process)
            launched[server["port"]] = process
        wait_for_servers(launched, config["probe"]["startup_timeout_seconds"])
        with (output / "trajectory.log").open("w") as log:
            subprocess.run(
                [sys.executable, __file__, "trajectory", str(root), "--output", str(output)],
                env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (TRAINING, GRPO / "tau-bench"))),
                     "OPENAI_API_KEY": "EMPTY", "HF_HUB_OFFLINE": "1"},
                stdout=log, stderr=subprocess.STDOUT, check=True,
                timeout=config["probe"]["run_timeout_seconds"],
            )


def resolve_training_configs(config, audit, root, output):
    training_configs = TRAINING / "configs" / "train" / "grpo"
    attention = config["runtime"]["training_attention"]
    policy_path = model_path(root, audit["models"]["policy"])
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONPATH": os.pathsep.join(map(str, (GRPO / "verl", TRAINING, GRPO / "tau-bench")))}
    for name in audit["historical_training_configs"]:
        with (output / f"{name}.resolved.yaml").open("w") as resolved, \
             (output / f"{name}.hydra.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", "verl.trainer.main_ppo", "--config-path", str(training_configs),
                 "--config-name", name, "--cfg", "job", "--resolve",
                 f'actor_rollout_ref.model.path="{policy_path}"',
                 f'actor_rollout_ref.ref.model.path="{policy_path}"',
                 f"actor_rollout_ref.model.override_config.attn_implementation={attention}",
                 f"actor_rollout_ref.ref.model.override_config.attn_implementation={attention}",
                 "actor_rollout_ref.model.use_fused_kernels=false",
                 "actor_rollout_ref.actor.use_fused_kernels=false",
                 "actor_rollout_ref.ref.fsdp_config.use_fused_kernels=false",
                 "actor_rollout_ref.rollout.tensor_model_parallel_size=1", "trainer.n_gpus_per_node=1"],
                cwd=TRAINING, env=env, stdout=resolved, stderr=log, timeout=120, check=True,
            )


def run_trajectory(config, audit, output):
    from src.envs.tau_bench_wrapper import TauBenchWrapper
    from src.models.vllm_policy import VLLMPolicy

    probe = config["probe"]
    models = audit["models"]
    servers = config["servers"]
    policy = VLLMPolicy(model_name=models["policy"]["repo"],
                        base_url=f"http://127.0.0.1:{servers['policy']['port']}/v1",
                        temperature=probe["temperature"], top_p=probe["top_p"],
                        max_tokens=probe["max_tokens"])
    wrapper = TauBenchWrapper(env_name="airline", user_strategy="llm", user_provider="openai",
                              user_model=models["simulator"]["repo"], task_split="test",
                              user_base_url=f"http://127.0.0.1:{servers['simulator']['port']}/v1")
    result = wrapper.run_single_task(probe["task_id"], policy, max_turns=probe["max_turns"])
    report = result.to_dict()
    write_json(output / "trajectory.json", report)
    upstream_error = any(
        message["role"] == "assistant" and str(message.get("content")).startswith("Error:")
        for message in report["raw_messages"]
    )
    if result.error or not result.num_turns or upstream_error:
        raise RuntimeError("Airline integration probe failed. See trajectory logs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage", "probe", "trajectory"))
    parser.add_argument("models", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = read_json(ROOT / "configs/p0/blackwell-flash-attn.json")
    audit = read_json(ROOT / "configs/p0/audit.json")
    if args.mode == "stage":
        stage_models(args.models.resolve(), audit["models"], config["runtime"]["min_free_gib_before_download"])
    elif args.output is None:
        parser.error("--output is required for probe and trajectory")
    elif args.mode == "probe":
        run_probe(config, audit, args.models.resolve(), args.output.resolve())
    else:
        run_trajectory(config, audit, args.output.resolve())


if __name__ == "__main__":
    main()
