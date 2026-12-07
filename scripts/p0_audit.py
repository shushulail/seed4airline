"""Compose historical Hydra configs and replay the same offline Airline actions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
GRPO = VENDOR / "agentic-grpo-longhorizon"
TRAINING = GRPO / "agentic-grpo-longhorizon"
ENV_ROOTS = [VENDOR / "tau-bench", GRPO / "tau-bench"]


def replay(task_id, certificate_amount):
    from unittest.mock import patch
    from types import ModuleType

    # This fixture runs the original scoring and tools with deterministic user turns.
    def unexpected_completion(*args, **kwargs):
        raise RuntimeError("Offline replay must not call a model")

    litellm = ModuleType("litellm")
    litellm.completion = unexpected_completion
    with patch.dict(sys.modules, {"litellm": litellm}):
        from pydantic import ValidationError
        from tau_bench.envs.airline.env import MockAirlineDomainEnv
        from tau_bench.types import Action

        env = MockAirlineDomainEnv(task_index=task_id, user_strategy="human")
        results = {}
        with patch("builtins.input", side_effect=["Fixture request", "###STOP###"] * 3):
            for name, use_reference_actions in (("success", True), ("failure", False)):
                env.reset(task_id)
                if use_reference_actions:
                    for action in env.task.actions:
                        env.step(action)
                before_scoring = env.get_data_hash()
                final = env.step(Action(name="respond", kwargs={"content": "Fixture end"}))
                results[name] = {"reward": final.reward, "db_sha256": before_scoring}

            env.reset(task_id)
            for _ in range(4):
                try:
                    step = env.step(Action(name="send_certificate", kwargs={
                        "user_id": env.task.user_id,
                        "amount": certificate_amount,
                    }))
                    results["certificate_limit"] = {"observation": step.observation}
                except ValidationError as error:
                    results["certificate_limit"] = {
                        "validation_fields": [list(item["loc"]) for item in error.errors()],
                    }
            results["certificate_limit"]["db_sha256"] = env.get_data_hash()
        return results


def file_hashes(source):
    env_dir = source / "tau_bench" / "envs"
    files = list((env_dir / "airline").rglob("*"))
    files += [env_dir / name for name in ("base.py", "user.py", "__init__.py", "tool.py")]
    return {
        str(path.relative_to(env_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
        if path.is_file() and path.suffix in {".py", ".json", ".md"}
    }


def compose_configs(names, output):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    defaults = GRPO / "verl" / "verl" / "trainer" / "config"
    training_configs = TRAINING / "configs" / "train" / "grpo"
    with initialize_config_dir(config_dir=str(training_configs), version_base=None):
        for name in names:
            config = compose(config_name=name, overrides=[f'hydra.searchpath=["file://{defaults}"]'])
            OmegaConf.save(config, output / f"{name}.resolved.yaml", resolve=True)
            for path in (config.data.tool_config_path,
                         config.actor_rollout_ref.rollout.multi_turn.interaction_config_path):
                if not (TRAINING / path).is_file():
                    raise FileNotFoundError(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/p0/audit.json").read_text())
    if args.replay_only:
        print(json.dumps(replay(**config["replay"])))
        return

    args.output.mkdir(parents=True, exist_ok=False)
    compose_configs(config["historical_training_configs"], args.output)
    hashes = [file_hashes(source) for source in ENV_ROOTS]
    results = [
        json.loads(subprocess.check_output(
            [sys.executable, __file__, str(args.output), "--replay-only"],
            env={**os.environ, "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"},
            text=True,
        ))
        for source in ENV_ROOTS
    ]
    report = {
        "environment_hashes": dict(zip(("pinned_tau_bench", "grpo_vendored"), hashes)),
        "different_files": sorted(
            name for name in hashes[0].keys() | hashes[1].keys()
            if hashes[0].get(name) != hashes[1].get(name)
        ),
        "offline_replay": dict(zip(("pinned_tau_bench", "grpo_vendored"), results)),
    }
    (args.output / "audit_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if results[0]["success"] != results[1]["success"] or results[0]["success"]["reward"] != 1:
        raise SystemExit("Success replay did not match the expected score")
    if results[0]["failure"] != results[1]["failure"] or results[0]["failure"]["reward"] != 0:
        raise SystemExit("Failure replay did not match the expected score")


if __name__ == "__main__":
    main()
