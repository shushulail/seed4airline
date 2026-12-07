#!/usr/bin/env python3
"""Freeze the Airline main split and audit overlap without exporting reference actions."""

import argparse
import ast
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2).encode() + b"\n"


def load_tasks(source):
    tree = ast.parse(source)
    nodes = next(
        statement.value.elts
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "TASKS" for target in statement.targets)
    )
    tasks = []
    for node in nodes:
        fields = {item.arg: item.value for item in node.keywords}
        actions = [
            {item.arg: ast.literal_eval(item.value) for item in action.keywords}
            for action in fields.pop("actions").elts
        ]
        tasks.append({**{key: ast.literal_eval(value) for key, value in fields.items()}, "actions": actions})
    return tasks


def instruction_bigrams(task):
    instruction = task["instruction"].lower().replace(task["user_id"].lower(), " ")
    instruction = re.sub(
        r"you are reactive to the agent and will not say anything that is not asked",
        " ",
        instruction,
    )
    words = re.findall(r"[a-z]+|\d+", instruction)
    return set(zip(words, words[1:]))


def audit_pairs(tasks, memberships, threshold):
    bigrams = [instruction_bigrams(task) for task in tasks]
    objects = [
        {action["kwargs"]["reservation_id"] for action in task["actions"] if "reservation_id" in action["kwargs"]}
        for task in tasks
    ]
    pairs = []
    for left, right in combinations(range(len(tasks)), 2):
        reasons = []
        if tasks[left]["user_id"] == tasks[right]["user_id"]:
            reasons.append("same_user")
        if objects[left] & objects[right]:
            reasons.append("same_reservation")
        union = bigrams[left] | bigrams[right]
        similarity = len(bigrams[left] & bigrams[right]) / len(union) if union else 0
        if similarity >= threshold:
            reasons.append("near_duplicate")
        if reasons:
            pairs.append({
                "ids": [left, right],
                "splits": [memberships[left], memberships[right]],
                "reasons": reasons,
                "instruction_similarity": round(similarity, 6),
            })
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/p1/manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    source = (ROOT / config["task_source"]).read_bytes()
    plan = (ROOT / "docs/tau-bench-seed-experiment-plan.md").read_bytes()
    if sha256(source) != config["task_source_sha256"] or sha256(plan) != config["plan_sha256"]:
        raise SystemExit("Task source or experiment plan hash differs from the pinned input")
    if config["domain"] != "airline" or config["upstream_split"] != "test":
        raise SystemExit("This manifest requires the pinned official Airline test tasks")
    tasks = load_tasks(source)
    indices = set(range(len(tasks)))
    dev, test = set(config["dev_ids"]), set(config["test_ids"])
    if dev & test or not dev | test <= indices:
        raise SystemExit("Dev and test IDs must be disjoint and within the source index")
    split_ids = {"train": sorted(indices - dev - test), "dev": sorted(dev), "test": sorted(test)}
    counts = {split: len(ids) for split, ids in split_ids.items()}
    if counts != config["expected_counts"] or any(
        len(config[f"{split}_ids"]) != counts[split] for split in ("dev", "test")
    ):
        raise SystemExit(f"Invalid split counts: {counts}")
    memberships = {task_id: split for split, ids in split_ids.items() for task_id in ids}
    records = []
    families = config["write_action_families"]
    for task_id, task in enumerate(tasks):
        writes = [families[action["name"]] for action in task["actions"] if action["name"] in families]
        unique_families = set(writes)
        family = next(iter(unique_families)) if len(unique_families) == 1 else ("mixed" if writes else "other")
        records.append({
            "task_id": task_id,
            "split": memberships[task_id],
            "task_sha256": sha256(encode(task)),
            "user_id": task["user_id"],
            "family": family,
            "reference_write_count": len(writes),
        })
    pairs = audit_pairs(tasks, memberships, config["near_duplicate_bigram_jaccard_threshold"])
    cross = [pair for pair in pairs if len(set(pair["splits"])) > 1]
    summary = {
        "split_sizes": counts,
        "cross_split_pairs": len(cross),
        "cross_split_reasons": dict(Counter(reason for pair in cross for reason in pair["reasons"])),
        "gpu_cost_cny": 0,
    }
    artifacts = {
        "resolved_config.json": config,
        "split_manifest.json": {"input_sha256": sha256(source), "split_ids": split_ids, "tasks": records},
        "train_ids.json": split_ids["train"],
        "dev_ids.json": split_ids["dev"],
        "test_ids.json": split_ids["test"],
        "overlap_audit.json": {"pairs": pairs, **summary},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in artifacts.items():
        (args.output / name).write_bytes(encode(data))
    (args.output / "sha256sums.txt").write_text(
        "".join(f"{sha256(encode(data))}  {name}\n" for name, data in artifacts.items())
    )
    (args.output / "run.log").write_bytes(encode(summary))
    print(encode(summary).decode(), end="")


if __name__ == "__main__":
    main()
