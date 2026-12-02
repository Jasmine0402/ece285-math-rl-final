"""Permute C-bounded process preferences within each correct-response subset."""

import hashlib
import json
import random

import torch

from experiments.c_bounded_integration_20261029_v2.advantages import compute_advantages

GROUP_SIZE = 8


def assigned_rows(rows, shuffle_seed):
    """Return source row indices, keyed by step and position for restart replay."""
    if not rows or len(rows) % GROUP_SIZE:
        raise ValueError("Expected complete groups of eight responses")

    step = rows[0]["optimizer_step_before_update"]
    if any(row["optimizer_step_before_update"] != step for row in rows):
        raise ValueError("Expected one generation batch from one optimizer step")
    if shuffle_seed is not None and type(shuffle_seed) is not int:
        raise ValueError("Expected an integer shuffle seed")

    assignment = list(range(len(rows)))
    for start in range(0, len(rows), GROUP_SIZE):
        group = rows[start:start + GROUP_SIZE]
        problem_id = group[0]["problem_id"]
        if any(row["problem_id"] != problem_id for row in group):
            raise ValueError("Every rollout group must contain one question")
        correct = [start + i for i, row in enumerate(group) if row["outcome_reward"] == 1]
        if shuffle_seed is None or len(correct) < 2:
            continue
        key = json.dumps([shuffle_seed, step, start // GROUP_SIZE, problem_id],
                         ensure_ascii=True, separators=(",", ":")).encode("ascii")
        rng = random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))
        sources = correct.copy()
        rng.shuffle(sources)
        for destination, source in zip(correct, sources):
            assignment[destination] = source
    return assignment


def components_from_rows(rows, *, shuffle_seed, device=None):
    assignment = assigned_rows(rows, shuffle_seed)
    outcomes = torch.tensor([row["outcome_reward"] for row in rows],
                            dtype=torch.float32, device=device)
    original = compute_advantages(
        outcomes,
        [row["min_score"] for row in rows],
        valid=[row["valid_for_process_reward"] for row in rows],
    )
    # Permuting centered process terms is equivalent to permuting the correct
    # minima before centering. It also preserves the terms bit for bit.
    outcome = original["outcome_component"]
    original_process = original["process_component"]
    assigned_process = original_process[assignment]
    return {
        "advantages": outcome + assigned_process,
        "outcome_component": outcome,
        "original_process_component": original_process,
        "process_component": assigned_process,
        "source_rows": assignment,
    }
