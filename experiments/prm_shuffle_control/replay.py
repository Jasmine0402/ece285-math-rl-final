"""Compare original and shuffled C-bounded preferences on saved CPU rollouts."""

import argparse
from itertools import groupby
import json
from pathlib import Path

import torch

from .signals import GROUP_SIZE, components_from_rows


def replay(records, seed):
    updates = groups = eligible_groups = changed_groups = 0
    previous_step = -1
    for step, batch in groupby(records, key=lambda row: row["optimizer_step_before_update"]):
        if type(step) is not int or step <= previous_step:
            raise ValueError("Expected strictly increasing optimizer steps")
        previous_step = step
        rows = list(batch)
        result = components_from_rows(rows, shuffle_seed=seed)
        original = result["original_process_component"].reshape(-1, GROUP_SIZE)
        assigned = result["process_component"].reshape(-1, GROUP_SIZE)
        torch.testing.assert_close(original.sort().values, assigned.sort().values, rtol=0, atol=0)
        wrong = torch.tensor([row["outcome_reward"] == 0 for row in rows])
        if result["advantages"][wrong].gt(0).any():
            raise RuntimeError("A wrong answer received positive reward advantage")

        updates += 1
        groups += original.shape[0]
        for i, corrections in enumerate(original.tolist()):
            group = rows[i * GROUP_SIZE:(i + 1) * GROUP_SIZE]
            eligible_groups += len({
                correction for row, correction in zip(group, corrections)
                if row["outcome_reward"] == 1
            }) > 1
        changed_groups += int((original != assigned).any(dim=1).sum())

    if not updates:
        raise ValueError("No rollout rows supplied")
    return {
        "shuffle_seed": seed,
        "optimizer_steps": updates,
        "groups": groups,
        "eligible_groups": eligible_groups,
        "changed_groups": changed_groups,
        "process_multisets_preserved": True,
        "wrong_answers_with_positive_advantage": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path, help="C-bounded reward ledger JSONL in generation order")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    with args.rollouts.open(encoding="utf-8") as stream:
        result = replay((json.loads(line) for line in stream if line.strip()), args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
