"""Replay the selected seed-17 training groups preserved in the audit."""

import hashlib
import json
from pathlib import Path

import torch

from .replay import replay
from .signals import GROUP_SIZE, components_from_rows

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "execution/budget_extension_seed17_12m_20261108/placeholder_diagnostic"
ORIGINAL_BATCH_SIZE = 32


def audit(seed=285):
    scores = (ARCHIVE / "scores.json").read_bytes()
    selection = (ARCHIVE / "group_selection.json").read_bytes()
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    shared = json.loads((ROOT / "SHARE_MANIFEST.json").read_text())["copied_files"]
    selection_key = (ARCHIVE / "group_selection.json").relative_to(ROOT).as_posix()
    selection_hash = next(entry["shared_sha256"] for entry in shared if entry["path"] == selection_key)
    if hashlib.sha256(scores).hexdigest() != manifest["scores.json"]:
        raise ValueError("Archived scores failed the checksum check")
    if hashlib.sha256(selection).hexdigest() != selection_hash:
        raise ValueError("Shared group selection failed the checksum check")

    records = []
    changed_rows = correct_rows = 0
    max_error = 0.0
    groups = json.loads(scores)["group_replay"]
    offsets = json.loads(selection)["selected_offsets"]
    for offset, group in zip(offsets, groups, strict=True):
        outcomes = group["outcomes"]
        minima = group["original_minima"]
        if len(outcomes) != GROUP_SIZE or offset % GROUP_SIZE:
            raise ValueError("Archived row offsets or group size are inconsistent")
        rows = [
            {
                "optimizer_step_before_update": offset // ORIGINAL_BATCH_SIZE,
                "problem_id": group["problem_id"],
                "outcome_reward": outcome,
                "min_score": minimum,
                "valid_for_process_reward": bool(outcome),
            }
            for outcome, minimum in zip(outcomes, minima, strict=True)
        ]
        original = components_from_rows(rows, shuffle_seed=None)
        shuffled = components_from_rows(rows, shuffle_seed=seed)
        expected = torch.tensor(group["original_advantages"])
        torch.testing.assert_close(original["advantages"], expected, rtol=0, atol=1e-6)
        max_error = max(max_error, (original["advantages"] - expected).abs().max().item())
        changed_rows += int((shuffled["process_component"] != original["process_component"]).sum())
        correct_rows += int(sum(outcomes))
        records.extend(rows)

    if len({row["optimizer_step_before_update"] for row in records}) != len(groups):
        raise ValueError("Expected one archived group per selected update")
    return {
        **replay(records, seed),
        "rows": len(records),
        "correct_rows": correct_rows,
        "rows_with_changed_process_correction": changed_rows,
        "max_abs_unshuffled_vs_archived_advantage_error": max_error,
        "source_sha256": manifest["scores.json"],
        "scope": "Targeted seed-17 rollout sample. One group per selected update, shuffled as a standalone group.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
