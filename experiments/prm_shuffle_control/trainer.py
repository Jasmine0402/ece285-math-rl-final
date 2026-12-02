"""Opt-in training adapter for the project's single-device TRL GRPO path."""

import json
from pathlib import Path

import torch

from experiments.c_bounded_integration_20261029_v2.audit_common import row_fingerprint

from .signals import GROUP_SIZE, components_from_rows


class ProcessControlMixin:
    def __init__(self, *args, ledger, processing_class, audit_path, prm_shuffle_seed, **kwargs):
        if prm_shuffle_seed is not None and type(prm_shuffle_seed) is not int:
            raise ValueError("Expected an integer shuffle seed or None")
        owner = {}
        super().__init__(
            *args, processing_class=processing_class,
            reward_funcs=ledger.callback(processing_class.eos_token_id, owner), **kwargs,
        )
        owner["trainer"] = self
        if (
            self.accelerator.num_processes != 1
            or self.num_generations != GROUP_SIZE
            or self.scale_rewards != "group"
            or self.args.loss_type != "grpo"
            or self.args.steps_per_generation != self.args.gradient_accumulation_steps
            or self.num_iterations != 1
            or self.use_liger_loss
            or self.mask_truncated_completions
        ):
            raise ValueError("Expected the single-device, group-of-eight C-bounded GRPO settings")
        self.process_ledger = ledger
        self.prm_shuffle_seed = prm_shuffle_seed
        self.process_audit_path = Path(audit_path)
        self._process_expected = {}

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        if not self.model.training:
            return output
        rows = self.process_ledger.records
        old = output["advantages"]
        if old.shape != (len(rows),):
            raise RuntimeError("Reward and generation batch sizes differ")
        step = self.state.global_step
        if any(row["optimizer_step_before_update"] != step for row in rows):
            raise RuntimeError("Reward records are from another optimizer step")
        for ids, mask, row in zip(output["completion_ids"], output["completion_mask"], rows):
            if ids[mask.bool()].tolist() != row["completion_token_ids"]:
                raise RuntimeError("Reward records lost their completion token alignment")
        reward = old.new_tensor([row["reward"] for row in rows]).reshape(-1, GROUP_SIZE)
        native = (reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + 1e-4)
        torch.testing.assert_close(old, native.flatten(), atol=2e-5, rtol=2e-5)

        signals = components_from_rows(rows, shuffle_seed=self.prm_shuffle_seed, device=old.device)
        actual = signals["advantages"]
        output["advantages"] = actual
        log = self._logs["advantages"]
        for _ in rows:
            log.pop()
        actual_values = actual.tolist()
        log.extend(actual_values)

        # TRL carries the row tag through its shuffle and microbatch split.
        offset = step * self.args.generation_batch_size
        tags = list(range(offset, offset + len(rows)))
        output["process_control_row"] = torch.tensor(tags, device=old.device, dtype=torch.int64)
        self._process_expected = {
            tag: (value, row_fingerprint(output, i))
            for i, (tag, value) in enumerate(zip(tags, actual_values))
        }
        with self.process_audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "optimizer_step_before_update": step,
                "shuffle_seed": self.prm_shuffle_seed,
                "problem_ids": [row["problem_id"] for row in rows[::GROUP_SIZE]],
                "outcomes": [row["outcome_reward"] for row in rows],
                "original_scores": [row["min_score"] for row in rows],
                "source_rows": signals["source_rows"],
                "advantages": actual_values,
            }, allow_nan=False) + "\n")
        return output

    def _compute_loss(self, model, inputs):
        if model.training:
            tags = inputs["process_control_row"].tolist()
            actual = inputs["advantages"]
            expected = [self._process_expected[tag] for tag in tags]
            expected_values = torch.tensor([value for value, _ in expected],
                                           device=actual.device, dtype=torch.float32)
            if actual.dtype != torch.float32 or actual.requires_grad or not torch.equal(actual, expected_values):
                raise RuntimeError("Process control advantage changed before the GRPO loss")
            for i, (_, fingerprint) in enumerate(expected):
                if row_fingerprint(inputs, i) != fingerprint:
                    raise RuntimeError("Process control advantage lost its response alignment")
        return super()._compute_loss(model, inputs)


def trainer_class():
    """Build the trainer type against the same TRL release as C-bounded."""
    from importlib.metadata import version

    if version("trl") != "0.23.1":
        raise RuntimeError("Process control requires TRL 0.23.1")
    from trl import GRPOTrainer

    class ProcessControlTrainer(ProcessControlMixin, GRPOTrainer):
        pass

    return ProcessControlTrainer
