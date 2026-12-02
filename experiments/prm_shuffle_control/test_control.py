from collections import deque
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments.c_bounded_integration_20261029_v2.advantages import compute_advantages

from .replay import replay
from .signals import components_from_rows
from .trainer import ProcessControlMixin


def make_group(problem_id, outcomes, scores, step=9):
    return [
        {
            "problem_id": problem_id,
            "outcome_reward": outcome,
            "min_score": score,
            "valid_for_process_reward": bool(score) or bool(outcome),
            "optimizer_step_before_update": step,
            "reward": outcome + 0.2 * score,
            "completion_token_ids": [i + 1],
        }
        for i, (outcome, score) in enumerate(zip(outcomes, scores))
    ]


def mixed_group():
    return make_group("mixed", [1, 0, 1, 1, 0, 1, 1, 0],
                      [0.15, 0.5, 0.35, 0.85, 0.0, 0.4, 0.55, 0.91])


class SignalTest(unittest.TestCase):
    def test_reproducible_correct_only_shuffle_preserves_process_distribution(self):
        rows = mixed_group() + make_group("wrong", [0] * 8, [0.5] * 8)
        python_rng = random.getstate()
        torch_rng = torch.get_rng_state()
        original = components_from_rows(rows, shuffle_seed=None)
        shuffled = components_from_rows(rows, shuffle_seed=285)
        rerun = components_from_rows(rows, shuffle_seed=285)
        self.assertEqual(python_rng, random.getstate())
        self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
        self.assertEqual(shuffled["source_rows"], rerun["source_rows"])
        self.assertNotEqual(shuffled["source_rows"], list(range(len(rows))))
        self.assertTrue(torch.equal(original["outcome_component"], shuffled["outcome_component"]))
        legacy = compute_advantages([r["outcome_reward"] for r in rows], [r["min_score"] for r in rows])
        self.assertTrue(torch.equal(original["advantages"], legacy["advantages"]))
        for i, source in enumerate(shuffled["source_rows"]):
            self.assertEqual(rows[i]["problem_id"], rows[source]["problem_id"])
            self.assertEqual(rows[i]["outcome_reward"], rows[source]["outcome_reward"])
            if rows[i]["outcome_reward"] == 0:
                self.assertEqual(i, source)
                self.assertLessEqual(shuffled["advantages"][i].item(), 0)
        report = replay(rows, seed=285)
        self.assertEqual((report["groups"], report["eligible_groups"], report["changed_groups"]),
                         (2, 1, 1))

    def test_no_op_and_bad_input(self):
        tied = make_group("tied", [1, 1, 1, 0, 0, 0, 0, 0], [0.3] * 8)
        single = make_group("single", [0] * 7 + [1], [0.4] * 8)
        report = replay(tied + single, seed=285)
        self.assertEqual((report["eligible_groups"], report["changed_groups"]), (0, 0))
        wrong_group = mixed_group()
        wrong_group[0]["problem_id"] = "other question"
        with self.assertRaisesRegex(ValueError, "one question"):
            replay(wrong_group, seed=285)
        with self.assertRaisesRegex(ValueError, "complete groups"):
            replay(single[:-1], seed=285)
        single[-1]["valid_for_process_reward"] = False
        with self.assertRaisesRegex(ValueError, "zero placeholders"):
            replay(single, seed=285)


class FakeGRPO:
    def _generate_and_score_completions(self, inputs):
        rows = self.process_ledger.records
        reward = torch.tensor([row["reward"] for row in rows])
        native = (reward - reward.mean()) / (reward.std() + 1e-4)
        self._logs["advantages"].extend(native.tolist())
        ids = torch.tensor([row["completion_token_ids"] for row in rows])
        return {
            "advantages": native,
            "prompt_ids": torch.full_like(ids, 20),
            "prompt_mask": torch.ones_like(ids),
            "completion_ids": ids,
            "completion_mask": torch.ones_like(ids),
        }

    def _compute_loss(self, model, inputs):
        return inputs["advantages"].clone()


class FakeProcessTrainer(ProcessControlMixin, FakeGRPO):
    def __init__(self, audit_path):
        self.process_ledger = SimpleNamespace(records=mixed_group())
        self.state = SimpleNamespace(global_step=9)
        self.args = SimpleNamespace(generation_batch_size=8)
        self.model = SimpleNamespace(training=True)
        self._logs = {"advantages": deque(maxlen=8)}
        self.prm_shuffle_seed = 285
        self.process_audit_path = audit_path


class TrainerTest(unittest.TestCase):
    def test_injected_advantage_survives_reordered_microbatch(self):
        with TemporaryDirectory() as temp:
            trainer = FakeProcessTrainer(Path(temp) / "audit.jsonl")
            output = trainer._generate_and_score_completions([])
            self.assertEqual(list(trainer._logs["advantages"]), output["advantages"].tolist())
            order = [4, 3, 0]
            microbatch = {key: value[order] for key, value in output.items()}
            loss_values = trainer._compute_loss(trainer.model, microbatch)
            self.assertTrue(torch.equal(loss_values, output["advantages"][order]))
            microbatch["advantages"][0] += 0.5
            with self.assertRaisesRegex(RuntimeError, "changed before"):
                trainer._compute_loss(trainer.model, microbatch)
            microbatch["advantages"] = loss_values
            microbatch["completion_ids"] = microbatch["completion_ids"].flip(0)
            with self.assertRaisesRegex(RuntimeError, "alignment"):
                trainer._compute_loss(trainer.model, microbatch)

    def test_cpu_batch_order_validation(self):
        trainer = FakeProcessTrainer(Path("unused.jsonl"))
        original = FakeGRPO._generate_and_score_completions

        def reorder(trainer, inputs):
            output = original(trainer, inputs)
            output["completion_ids"] = output["completion_ids"].flip(0)
            return output

        with patch.object(FakeGRPO, "_generate_and_score_completions", reorder):
            with self.assertRaisesRegex(RuntimeError, "completion token alignment"):
                trainer._generate_and_score_completions([])
