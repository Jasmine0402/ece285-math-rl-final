# C-bounded PRM score shuffle control

This control tests whether attaching each PRM score to its original answer helps training. It uses the existing C-bounded outcome advantage and correct-only centered process term. The shuffled arm uses a uniform permutation within each prompt group's correct answers, with identity permutations allowed. For a fixed batch this preserves the outcome advantage and exactly the same process corrections, including their magnitudes. It changes only which correct answer receives each correction.

The shuffle uses an explicit seed together with the optimizer step, question ID, and group position. A replay from the same batch and step gives the same assignment. The trainer logs the source row for every assigned score, so equal scores and identity draws can be inspected. The shuffle also breaks any association between length or format and the scores. Comparing the two arms therefore cannot isolate mathematical reasoning quality.

## Replay saved rollouts

```bash
python -m experiments.prm_shuffle_control.replay /path/to/rollouts.jsonl --seed 285
```

Use the original C-bounded reward ledger in generation order, with the fields `optimizer_step_before_update`, `problem_id`, `outcome_reward`, `min_score`, and `valid_for_process_reward`. The replay checks the per-group process multiset and the sign of the advantage for wrong answers. It counts groups where a nonzero correction could move and groups where a correction actually changed. The project's shared repository excludes the original ledger.

## Use in the training environment

`trainer.trainer_class()` returns a TRL 0.23.1 GRPO trainer for the existing single-device, group-of-eight setup. Pass the existing configured reward ledger as `ledger`, a fresh local JSONL path as `audit_path`, and `prm_shuffle_seed=None` for the original assignment or an integer for the control. The adapter supplies the ledger's reward callback and installs the final advantage before TRL shuffles and splits the batch for the loss. The existing project evaluation script remains the entry point for checkpoint evaluation.

For a paired comparison, use the same starting policy, frozen PRM, data order, and evaluation protocol in both arms. Record the seed and compare at the same optimizer step and generation budget. The paired GPU experiment is still pending.
