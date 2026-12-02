"""Generate one C-bounded control batch and compute a loss with zero updates."""

import argparse
from dataclasses import fields
import json
import os
from pathlib import Path
import sys

import torch

from .signals import GROUP_SIZE, components_from_rows
from .trainer import trainer_class

EXPERIMENTS = {
    17: "ABC_seed17_resumed_V1_20261104",
    42: "AC_seed42_V1_20261106",
}


def read(path):
    return json.loads(path.read_text())


def run(root, output, training_seed, shuffle_seed):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one visible CUDA device in the original training environment")
    if os.environ.get("VLLM_USE_V1") != "1":
        raise RuntimeError("Set VLLM_USE_V1=1 to match the archived C-bounded runs")

    run_name = EXPERIMENTS[training_seed]
    arm = root / "runs" / run_name / "C_bounded"
    checkpoint = arm / "checkpoint-288"
    if not checkpoint.is_dir():
        checkpoint = arm / "milestones/checkpoint-288"
    contract = read(checkpoint / "pilot_checkpoint.json")
    step = contract["global_step"]
    if step != 288:
        raise ValueError("Expected the completed C-bounded checkpoint at step 288")
    schedule = read(root / "audits" / run_name / "preflight.json")["first_epoch_question_groups"]
    questions = schedule[step]
    if len(questions) != 4 or len(set(questions)) != 4:
        raise ValueError("Expected four distinct questions from the existing training schedule")
    with (root / "data/prepared/train.jsonl").open() as stream:
        examples = {row["problem_id"]: row for row in (json.loads(line) for line in stream if line.strip())}
    prompts = [examples[question] for question in questions]
    assets = read(root / "receipts/assets.json")
    cfg = read(root / "training/baseline_config.json")
    units = read(root / "audits/reward_repair_v3_20261021/unit_metadata.json")

    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import GRPOConfig

    sys.path.insert(0, str(root / "experiments/c_bounded_integration_20261029_v2"))
    from c_prm import FrozenCScorer
    from c_rewards import RewardLedger

    # This file is produced locally by the team's previous training run.
    saved = torch.load(checkpoint / "training_args.bin", map_location="cpu", weights_only=False)
    settings = {field.name: getattr(saved, field.name) for field in fields(saved) if field.init}
    output.mkdir(parents=True, exist_ok=False)
    settings.update(output_dir=str(output), logging_dir=str(output / "logs"), report_to=[],
                    save_strategy="no", eval_strategy="no", generation_batch_size=None)
    args = GRPOConfig(**settings)
    set_seed(training_seed)
    tokenizer = AutoTokenizer.from_pretrained(assets["model_path"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        assets["model_path"], local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation=cfg["attention_implementation"],
    )
    base.config.use_cache = False
    actor = PeftModel.from_pretrained(base, checkpoint, is_trainable=True)
    ledger = RewardLedger(None, units)
    trainer = trainer_class()(
        model=actor, processing_class=tokenizer, train_dataset=Dataset.from_list(prompts), args=args,
        ledger=ledger, audit_path=output / "assignments.jsonl", prm_shuffle_seed=shuffle_seed,
    )
    scorer = FrozenCScorer(receipt_dir=output)
    ledger.scorer.frozen_scorer = scorer
    trainer.state.global_step = step
    trainer.current_gradient_accumulation_steps = args.gradient_accumulation_steps
    trainer.model.train()

    expanded = [dict(prompt) for prompt in prompts for _ in range(GROUP_SIZE)]
    with torch.no_grad():
        first = trainer._prepare_inputs(expanded)
        buffers = trainer._buffered_inputs
        if buffers is None or sum(len(batch["advantages"]) for batch in buffers) != len(expanded):
            raise RuntimeError("TRL did not buffer every row from the smoke batch")
        signals = components_from_rows(ledger.records, shuffle_seed=shuffle_seed)
        changed = (signals["process_component"] != signals["original_process_component"]).nonzero().flatten()
        changed_tags = set((changed + step * args.generation_batch_size).tolist())
        chosen = next(
            (batch for batch in buffers if changed_tags.intersection(batch["process_control_row"].tolist())),
            first,
        )
        loss = trainer.compute_loss(trainer.model, chosen)
    scorer.assert_frozen()
    if not torch.isfinite(loss) or trainer.optimizer is not None or trainer.state.global_step != step:
        raise RuntimeError("The no-update loss check failed")
    receipt = {
        "training_seed": training_seed,
        "shuffle_seed": shuffle_seed,
        "checkpoint_step": step,
        "generated_rows": len(ledger.records),
        "rows_with_changed_correction": len(changed_tags),
        "changed_correction_checked_at_loss": bool(changed_tags),
        "finite_loss": float(loss),
        "optimizer_updates": 0,
    }
    (output / "smoke_result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path, help="Original checkout with models and checkpoints")
    parser.add_argument("--output", required=True, type=Path, help="Fresh run directory for local audit outputs")
    parser.add_argument("--training-seed", type=int, choices=EXPERIMENTS, default=42)
    parser.add_argument("--shuffle-seed", type=int, default=285)
    args = parser.parse_args()
    receipt = run(args.source_root.resolve(), args.output.resolve(), args.training_seed, args.shuffle_seed)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
