#!/usr/bin/env python3
"""Supervised fine-tuning with input masking and numerical double loss."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training_retention import BestOnlyCallback, publish_best

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_common import (  # noqa: E402
    CompletionDataset,
    DoubleLossTrainer,
    LossLogger,
    hydro_work_root,
    numerical_token_ids,
)


MAX_SEQ_LEN = 2048
BATCH_SIZE = 4
GRAD_ACCUM = 4
LEARNING_RATE = 1e-5
NUM_EPOCHS = 3
NUM_WEIGHT = 2.0
SEED = 42


def main() -> None:
    root = hydro_work_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=root / "trained_model" / "hydro" / "cpt" / "final"
    )
    parser.add_argument(
        "--dataset", type=Path, default=root / "train_data" / "hydro_sft_dataset"
    )
    parser.add_argument(
        "--output", type=Path, default=root / "trained_model" / "hydro" / "sft"
    )
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    raw = load_from_disk(args.dataset)
    print(f"Dataset: train={len(raw['train'])}, validation={len(raw['validation'])}")
    if len(raw["train"]) != 8_000 or len(raw["validation"]) != 2_000:
        raise RuntimeError("SFT source split must be exactly 8000/2000")
    if any(
        "[Micro-Hydro Generator]" not in text
        for text in raw["train"]["input_text"][:20]
    ):
        raise RuntimeError("domain tag missing from SFT input")
    if args.validate_only:
        for split in ("train", "validation"):
            for item in raw[split]:
                if "Pump PWM:" not in item["output_text"]:
                    raise RuntimeError(f"required PWM label missing in {split} id={item['id']}")
        print("SFT dataset validation passed; model was not loaded.")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_data = CompletionDataset(raw["train"], tokenizer, MAX_SEQ_LEN)
    val_data = CompletionDataset(raw["validation"], tokenizer, MAX_SEQ_LEN)
    num_ids = numerical_token_ids(tokenizer)
    if BATCH_SIZE * GRAD_ACCUM != 16:
        raise RuntimeError("SFT effective batch must remain 16 for comparison.")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    # CPT->SFT and SFT-only can run concurrently. Keep their CSVs/summaries
    # in distinct stage directories, just like their model outputs.
    logger = LossLogger(root / "logs" / args.output.name, "sft_hydro")
    training_args = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=True,
        bf16_full_eval=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=1,
        save_only_model=True,
        eval_strategy="steps",
        eval_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
        dataloader_num_workers=4,
        report_to="none",
        gradient_checkpointing=True,
        remove_unused_columns=False,
    )
    trainer = DoubleLossTrainer(
        num_token_ids=num_ids,
        num_weight=NUM_WEIGHT,
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        callbacks=[logger, BestOnlyCallback()],
    )
    result = trainer.train()
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError("best_model_checkpoint was not recorded; refusing final export")
    print(f"Exporting best checkpoint: {trainer.state.best_model_checkpoint}")
    final_dir = args.output / "final"
    publish_best(trainer, tokenizer, final_dir)
    logger.save_summary(
        "sft_hydro",
        {
            "experiment": "SFT_hydro_double_loss",
            "timestamp": datetime.now().isoformat(),
            "initial_model": str(args.model),
            "dataset": str(args.dataset),
            "train_records": len(train_data),
            "validation_records": len(val_data),
            "numerical_loss_weight": NUM_WEIGHT,
            "numerical_token_count": len(num_ids),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric": trainer.state.best_metric,
            "best_global_step": trainer.state.best_global_step,
            "train_metrics": result.metrics,
        },
    )
    print(f"Saved SFT model: {final_dir}")


if __name__ == "__main__":
    main()
