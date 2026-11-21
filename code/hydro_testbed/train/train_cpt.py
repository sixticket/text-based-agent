#!/usr/bin/env python3
"""Continual pre-training of OLMo-3-1025-7B on Hydro reasoning text."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training_retention import BestOnlyCallback, publish_best

import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    default_data_collator,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_common import LossLogger, base_model_path, hydro_work_root  # noqa: E402


MAX_SEQ_LEN = 2048
BATCH_SIZE = 2
GRAD_ACCUM = 8
LEARNING_RATE = 2e-5
NUM_EPOCHS = 2
SEED = 42


def tokenize_and_pack(dataset, tokenizer, max_length: int):
    tokenized = dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=False, add_special_tokens=True),
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    def pack(batch):
        joined: list[int] = []
        for input_ids in batch["input_ids"]:
            joined.extend(input_ids)
            joined.append(tokenizer.eos_token_id)
        chunks = [
            joined[offset : offset + max_length]
            for offset in range(0, len(joined) - max_length + 1, max_length)
        ]
        return {"input_ids": chunks, "labels": [chunk.copy() for chunk in chunks]}

    return tokenized.map(
        pack,
        batched=True,
        batch_size=len(tokenized),
        remove_columns=tokenized.column_names,
        desc="Packing",
    )


def main() -> None:
    root = hydro_work_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=base_model_path())
    parser.add_argument(
        "--dataset", type=Path, default=root / "train_data" / "hydro_cpt_dataset"
    )
    parser.add_argument("--output", type=Path, default=root / "trained_model" / "hydro" / "cpt")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    dataset = load_from_disk(args.dataset)
    print(f"Dataset: train={len(dataset['train'])}, validation={len(dataset['validation'])}")
    if len(dataset["train"]) != 8_000 or len(dataset["validation"]) != 2_000:
        raise RuntimeError("CPT source split must be exactly 8000/2000")
    if any("[Micro-Hydro Generator]" not in text for text in dataset["train"]["text"][:20]):
        raise RuntimeError("domain tag missing from CPT samples")
    if args.validate_only:
        print("CPT dataset validation passed; model was not loaded.")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_data = tokenize_and_pack(
        dataset["train"].shuffle(seed=SEED), tokenizer, MAX_SEQ_LEN
    )
    val_data = tokenize_and_pack(
        dataset["validation"].shuffle(seed=SEED), tokenizer, MAX_SEQ_LEN
    )
    if len(train_data) == 0 or len(val_data) == 0:
        raise RuntimeError("CPT packing produced an empty split")
    if BATCH_SIZE * GRAD_ACCUM != 16:
        raise RuntimeError("CPT effective batch must remain 16 for comparison.")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    logger = LossLogger(root / "logs" / "cpt", "cpt_hydro")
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
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=default_data_collator,
        callbacks=[logger, BestOnlyCallback()],
    )
    result = trainer.train()
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError("best_model_checkpoint was not recorded; refusing final export")
    print(f"Exporting best checkpoint: {trainer.state.best_model_checkpoint}")
    final_dir = args.output / "final"
    publish_best(trainer, tokenizer, final_dir)
    logger.save_summary(
        "cpt_hydro",
        {
            "experiment": "CPT_hydro",
            "timestamp": datetime.now().isoformat(),
            "base_model": str(args.model),
            "dataset": str(args.dataset),
            "train_chunks": len(train_data),
            "validation_chunks": len(val_data),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric": trainer.state.best_metric,
            "best_global_step": trainer.state.best_global_step,
            "train_metrics": result.metrics,
        },
    )
    print(f"Saved CPT model: {final_dir}")


if __name__ == "__main__":
    main()
