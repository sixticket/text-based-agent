"""
train_cpt.py
Continual Pre-Training (CPT) for OLMo-3-1025-7B on nuclear domain data.

Method: Standard causal language modeling (next-token prediction, uniform loss).
Hardware: NCSA DeltaAI GH200 96GB HBM3e (single GPU).

Logs: All train/eval losses saved to logs/ for paper figures.
"""

import os
import json
import csv
import time
import torch
from datetime import datetime
from pathlib import Path
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForLanguageModeling,
)

# ——— Config ———
WORK_ROOT = os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
OUTPUT_ROOT = os.environ.get("TBA_OUTPUT_ROOT", WORK_ROOT)
MODEL_NAME = f"{WORK_ROOT}/olmo3_7b/model_weights"
DATASET_DIR = f"{WORK_ROOT}/train_data/cpt_dataset"
OUTPUT_DIR = f"{OUTPUT_ROOT}/trained_model"
LOG_DIR = f"{OUTPUT_ROOT}/logs/nuclear_cpt"

# Training hyperparams
MAX_SEQ_LEN = 2048
BATCH_SIZE = 2
GRAD_ACCUM = 8           # effective batch = 2 * 8 = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 2
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
SAVE_STEPS = 50          # checkpoint every 50 steps
LOGGING_STEPS = 1        # train loss every single step
EVAL_STEPS = 50          # eval loss every 50 steps
SEED = 42

DTYPE = torch.bfloat16


# ——— Logging Callback ———
class LossLoggerCallback(TrainerCallback):
    """
    Record every train_loss and eval_loss to CSV + JSON.
    Produces:
      logs/cpt_train_log.csv   — step, epoch, train_loss, lr, timestamp
      logs/cpt_eval_log.csv    — step, epoch, eval_loss, timestamp
      logs/cpt_summary.json    — hyperparams + final metrics
    """

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.train_log_path = self.log_dir / "cpt_train_log.csv"
        self.eval_log_path = self.log_dir / "cpt_eval_log.csv"
        self.start_time = None

        # Initialize CSVs with headers
        with open(self.train_log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "epoch", "train_loss", "learning_rate", "elapsed_s", "timestamp"])

        with open(self.eval_log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "epoch", "eval_loss", "elapsed_s", "timestamp"])

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        # Keep an exact final-step checkpoint even when max_steps is not a
        # multiple of eval_steps/save_steps. With save_total_limit=2,
        # Transformers retains the best checkpoint and this latest one.
        if state.global_step >= state.max_steps:
            control.should_evaluate = True
            control.should_save = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        elapsed = time.time() - self.start_time if self.start_time else 0
        now = datetime.now().isoformat()

        # Train loss
        if "loss" in logs:
            with open(self.train_log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    state.global_step,
                    round(state.epoch, 4),
                    round(logs["loss"], 6),
                    logs.get("learning_rate", ""),
                    round(elapsed, 1),
                    now,
                ])

        # Eval loss
        if "eval_loss" in logs:
            with open(self.eval_log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    state.global_step,
                    round(state.epoch, 4),
                    round(logs["eval_loss"], 6),
                    round(elapsed, 1),
                    now,
                ])

    def on_train_end(self, args, state, control, **kwargs):
        train_rows = sum(1 for _ in open(self.train_log_path)) - 1
        eval_rows = sum(1 for _ in open(self.eval_log_path)) - 1

        print(f"\n  Loss logs saved:")
        print(f"    {self.train_log_path}  ({train_rows} entries)")
        print(f"    {self.eval_log_path}  ({eval_rows} entries)")

    def save_summary(self, train_result, trainer):
        """Call after training to save full experiment summary."""
        summary = {
            "experiment": "CPT",
            "timestamp": datetime.now().isoformat(),
            "model": MODEL_NAME,
            "hyperparameters": {
                "max_seq_len": MAX_SEQ_LEN,
                "batch_size": BATCH_SIZE,
                "grad_accum": GRAD_ACCUM,
                "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
                "learning_rate": LEARNING_RATE,
                "num_epochs": NUM_EPOCHS,
                "warmup_ratio": WARMUP_RATIO,
                "weight_decay": WEIGHT_DECAY,
                "lr_scheduler": "cosine",
                "optimizer": "adamw_torch",
                "precision": "bf16",
                "seed": SEED,
            },
            "dataset": {
                "train_chunks": len(trainer.train_dataset),
                "val_chunks": len(trainer.eval_dataset),
            },
            "results": {
                "train_loss": round(train_result.metrics.get("train_loss", 0), 6),
                "train_runtime_s": round(train_result.metrics.get("train_runtime", 0), 1),
                "train_samples_per_sec": round(train_result.metrics.get("train_samples_per_second", 0), 2),
                "total_steps": train_result.global_step,
            },
        }

        summary_path = self.log_dir / "cpt_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"    {summary_path}")


def tokenize_and_pack(dataset, tokenizer, max_len):
    """
    Tokenize and pack sequences for efficient CPT.
    Concatenates all text, then chunks into max_len blocks.
    """
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=False,
            add_special_tokens=True,
        )

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    def pack_fn(examples):
        all_ids = []
        for ids in examples["input_ids"]:
            all_ids.extend(ids)
            all_ids.append(tokenizer.eos_token_id)

        chunks = []
        for i in range(0, len(all_ids) - max_len, max_len):
            chunks.append(all_ids[i : i + max_len])

        return {"input_ids": chunks}

    packed = tokenized.map(
        pack_fn,
        batched=True,
        batch_size=len(tokenized),
        remove_columns=tokenized.column_names,
        desc="Packing",
    )

    return packed


def main():
    print("=" * 60)
    print("CPT: Continual Pre-Training for Nuclear Domain Adaptation")
    print("=" * 60)

    # ——— Load tokenizer ———
    print(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ——— Load dataset ———
    print(f"Loading dataset: {DATASET_DIR}")
    dataset = load_from_disk(DATASET_DIR)
    print(f"  Train: {len(dataset['train'])}, Val: {len(dataset['validation'])}")

    # ——— Tokenize & Pack ———
    print(f"\nTokenizing & packing (max_len={MAX_SEQ_LEN})...")
    train_packed = tokenize_and_pack(dataset["train"], tokenizer, MAX_SEQ_LEN)
    val_packed = tokenize_and_pack(dataset["validation"], tokenizer, MAX_SEQ_LEN)
    print(f"  Train chunks: {len(train_packed)}, Val chunks: {len(val_packed)}")

    # ——— Load model ———
    print(f"\nLoading model: {MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=DTYPE,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.gradient_checkpointing_enable()
    print(f"  Parameters: {model.num_parameters():,}")
    print(f"  dtype: {DTYPE}")

    # ——— Data Collator ———
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # ——— Training Args ———
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,

        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,

        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        optim="adamw_torch",

        bf16=True,
        bf16_full_eval=True,

        logging_steps=LOGGING_STEPS,       # train loss every step
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,             # eval loss every 50 steps
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        seed=SEED,
        dataloader_num_workers=4,
        report_to="none",
        gradient_checkpointing=True,
    )

    # ——— Loss Logger ———
    loss_logger = LossLoggerCallback(LOG_DIR)

    # ——— Trainer ———
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_packed,
        eval_dataset=val_packed,
        data_collator=data_collator,
        callbacks=[loss_logger],
    )

    # ——— Train ———
    print("\nStarting CPT...")
    train_result = trainer.train()
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError(
            "best_model_checkpoint was not recorded; the final export would "
            "silently contain end-of-training weights instead of the best "
            "checkpoint. Aborting before save."
        )
    print(f"Exporting best checkpoint: {trainer.state.best_model_checkpoint}")

    # ——— Save model ———
    final_dir = os.path.join(OUTPUT_DIR, "final")
    print(f"\nSaving final model to {final_dir}...")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    # ——— Save experiment summary ———
    loss_logger.save_summary(train_result, trainer)

    metrics = train_result.metrics
    print(f"\n{'=' * 60}")
    print(f"CPT Complete!")
    print(f"  Train loss:    {metrics.get('train_loss', 'N/A'):.4f}")
    print(f"  Train runtime: {metrics.get('train_runtime', 0):.1f}s")
    print(f"  Total steps:   {train_result.global_step}")
    print(f"  Model saved:   {final_dir}/")
    print(f"  Logs saved:    {LOG_DIR}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
