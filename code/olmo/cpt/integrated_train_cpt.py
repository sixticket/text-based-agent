"""
Configurable Continual Pre-Training (CPT) for OLMo-3-1025-7B.

The active experiment uses this implementation for the balanced three-domain
Nuclear + Gas + Hydro run. Dataset paths and the expected domain/count contract
are supplied by the Slurm wrapper.

Method: Standard causal language modeling (next-token prediction, uniform loss).
Hardware: NCSA DeltaAI GH200 96GB HBM3e (single GPU).
"""

import os
import json
import csv
import time
import torch
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training_retention import BestOnlyCallback, publish_best
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    default_data_collator,
)

# ——— Config ———
WORK_ROOT = os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
OUTPUT_ROOT = os.environ.get("TBA_OUTPUT_ROOT", WORK_ROOT)
MODEL_NAME = os.environ.get("TBA_CPT_MODEL", f"{WORK_ROOT}/olmo3_7b/model_weights")
DATASET_DIR = os.environ.get(
    "TBA_CPT_DATASET_DIR", f"{WORK_ROOT}/train_data/integrated_cpt_dataset"
)
OUTPUT_DIR = os.environ.get(
    "TBA_CPT_OUTPUT_DIR", f"{OUTPUT_ROOT}/trained_model/integrated"
)
LOG_DIR = os.environ.get("TBA_CPT_LOG_DIR", f"{OUTPUT_ROOT}/logs/integrated_cpt")
EXPERIMENT_NAME = os.environ.get("TBA_EXPERIMENT_NAME", "CPT_integrated")
DOMAINS = [
    domain.strip()
    for domain in os.environ.get("TBA_DOMAINS", "").split(",")
    if domain.strip()
]
EXPECTED_TRAIN = int(os.environ.get("TBA_EXPECTED_TRAIN", "0"))
EXPECTED_VALIDATION = int(os.environ.get("TBA_EXPECTED_VALIDATION", "0"))
EXPECTED_PER_DOMAIN_TRAIN = int(
    os.environ.get("TBA_EXPECTED_PER_DOMAIN_TRAIN", "0")
)
EXPECTED_PER_DOMAIN_VALIDATION = int(
    os.environ.get("TBA_EXPECTED_PER_DOMAIN_VALIDATION", "0")
)

# Training hyperparams
MAX_SEQ_LEN = 2048
BATCH_SIZE = 2
GRAD_ACCUM = 8           # effective batch = 2 * 8 = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 2
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
SAVE_STEPS = 50
LOGGING_STEPS = 1
EVAL_STEPS = 50
SEED = 42

DTYPE = torch.bfloat16


# ——— Logging Callback ———
class LossLoggerCallback(TrainerCallback):

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.train_log_path = self.log_dir / "cpt_integrated_train_log.csv"
        self.eval_log_path = self.log_dir / "cpt_integrated_eval_log.csv"
        self.start_time = None

        with open(self.train_log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "epoch", "train_loss", "learning_rate", "elapsed_s", "timestamp"])
        with open(self.eval_log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "epoch", "eval_loss", "elapsed_s", "timestamp"])

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= state.max_steps:
            control.should_evaluate = True
            control.should_save = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        elapsed = time.time() - self.start_time if self.start_time else 0
        now = datetime.now().isoformat()

        if "loss" in logs:
            with open(self.train_log_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    state.global_step, round(state.epoch, 4),
                    round(logs["loss"], 6), logs.get("learning_rate", ""),
                    round(elapsed, 1), now,
                ])
        if "eval_loss" in logs:
            with open(self.eval_log_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    state.global_step, round(state.epoch, 4),
                    round(logs["eval_loss"], 6), round(elapsed, 1), now,
                ])

    def on_train_end(self, args, state, control, **kwargs):
        train_rows = sum(1 for _ in open(self.train_log_path)) - 1
        eval_rows = sum(1 for _ in open(self.eval_log_path)) - 1
        print(f"\n  Loss logs saved:")
        print(f"    {self.train_log_path}  ({train_rows} entries)")
        print(f"    {self.eval_log_path}  ({eval_rows} entries)")

    def save_summary(self, train_result, trainer):
        summary = {
            "experiment": EXPERIMENT_NAME,
            "domains": DOMAINS,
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
                "best_model_checkpoint": trainer.state.best_model_checkpoint,
                "best_metric": trainer.state.best_metric,
                "best_global_step": trainer.state.best_global_step,
            },
        }
        summary_path = self.log_dir / "cpt_integrated_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"    {summary_path}")


def tokenize_and_pack(dataset, tokenizer, max_len):
    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=False, add_special_tokens=True)

    tokenized = dataset.map(
        tokenize_fn, batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    def pack_fn(examples):
        all_ids = []
        for ids in examples["input_ids"]:
            all_ids.extend(ids)
            all_ids.append(tokenizer.eos_token_id)
        chunks = []
        for i in range(0, len(all_ids) - max_len + 1, max_len):
            chunks.append(all_ids[i : i + max_len])
        return {"input_ids": chunks, "labels": [chunk.copy() for chunk in chunks]}

    packed = tokenized.map(
        pack_fn, batched=True, batch_size=len(tokenized),
        remove_columns=tokenized.column_names,
        desc="Packing",
    )
    return packed


def main():
    if not DOMAINS or not all(
        (
            EXPECTED_TRAIN,
            EXPECTED_VALIDATION,
            EXPECTED_PER_DOMAIN_TRAIN,
            EXPECTED_PER_DOMAIN_VALIDATION,
        )
    ):
        raise RuntimeError(
            "active CPT requires explicit TBA_DOMAINS and expected-count environment variables"
        )
    print("=" * 60)
    print(f"CPT: {EXPERIMENT_NAME}")
    print(f"     Domains: {', '.join(DOMAINS)}")
    print("=" * 60)

    output_path = Path(OUTPUT_DIR)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    print(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading dataset: {DATASET_DIR}")
    dataset = load_from_disk(DATASET_DIR)
    print(f"  Train: {len(dataset['train'])}, Val: {len(dataset['validation'])}")

    split_counts = {}
    for split_name in ["train", "validation"]:
        counts = {
            domain: sum(1 for item in dataset[split_name] if item["domain"] == domain)
            for domain in sorted(set(dataset[split_name]["domain"]))
        }
        split_counts[split_name] = counts
        print(f"  {split_name}: {counts}")

    if set(split_counts["train"]) != set(DOMAINS) or set(
        split_counts["validation"]
    ) != set(DOMAINS):
        raise RuntimeError(
            f"dataset domains {split_counts} do not match expected domains {DOMAINS}"
        )
    expected_totals = {
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
    }
    expected_per_domain = {
        "train": EXPECTED_PER_DOMAIN_TRAIN,
        "validation": EXPECTED_PER_DOMAIN_VALIDATION,
    }
    for split_name in ("train", "validation"):
        if expected_totals[split_name] and len(dataset[split_name]) != expected_totals[split_name]:
            raise RuntimeError(
                f"{split_name} has {len(dataset[split_name])} records; "
                f"expected {expected_totals[split_name]}"
            )
        if expected_per_domain[split_name] and any(
            count != expected_per_domain[split_name]
            for count in split_counts[split_name].values()
        ):
            raise RuntimeError(
                f"{split_name} is not balanced at "
                f"{expected_per_domain[split_name]} records/domain: "
                f"{split_counts[split_name]}"
            )

    print(f"\nShuffling & packing (max_len={MAX_SEQ_LEN})...")
    train_shuffled = dataset["train"].shuffle(seed=SEED)
    val_shuffled = dataset["validation"].shuffle(seed=SEED)

    train_packed = tokenize_and_pack(train_shuffled, tokenizer, MAX_SEQ_LEN)
    val_packed = tokenize_and_pack(val_shuffled, tokenizer, MAX_SEQ_LEN)
    print(f"  Train chunks: {len(train_packed)}, Val chunks: {len(val_packed)}")

    print(f"\nLoading model: {MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=DTYPE, trust_remote_code=True, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    print(f"  Parameters: {model.num_parameters():,}")
    print(f"  dtype: {DTYPE}")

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
        logging_steps=LOGGING_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=1,
        save_only_model=True,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
        dataloader_num_workers=4,
        report_to="none",
        gradient_checkpointing=True,
    )

    loss_logger = LossLoggerCallback(LOG_DIR)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_packed,
        eval_dataset=val_packed,
        data_collator=default_data_collator,
        callbacks=[loss_logger, BestOnlyCallback()],
    )

    print("\nStarting integrated CPT...")
    train_result = trainer.train()
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError(
            "best_model_checkpoint was not recorded; the final export would "
            "silently contain end-of-training weights instead of the best "
            "checkpoint. Aborting before save."
        )
    print(f"Exporting best checkpoint: {trainer.state.best_model_checkpoint}")

    final_dir = os.path.join(OUTPUT_DIR, "final")
    print(f"\nSaving final model to {final_dir}...")
    publish_best(trainer, tokenizer, final_dir)
    loss_logger.save_summary(train_result, trainer)

    metrics = train_result.metrics
    print(f"\n{'=' * 60}")
    print(f"Integrated CPT Complete!")
    print(f"  Train loss:    {metrics.get('train_loss', 'N/A'):.4f}")
    print(f"  Train runtime: {metrics.get('train_runtime', 0):.1f}s")
    print(f"  Total steps:   {train_result.global_step}")
    print(f"  Model saved:   {final_dir}/")
    print(f"  Logs saved:    {LOG_DIR}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
