"""
Configurable supervised fine-tuning for OLMo-3-1025-7B.

The same implementation is used for the active single-domain and balanced
three-domain SFT-only/CPT+SFT comparisons. The Slurm wrapper selects the base
or CPT model while preserving every other SFT setting.

Key features:
  1. Input masking: loss only on output tokens (domain tag + power masked)
  2. Double loss: 2x weight on numerical tokens for parameter precision
  3. No packing: individual samples
  4. Both domains mixed — model uses [Domain Tag] to route reasoning

Hardware: NCSA DeltaAI GH200 96GB HBM3e (single GPU).
"""

import os
import json
import csv
import time
import torch
import torch.nn.functional as F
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
)

# ——— Config ———
# Everything (base weights, CPT checkpoints, datasets, new outputs) lives
# under one workspace; TBA_DATA_ROOT can still point elsewhere if needed.
WORK_ROOT = os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
DATA_ROOT = os.environ.get("TBA_DATA_ROOT", WORK_ROOT)
OUTPUT_ROOT = os.environ.get("TBA_OUTPUT_ROOT", WORK_ROOT)
MODEL_NAME = os.environ.get(
    "TBA_SFT_MODEL", f"{DATA_ROOT}/trained_model/integrated/final"
)
DATASET_DIR = os.environ.get(
    "TBA_SFT_DATASET_DIR", f"{DATA_ROOT}/train_data/integrated_sft_dataset"
)
OUTPUT_DIR = os.environ.get(
    "TBA_SFT_OUTPUT_DIR", f"{OUTPUT_ROOT}/trained_model/integrated/sft"
)
LOG_DIR = os.environ.get("TBA_SFT_LOG_DIR", f"{OUTPUT_ROOT}/logs/integrated_sft")
EXPERIMENT_NAME = os.environ.get("TBA_EXPERIMENT_NAME", "SFT_integrated")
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
BATCH_SIZE = 4
GRAD_ACCUM = 4           # effective batch = 4 * 4 = 16
LEARNING_RATE = 1e-5
NUM_EPOCHS = 3
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
SAVE_STEPS = 50
LOGGING_STEPS = 1
EVAL_STEPS = 50
SEED = 42
NUM_WEIGHT = 2.0

DTYPE = torch.bfloat16


# ——— Numerical Token Detection ———
def get_numerical_token_ids(tokenizer):
    num_ids = set()
    for token, idx in tokenizer.get_vocab().items():
        clean = token.replace('Ġ', '').replace('▁', '').replace('Ã', '').strip()
        if not clean:
            continue
        if all(c in '0123456789.-' for c in clean) and any(c in '0123456789' for c in clean):
            num_ids.add(idx)
    return num_ids


# ——— SFT Dataset with Input Masking ———
class SFTDataset(torch.utils.data.Dataset):

    def __init__(self, dataset, tokenizer, max_len):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_len = max_len

        for item in dataset:
            input_ids, labels, active_len = self._process(item["input_text"], item["output_text"])
            self.samples.append({"input_ids": input_ids, "labels": labels, "active_len": active_len})

    def _process(self, input_text, output_text):
        input_enc = self.tokenizer(
            input_text, add_special_tokens=True, truncation=False
        )
        output_enc = self.tokenizer(
            output_text, add_special_tokens=False, truncation=False
        )

        # Append EOS so the model learns to terminate the response
        output_ids = output_enc["input_ids"] + [self.tokenizer.eos_token_id]
        input_ids = input_enc["input_ids"] + output_ids
        if len(input_ids) > self.max_len:
            raise ValueError(
                f"SFT sample needs {len(input_ids)} tokens; max_len={self.max_len}. "
                "Refusing to truncate a supervised answer."
            )

        input_len = len(input_enc["input_ids"])
        labels = [-100] * input_len + output_ids

        active_len = len(input_ids)
        pad_len = self.max_len - active_len
        input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_len
        labels = labels + [-100] * pad_len

        return input_ids, labels, active_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        return {
            "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(
                [1] * item["active_len"]
                + [0] * (len(item["input_ids"]) - item["active_len"]),
                dtype=torch.long,
            ),
            "labels": torch.tensor(item["labels"], dtype=torch.long),
        }


# ——— Custom Trainer with Double Loss ———
class DoubleLossTrainer(Trainer):

    def __init__(self, num_token_ids, num_weight=2.0, **kwargs):
        super().__init__(**kwargs)
        self.num_token_ids = num_token_ids
        self.num_weight = num_weight

        vocab_size = kwargs["model"].config.vocab_size
        self._num_mask = torch.zeros(vocab_size, dtype=torch.bool)
        for nid in num_token_ids:
            if nid < vocab_size:
                self._num_mask[nid] = True

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        flat_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_labels = shift_labels.view(-1)

        loss_per_token = F.cross_entropy(
            flat_logits, flat_labels, reduction="none", ignore_index=-100
        )

        valid_mask = flat_labels != -100
        safe_labels = flat_labels.clamp(min=0)
        num_mask = self._num_mask.to(safe_labels.device)
        is_num = num_mask[safe_labels] & valid_mask

        weights = torch.ones_like(loss_per_token)
        weights[is_num] = self.num_weight

        weighted_loss = (loss_per_token * weights * valid_mask).sum()
        weighted_loss = weighted_loss / (weights * valid_mask).sum()

        return (weighted_loss, outputs) if return_outputs else weighted_loss


# ——— Logging Callback ———
class LossLoggerCallback(TrainerCallback):

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.train_log_path = self.log_dir / "sft_integrated_train_log.csv"
        self.eval_log_path = self.log_dir / "sft_integrated_eval_log.csv"
        self.start_time = None

        if not self.train_log_path.exists():
            with open(self.train_log_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["step", "epoch", "train_loss", "learning_rate", "elapsed_s", "timestamp"]
                )
        if not self.eval_log_path.exists():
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

    def save_summary(self, train_result, trainer, num_token_count):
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
                "numerical_loss_weight": NUM_WEIGHT,
                "numerical_token_count": num_token_count,
            },
            "dataset": {
                "train_samples": len(trainer.train_dataset),
                "val_samples": len(trainer.eval_dataset),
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
        summary_path = self.log_dir / "sft_integrated_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"    {summary_path}")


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
            "active SFT requires explicit TBA_DOMAINS and expected-count environment variables"
        )
    print("=" * 60)
    print(f"SFT: {EXPERIMENT_NAME}")
    print(f"     Domains: {', '.join(DOMAINS)}")
    print("=" * 60)

    output_path = Path(OUTPUT_DIR)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    print(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    num_token_ids = get_numerical_token_ids(tokenizer)
    print(f"  Numerical token IDs found: {len(num_token_ids)}")
    examples = sorted(list(num_token_ids))[:20]
    example_tokens = [tokenizer.decode([tid]) for tid in examples]
    print(f"  Examples: {example_tokens}")

    print(f"\nLoading dataset: {DATASET_DIR}")
    raw_dataset = load_from_disk(DATASET_DIR)
    print(f"  Train: {len(raw_dataset['train'])}, Val: {len(raw_dataset['validation'])}")

    split_counts = {}
    for split_name in ["train", "validation"]:
        if "domain" in raw_dataset[split_name].column_names:
            counts = {
                domain: raw_dataset[split_name]["domain"].count(domain)
                for domain in sorted(set(raw_dataset[split_name]["domain"]))
            }
        elif len(DOMAINS) == 1:
            # Historical single-domain datasets predate the explicit domain
            # column. Their identity is fixed by the wrapper and split manifest.
            counts = {DOMAINS[0]: len(raw_dataset[split_name])}
        else:
            raise RuntimeError(
                f"{split_name} has no domain column for multi-domain run {DOMAINS}"
            )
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
        if expected_totals[split_name] and len(raw_dataset[split_name]) != expected_totals[split_name]:
            raise RuntimeError(
                f"{split_name} has {len(raw_dataset[split_name])} records; "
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

    print(f"\nTokenizing with input masking (max_len={MAX_SEQ_LEN})...")
    train_dataset = SFTDataset(raw_dataset["train"], tokenizer, MAX_SEQ_LEN)
    val_dataset = SFTDataset(raw_dataset["validation"], tokenizer, MAX_SEQ_LEN)

    first = train_dataset[0]
    n_masked = (first["labels"] == -100).sum().item()
    n_active = (first["labels"] != -100).sum().item()
    print(f"  First sample: {n_masked} masked (input+pad), {n_active} active (output)")

    print(f"\nLoading model: {MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=DTYPE, trust_remote_code=True, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    print(f"  Parameters: {model.num_parameters():,}")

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
        remove_unused_columns=False,
    )

    loss_logger = LossLoggerCallback(LOG_DIR)
    trainer = DoubleLossTrainer(
        num_token_ids=num_token_ids,
        num_weight=NUM_WEIGHT,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[loss_logger, BestOnlyCallback()],
    )

    print("\nStarting integrated SFT...")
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
    loss_logger.save_summary(train_result, trainer, len(num_token_ids))

    metrics = train_result.metrics
    print(f"\n{'=' * 60}")
    print(f"Integrated SFT Complete!")
    print(f"  Train loss:    {metrics.get('train_loss', 'N/A'):.4f}")
    print(f"  Train runtime: {metrics.get('train_runtime', 0):.1f}s")
    print(f"  Total steps:   {train_result.global_step}")
    print(f"  Model saved:   {final_dir}/")
    print(f"  Logs saved:    {LOG_DIR}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
