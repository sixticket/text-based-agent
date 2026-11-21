"""Continual pre-training of Granite 4.2 8B on the integrated dataset."""

import csv
import json
import os
import sys
import time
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
    TrainerCallback,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from granite_config import (
    BASE_MODEL_DIR,
    CPT_DATASET_DIR,
    CPT_FINAL_DIR,
    CPT_OUTPUT_DIR,
    LOG_ROOT,
    MODEL_ID,
    MODEL_REVISION,
    require_dir,
)


MAX_SEQ_LEN = 2048
BATCH_SIZE = int(os.environ.get("GRANITE_CPT_BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.get("GRANITE_CPT_GRAD_ACCUM", "8"))
LEARNING_RATE = 2e-5
NUM_EPOCHS = 2
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
EVAL_STEPS = 50
SEED = 42
LOG_DIR = LOG_ROOT / "cpt"
EXPERIMENT_NAME = os.environ.get(
    "GRANITE_EXPERIMENT_NAME", "CPT_integrated_granite_4.2_8b"
)


class LossLogger(TrainerCallback):
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.enabled = int(os.environ.get("RANK", "0")) == 0
        self.train_path = log_dir / "cpt_granite_train_log.csv"
        self.eval_path = log_dir / "cpt_granite_eval_log.csv"
        self.start = 0.0
        if self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.train_path.write_text("step,epoch,train_loss,learning_rate,elapsed_s,timestamp\n")
            self.eval_path.write_text("step,epoch,eval_loss,elapsed_s,timestamp\n")

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= state.max_steps:
            control.should_evaluate = True
            control.should_save = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not self.enabled:
            return
        logs = logs or {}
        now = datetime.now().isoformat()
        elapsed = time.time() - self.start
        if "loss" in logs:
            with self.train_path.open("a", newline="") as handle:
                csv.writer(handle).writerow(
                    [state.global_step, state.epoch, logs["loss"], logs.get("learning_rate", ""), elapsed, now]
                )
        if "eval_loss" in logs:
            with self.eval_path.open("a", newline="") as handle:
                csv.writer(handle).writerow(
                    [state.global_step, state.epoch, logs["eval_loss"], elapsed, now]
                )


def tokenize_and_pack(dataset, tokenizer):
    tokenized = dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=False, add_special_tokens=True),
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    def pack(batch):
        all_ids: list[int] = []
        for ids in batch["input_ids"]:
            all_ids.extend(ids)
            all_ids.append(tokenizer.eos_token_id)
        chunks = [
            all_ids[start : start + MAX_SEQ_LEN]
            for start in range(0, len(all_ids) - MAX_SEQ_LEN + 1, MAX_SEQ_LEN)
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
    require_dir(BASE_MODEL_DIR, "downloaded Granite model")
    require_dir(CPT_DATASET_DIR, "CPT dataset")
    if CPT_OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {CPT_OUTPUT_DIR}")
    if BATCH_SIZE * GRAD_ACCUM != 16:
        raise ValueError("CPT effective batch must remain 16 for the OLMo comparison.")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = load_from_disk(CPT_DATASET_DIR)
    expected_train = int(os.environ.get("GRANITE_EXPECTED_TRAIN", "0"))
    expected_validation = int(os.environ.get("GRANITE_EXPECTED_VALIDATION", "0"))
    expected_per_domain_train = int(
        os.environ.get("GRANITE_EXPECTED_PER_DOMAIN_TRAIN", "0")
    )
    expected_per_domain_validation = int(
        os.environ.get("GRANITE_EXPECTED_PER_DOMAIN_VALIDATION", "0")
    )
    expected_domains = {
        value.strip()
        for value in os.environ.get("GRANITE_EXPECTED_DOMAINS", "").split(",")
        if value.strip()
    }
    if not expected_domains or not all(
        (
            expected_train,
            expected_validation,
            expected_per_domain_train,
            expected_per_domain_validation,
        )
    ):
        raise RuntimeError(
            "active Granite CPT requires explicit expected domains and counts"
        )
    for split_name, expected_total, expected_each in (
        ("train", expected_train, expected_per_domain_train),
        ("validation", expected_validation, expected_per_domain_validation),
    ):
        counts = {
            domain: dataset[split_name]["domain"].count(domain)
            for domain in set(dataset[split_name]["domain"])
        }
        if expected_total and len(dataset[split_name]) != expected_total:
            raise RuntimeError(
                f"{split_name} has {len(dataset[split_name])} records; expected {expected_total}"
            )
        if expected_domains and set(counts) != expected_domains:
            raise RuntimeError(
                f"{split_name} domains {set(counts)} do not match {expected_domains}"
            )
        if expected_each and any(value != expected_each for value in counts.values()):
            raise RuntimeError(f"{split_name} is not balanced: {counts}")
    train_data = tokenize_and_pack(dataset["train"].shuffle(seed=SEED), tokenizer)
    eval_data = tokenize_and_pack(dataset["validation"].shuffle(seed=SEED), tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_DIR,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    parameter_count = model.num_parameters()

    args = TrainingArguments(
        output_dir=str(CPT_OUTPUT_DIR),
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
        logging_steps=1,
        # NOTE: save_strategy="best" left trainer.state.best_model_checkpoint
        # unset in this transformers version, so load_best_model_at_end silently
        # exported the end-of-training weights instead of the best checkpoint.
        # Saving on the eval cadence records the best checkpoint correctly;
        # Keep at most the tracked best checkpoint and the latest checkpoint.
        save_strategy="steps",
        save_steps=EVAL_STEPS,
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
    logger = LossLogger(LOG_DIR)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=default_data_collator,
        callbacks=[logger, BestOnlyCallback()],
    )
    result = trainer.train()
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError(
            "best_model_checkpoint was not recorded; the export below would "
            "silently contain end-of-training weights instead of the best "
            "checkpoint. Aborting before save."
        )
    print(f"Exporting best checkpoint: {trainer.state.best_model_checkpoint}")
    publish_best(trainer, tokenizer, CPT_FINAL_DIR)

    summary = {
        "experiment": EXPERIMENT_NAME,
        "base_model": MODEL_ID,
        "base_revision": MODEL_REVISION,
        "timestamp": datetime.now().isoformat(),
        "parameters": parameter_count,
        "hyperparameters": {
            "max_seq_len": MAX_SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
            "learning_rate": LEARNING_RATE,
            "num_epochs": NUM_EPOCHS,
            "seed": SEED,
        },
        "dataset": {"train_chunks": len(train_data), "val_chunks": len(eval_data)},
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "best_global_step": trainer.state.best_global_step,
        "results": result.metrics,
    }
    if trainer.is_world_process_zero():
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "cpt_granite_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"Saved CPT model: {CPT_FINAL_DIR}")


if __name__ == "__main__":
    main()
