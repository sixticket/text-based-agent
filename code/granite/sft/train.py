"""Integrated Granite SFT with input masking and 2x numerical-token loss."""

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
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from granite_config import (
    CPT_FINAL_DIR,
    LOG_ROOT,
    MODEL_ID,
    MODEL_REVISION,
    SFT_DATASET_DIR,
    SFT_FINAL_DIR,
    SFT_OUTPUT_DIR,
    require_dir,
)


MAX_SEQ_LEN = 2048
BATCH_SIZE = int(os.environ.get("GRANITE_SFT_BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRANITE_SFT_GRAD_ACCUM", "4"))
LEARNING_RATE = 1e-5
NUM_EPOCHS = 3
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
EVAL_STEPS = 50
SEED = 42
NUM_WEIGHT = 2.0
LOG_DIR = LOG_ROOT / "sft"
EXPERIMENT_NAME = os.environ.get(
    "GRANITE_EXPERIMENT_NAME", "SFT_integrated_granite_4.2_8b"
)


def numerical_token_ids(tokenizer) -> set[int]:
    result = set()
    for token, token_id in tokenizer.get_vocab().items():
        clean = token.replace("Ġ", "").replace("▁", "").replace("Ã", "").strip()
        if clean and all(char in "0123456789.-" for char in clean) and any(
            char.isdigit() for char in clean
        ):
            result.add(token_id)
    return result


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, tokenizer):
        self.samples = [self._process(item, tokenizer) for item in dataset]

    @staticmethod
    def _process(item, tokenizer):
        input_ids = tokenizer(item["input_text"], add_special_tokens=True)["input_ids"]
        output_ids = tokenizer(item["output_text"], add_special_tokens=False)["input_ids"]
        # Append EOS so the model learns to terminate the response
        output_ids = output_ids + [tokenizer.eos_token_id]
        combined = input_ids + output_ids
        if len(combined) > MAX_SEQ_LEN:
            raise ValueError(
                f"SFT sample {item.get('id')} needs {len(combined)} tokens; "
                f"max_len={MAX_SEQ_LEN}. Refusing to truncate a supervised answer."
            )
        labels = [-100] * len(input_ids) + output_ids
        active_len = len(combined)
        pad_len = MAX_SEQ_LEN - active_len
        return {
            "input_ids": combined + [tokenizer.pad_token_id] * pad_len,
            "attention_mask": [1] * active_len + [0] * pad_len,
            "labels": labels + [-100] * pad_len,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return {key: torch.tensor(value, dtype=torch.long) for key, value in self.samples[index].items()}


class DoubleLossTrainer(Trainer):
    def __init__(self, num_ids: set[int], **kwargs):
        super().__init__(**kwargs)
        vocab_size = kwargs["model"].config.vocab_size
        self.num_mask = torch.zeros(vocab_size, dtype=torch.bool)
        for token_id in num_ids:
            if token_id < vocab_size:
                self.num_mask[token_id] = True

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits[..., :-1, :].contiguous()
        shifted = labels[..., 1:].contiguous()
        flat_logits = logits.view(-1, logits.size(-1))
        flat_labels = shifted.view(-1)
        per_token = F.cross_entropy(flat_logits, flat_labels, reduction="none", ignore_index=-100)
        valid = flat_labels != -100
        safe_labels = flat_labels.clamp(min=0)
        is_numeric = self.num_mask.to(safe_labels.device)[safe_labels] & valid
        weights = torch.ones_like(per_token)
        weights[is_numeric] = NUM_WEIGHT
        loss = (per_token * weights * valid).sum() / (weights * valid).sum()
        return (loss, outputs) if return_outputs else loss


class LossLogger(TrainerCallback):
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.enabled = int(os.environ.get("RANK", "0")) == 0
        self.train_path = log_dir / "sft_granite_train_log.csv"
        self.eval_path = log_dir / "sft_granite_eval_log.csv"
        self.start = 0.0
        if self.enabled:
            log_dir.mkdir(parents=True, exist_ok=True)
            if not self.train_path.exists():
                self.train_path.write_text("step,epoch,train_loss,learning_rate,elapsed_s,timestamp\n")
            if not self.eval_path.exists():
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
                csv.writer(handle).writerow([state.global_step, state.epoch, logs["eval_loss"], elapsed, now])


def main() -> None:
    require_dir(CPT_FINAL_DIR, "CPT checkpoint")
    require_dir(SFT_DATASET_DIR, "SFT dataset")
    if SFT_OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {SFT_OUTPUT_DIR}")
    if BATCH_SIZE * GRAD_ACCUM != 16:
        raise ValueError("SFT effective batch must remain 16 for the OLMo comparison.")

    tokenizer = AutoTokenizer.from_pretrained(CPT_FINAL_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    num_ids = numerical_token_ids(tokenizer)
    print(f"Granite numerical token IDs: {len(num_ids)}")
    print("Examples:", [tokenizer.decode([idx]) for idx in sorted(num_ids)[:20]])

    raw = load_from_disk(SFT_DATASET_DIR)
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
            "active Granite SFT requires explicit expected domains and counts"
        )
    for split_name, expected_total, expected_each in (
        ("train", expected_train, expected_per_domain_train),
        ("validation", expected_validation, expected_per_domain_validation),
    ):
        counts = {
            domain: raw[split_name]["domain"].count(domain)
            for domain in set(raw[split_name]["domain"])
        }
        if expected_total and len(raw[split_name]) != expected_total:
            raise RuntimeError(
                f"{split_name} has {len(raw[split_name])} records; expected {expected_total}"
            )
        if expected_domains and set(counts) != expected_domains:
            raise RuntimeError(
                f"{split_name} domains {set(counts)} do not match {expected_domains}"
            )
        if expected_each and any(value != expected_each for value in counts.values()):
            raise RuntimeError(f"{split_name} is not balanced: {counts}")
    train_data = SFTDataset(raw["train"], tokenizer)
    eval_data = SFTDataset(raw["validation"], tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        CPT_FINAL_DIR,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    parameter_count = model.num_parameters()

    args = TrainingArguments(
        output_dir=str(SFT_OUTPUT_DIR),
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
        remove_unused_columns=False,
    )
    logger = LossLogger(LOG_DIR)
    trainer = DoubleLossTrainer(
        num_ids=num_ids,
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=eval_data,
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
    publish_best(trainer, tokenizer, SFT_FINAL_DIR)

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
            "numerical_loss_weight": NUM_WEIGHT,
            "numerical_token_count": len(num_ids),
            "seed": SEED,
        },
        "dataset": {"train_samples": len(train_data), "val_samples": len(eval_data)},
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "best_global_step": trainer.state.best_global_step,
        "results": result.metrics,
    }
    if trainer.is_world_process_zero():
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "sft_granite_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"Saved SFT model: {SFT_FINAL_DIR}")


if __name__ == "__main__":
    main()
