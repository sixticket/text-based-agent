"""Reusable OLMo training components for the Hydro CPT/SFT pipeline."""

from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import Trainer, TrainerCallback


def hydro_work_root() -> Path:
    return Path(
        os.environ.get(
            "HYDRO_WORK_ROOT",
            "/work/hdd/bhqp/yplee/hydro_testbed/training_outputs_state",
        )
    )


def base_model_path() -> Path:
    explicit = os.environ.get("BASE_MODEL_PATH")
    if explicit:
        return Path(explicit)
    tba_root = Path(
        os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
    )
    return tba_root / "olmo3_7b" / "model_weights"


def numerical_token_ids(tokenizer) -> set[int]:
    result: set[int] = set()
    for token, token_id in tokenizer.get_vocab().items():
        clean = token.replace("Ġ", "").replace("▁", "").replace("Ã", "").strip()
        if clean and any(char.isdigit() for char in clean) and all(
            char in "0123456789.-" for char in clean
        ):
            result.add(token_id)
    return result


class LossLogger(TrainerCallback):
    def __init__(self, log_dir: Path, prefix: str):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.train_path = log_dir / f"{prefix}_train_log.csv"
        self.eval_path = log_dir / f"{prefix}_eval_log.csv"
        self.start_time: float | None = None
        with self.train_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(
                ["step", "epoch", "loss", "learning_rate", "elapsed_s", "timestamp"]
            )
        with self.eval_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(
                ["step", "epoch", "eval_loss", "elapsed_s", "timestamp"]
            )

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        # Step-based evaluation does not otherwise guarantee that a short CPT
        # run is evaluated at its non-multiple-of-eval_steps final step.
        if state.global_step >= state.max_steps:
            control.should_evaluate = True
            control.should_save = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        elapsed = time.time() - self.start_time if self.start_time else 0.0
        now = datetime.now().isoformat()
        if "loss" in logs:
            with self.train_path.open("a", newline="") as handle:
                csv.writer(handle).writerow(
                    [
                        state.global_step,
                        state.epoch,
                        logs["loss"],
                        logs.get("learning_rate", ""),
                        elapsed,
                        now,
                    ]
                )
        if "eval_loss" in logs:
            with self.eval_path.open("a", newline="") as handle:
                csv.writer(handle).writerow(
                    [state.global_step, state.epoch, logs["eval_loss"], elapsed, now]
                )

    def save_summary(self, name: str, payload: dict[str, Any]) -> Path:
        path = self.log_dir / f"{name}_summary.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        return path


class CompletionDataset(torch.utils.data.Dataset):
    """Tokenize input+output and mask every input/padding label."""

    def __init__(self, dataset, tokenizer, max_length: int):
        self.samples = [
            self._encode(item["input_text"], item["output_text"], tokenizer, max_length)
            for item in dataset
        ]

    @staticmethod
    def _encode(input_text: str, output_text: str, tokenizer, max_length: int):
        input_ids = tokenizer(
            input_text, add_special_tokens=True, truncation=False
        )["input_ids"]
        output_ids = tokenizer(
            output_text, add_special_tokens=False, truncation=False
        )["input_ids"] + [tokenizer.eos_token_id]
        if len(input_ids) + len(output_ids) > max_length:
            raise ValueError(
                f"sample requires {len(input_ids) + len(output_ids)} tokens; "
                f"max_length={max_length}. Refusing to truncate the required PWM label."
            )
        combined = input_ids + output_ids
        labels = [-100] * len(input_ids) + output_ids
        pad_length = max_length - len(combined)
        return {
            "input_ids": combined + [tokenizer.pad_token_id] * pad_length,
            "attention_mask": [1] * len(combined) + [0] * pad_length,
            "labels": labels + [-100] * pad_length,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in self.samples[index].items()
        }
class DoubleLossTrainer(Trainer):
    """Causal LM loss with an explicit multiplier on numerical target tokens."""

    def __init__(self, *, num_token_ids: set[int], num_weight: float, **kwargs):
        super().__init__(**kwargs)
        self.num_weight = num_weight
        vocab_size = kwargs["model"].config.vocab_size
        self.num_mask = torch.zeros(vocab_size, dtype=torch.bool)
        for token_id in num_token_ids:
            if token_id < vocab_size:
                self.num_mask[token_id] = True

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        model_inputs = {key: value for key, value in inputs.items() if key != "labels"}
        outputs = model(**model_inputs)
        shift_logits = outputs.logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        flat_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_labels = shift_labels.view(-1)
        per_token = F.cross_entropy(
            flat_logits, flat_labels, reduction="none", ignore_index=-100
        )
        valid = flat_labels != -100
        safe_labels = flat_labels.clamp(min=0)
        is_number = self.num_mask.to(safe_labels.device)[safe_labels] & valid
        weights = torch.ones_like(per_token)
        weights[is_number] = self.num_weight
        denominator = (weights * valid).sum().clamp_min(1.0)
        loss = (per_token * weights * valid).sum() / denominator
        return (loss, outputs) if return_outputs else loss
