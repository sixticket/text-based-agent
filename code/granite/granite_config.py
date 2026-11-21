"""Shared paths and reproducibility settings for the Granite experiment."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(
    os.environ.get("GRANITE_PROJECT_ROOT", Path(__file__).resolve().parent)
).expanduser().resolve()

# Keep large artifacts on the DeltaAI HDD filesystem, not in /u.
WORK_ROOT = Path(
    os.environ.get("GRANITE_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment/granite")
).expanduser()
OUTPUT_ROOT = Path(os.environ.get("GRANITE_OUTPUT_ROOT", WORK_ROOT)).expanduser()

TEXT_AGENT_PROJECT_ROOT = Path(
    os.environ.get("TEXT_AGENT_PROJECT_ROOT", PROJECT_ROOT.parent)
).expanduser()

SHARED_WORK_ROOT = Path(
    os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
).expanduser()
SHARED_DATA_ROOT = SHARED_WORK_ROOT / "train_data"

MODEL_ID = os.environ.get("GRANITE_MODEL_ID", "ibm-granite/granite-4.2-8b")
# Pin the checkpoint inspected on 2026-08-26. Override if IBM publishes a
# deliberate revision that should be evaluated instead.
MODEL_REVISION = os.environ.get(
    "GRANITE_MODEL_REVISION", "41a8a2d41c54ef4a71741b3e62604f4caaec9295"
)

BASE_MODEL_DIR = Path(
    os.environ.get("GRANITE_BASE_MODEL_DIR", WORK_ROOT / "models/granite-4.2-8b")
).expanduser()

NUCLEAR_DATA = Path(
    os.environ.get(
        "GRANITE_NUCLEAR_DATA",
        PROJECT_ROOT / "dataset/nuscale_reasoning_augmented.json",
    )
).expanduser()
GAS_DATA = Path(
    os.environ.get(
        "GRANITE_GAS_DATA",
        PROJECT_ROOT / "dataset/boiler_reasoning_augmented.json",
    )
).expanduser()

CPT_DATASET_DIR = Path(
    os.environ.get("GRANITE_CPT_DATASET_DIR", SHARED_DATA_ROOT / "integrated_cpt_dataset")
).expanduser()
SFT_DATASET_DIR = Path(
    os.environ.get("GRANITE_SFT_DATASET_DIR", SHARED_DATA_ROOT / "integrated_sft_dataset")
).expanduser()
CPT_OUTPUT_DIR = Path(
    os.environ.get("GRANITE_CPT_OUTPUT_DIR", OUTPUT_ROOT / "checkpoints/integrated_cpt")
).expanduser()
CPT_FINAL_DIR = Path(
    os.environ.get("GRANITE_CPT_FINAL_DIR", CPT_OUTPUT_DIR / "final")
).expanduser()
SFT_OUTPUT_DIR = Path(
    os.environ.get("GRANITE_SFT_OUTPUT_DIR", OUTPUT_ROOT / "checkpoints/integrated_sft")
).expanduser()
SFT_FINAL_DIR = Path(
    os.environ.get("GRANITE_SFT_FINAL_DIR", SFT_OUTPUT_DIR / "final")
).expanduser()

LOG_ROOT = Path(os.environ.get("GRANITE_LOG_ROOT", OUTPUT_ROOT / "logs")).expanduser()
INFERENCE_DIR = WORK_ROOT / "results/inference"
VALIDATION_DIR = WORK_ROOT / "results/validation"

PYRK_REPO = Path(
    os.environ.get("PYRK_REPO", PROJECT_ROOT.parent / "pyrk_repo")
).expanduser()


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {description}: {path}\n"
            "Set the corresponding environment variable described in README.md."
        )


def require_dir(path: Path, description: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(
            f"Missing {description}: {path}\n"
            "Run the previous pipeline stage or set the corresponding environment variable."
        )


def make_runtime_dirs() -> None:
    for path in (WORK_ROOT, LOG_ROOT, INFERENCE_DIR, VALIDATION_DIR):
        path.mkdir(parents=True, exist_ok=True)
