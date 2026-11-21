"""Download the pinned base OLMo checkpoint into the workspace.

Usage (on DeltaAI):
    python download_base_olmo.py
Target: $TBA_WORK_ROOT/olmo3_7b/model_weights  (default /work/hdd/bhqp/yplee/last_experiment)
"""

import os
from pathlib import Path

MODEL_ID = os.environ.get("OLMO_MODEL_ID", "allenai/Olmo-3-1025-7B")
WORK_ROOT = os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
TARGET = Path(WORK_ROOT) / "olmo3_7b" / "model_weights"
os.environ.setdefault("HF_HOME", str(Path(WORK_ROOT) / "cache/huggingface"))

from huggingface_hub import snapshot_download


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    print(f"Model:  {MODEL_ID}")
    print(f"Output: {TARGET}")
    snapshot_download(repo_id=MODEL_ID, local_dir=TARGET)
    print("Done.")


if __name__ == "__main__":
    main()
