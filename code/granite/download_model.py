"""Download the pinned IBM Granite 4.2 8B checkpoint to DeltaAI HDD storage."""

import os
from pathlib import Path
import sys

from granite_config import BASE_MODEL_DIR, MODEL_ID, MODEL_REVISION, WORK_ROOT

# Keep the Hugging Face Hub and Xet caches off the capacity-limited home filesystem.
os.environ.setdefault("HF_HOME", str(WORK_ROOT / "cache/huggingface"))

from huggingface_hub import snapshot_download


def main() -> None:
    BASE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Model:    {MODEL_ID}")
    print(f"Revision: {MODEL_REVISION}")
    print(f"Output:   {BASE_MODEL_DIR}")
    snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=BASE_MODEL_DIR,
        ignore_patterns=["*.gguf", "*.onnx", "*.msgpack", "original/*"],
    )
    # This pinned release ships an index inconsistent with its own shards.
    # Keep the fix after download as well, so a later sync cannot silently
    # restore the bad index. Unknown artifacts fail closed, never auto-repair.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from three_domain.preflight_evaluation import validate_model
    from maintenance.repair_granite_index import repair
    try:
        validate_model(BASE_MODEL_DIR)
    except ValueError:
        repair(BASE_MODEL_DIR, apply=True)
        validate_model(BASE_MODEL_DIR)
    print("Download complete.")


if __name__ == "__main__":
    main()
