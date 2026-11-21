"""Export the best (lowest-eval-loss) SFT checkpoint as the final model.

Recovery tool for runs trained before the save_strategy fix, where
load_best_model_at_end silently exported end-of-training weights: the best
checkpoint (e.g. checkpoint-2000) is still on disk, so no retraining is
needed. This script backs up the existing final/ directory, rebuilds final/
from the best checkpoint's weights, and carries the tokenizer files over
from the backup.

Usage:
    python export_best.py --sft-dir /path/to/checkpoints/integrated_sft
    # optional: --checkpoint checkpoint-2000 --backup-name final_step3000
"""

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm

WEIGHT_PREFIXES = ("model-", "model.safetensors")
CHECKPOINT_KEEP = {"config.json", "generation_config.json", "model.safetensors.index.json"}
CHECKPOINT_SKIP = {"optimizer.pt", "scheduler.pt", "trainer_state.json", "training_args.bin"}


def copy_file(src: Path, dst: Path) -> None:
    """Copy one file, using APFS clonefile on macOS for instant zero-cost copies."""
    if platform.system() == "Darwin":
        result = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
        if result.returncode == 0:
            return
    shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-dir", required=True, type=Path,
                        help="SFT output directory containing final/ and checkpoint-*/")
    parser.add_argument("--checkpoint", default=None,
                        help="Checkpoint directory name (default: sole checkpoint-* dir)")
    parser.add_argument("--backup-name", default="final_step3000",
                        help="Name for the backup of the current final/ directory")
    args = parser.parse_args()

    sft_dir = args.sft_dir.resolve()
    final_dir = sft_dir / "final"
    backup_dir = sft_dir / args.backup_name

    if args.checkpoint:
        ckpt_dir = sft_dir / args.checkpoint
    else:
        candidates = sorted(sft_dir.glob("checkpoint-*"))
        if len(candidates) != 1:
            sys.exit(f"Expected exactly one checkpoint-* dir in {sft_dir}, "
                     f"found {[c.name for c in candidates]}; pass --checkpoint.")
        ckpt_dir = candidates[0]

    if not final_dir.is_dir():
        sys.exit(f"Missing {final_dir}")
    if not ckpt_dir.is_dir():
        sys.exit(f"Missing {ckpt_dir}")
    if backup_dir.exists():
        sys.exit(f"Backup target {backup_dir} already exists; refusing to overwrite.")

    index_path = ckpt_dir / "model.safetensors.index.json"
    shards = sorted(ckpt_dir.glob("model*.safetensors"))
    if not shards:
        sys.exit(f"No weight shards found in {ckpt_dir}")
    if index_path.exists():
        index = json.loads(index_path.read_text())
        expected = set(index["weight_map"].values())
        present = {s.name for s in shards}
        if not expected <= present:
            sys.exit(f"Checkpoint is missing shards: {sorted(expected - present)}")

    state_path = ckpt_dir / "trainer_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        print(f"Checkpoint {ckpt_dir.name}: global_step={state.get('global_step')}, "
              f"best_metric={state.get('best_metric')}")

    print(f"Backing up {final_dir} -> {backup_dir}")
    final_dir.rename(backup_dir)
    final_dir.mkdir()

    ckpt_files = [p for p in sorted(ckpt_dir.iterdir())
                  if p.is_file() and p.name not in CHECKPOINT_SKIP
                  and (p.name.startswith(WEIGHT_PREFIXES) or p.name in CHECKPOINT_KEEP)]
    for src in tqdm(ckpt_files, desc="Copying best-checkpoint files", unit="file"):
        copy_file(src, final_dir / src.name)

    # Tokenizer and any other auxiliary files come from the previous export.
    aux_files = [p for p in sorted(backup_dir.iterdir())
                 if p.is_file() and not (final_dir / p.name).exists()]
    for src in tqdm(aux_files, desc="Carrying over tokenizer/aux files", unit="file"):
        copy_file(src, final_dir / src.name)

    for name in sorted(p.name for p in final_dir.iterdir()):
        size = (final_dir / name).stat().st_size
        print(f"  final/{name}  ({size:,} bytes)")
    print(f"Done. Previous export preserved at {backup_dir}")


if __name__ == "__main__":
    main()
