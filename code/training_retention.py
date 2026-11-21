"""One best-loss model on disk; no optimizer and no duplicate final export."""
import json
import math
from pathlib import Path

from transformers import TrainerCallback


class BestOnlyCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        if not args.save_only_model or args.save_total_limit != 1:
            raise ValueError('Best-only requires model-only saving and retention limit 1')
        if not args.load_best_model_at_end or args.greater_is_better:
            raise ValueError('Best-only requires loading the lowest-loss checkpoint')

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= state.max_steps:
            control.should_evaluate = True
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # Trainer determines best_metric AFTER on_evaluate in the pinned runtime.
        # Keep steps strategy so it also tracks best_global_step/checkpoint.
        loss = (metrics or {}).get('eval_loss')
        if loss is None or not math.isfinite(float(loss)):
            raise ValueError('Missing/nonfinite validation loss; refusing best-model selection')
        control.should_save = state.best_metric is None or loss < state.best_metric
        return control


def publish_best(trainer, tokenizer, destination):
    """Rename the sole best checkpoint to final; never copy model weights.

    A replacement checkpoint is fully saved before HF removes the previous
    best. Peak transient disk usage is therefore TWO models, normally ONE.
    Interrupted training retains its last successfully saved best checkpoint;
    optimizer-free training is not exactly resumable.
    """
    if trainer.args.world_size != 1:
        raise RuntimeError('This publication path supports the single-GPU jobs only')
    root = Path(trainer.args.output_dir).resolve()
    destination = Path(destination)
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError('No successful best checkpoint')
    best = Path(trainer.state.best_model_checkpoint)
    if best.is_symlink() or destination.exists() or destination.is_symlink():
        raise FileExistsError('Refusing symlink or existing final destination')
    best = best.resolve()
    if best.parent != root or destination.parent.resolve() != root:
        raise ValueError('Best and final must be direct children of the stage output')
    checkpoints = list(root.glob('checkpoint-*'))
    if checkpoints != [best] or not best.name.startswith('checkpoint-'):
        raise RuntimeError(f'Expected exactly the best checkpoint, found {checkpoints}')
    weights = list(best.glob('*.safetensors'))
    if not weights or any(p.name.startswith(('optimizer', 'scheduler', 'rng_state')) for p in best.iterdir()):
        raise RuntimeError('Expected model weights without optimizer/scheduler/RNG files')
    tokenizer.save_pretrained(best)
    receipt = dict(best_step=trainer.state.best_global_step,
                   best_eval_loss=trainer.state.best_metric,
                   completed_step=trainer.state.global_step,
                   original_checkpoint=best.name, retention='best_only_model_weights')
    (best / 'best_model.json').write_text(json.dumps(receipt, indent=2) + '\n')
    best.rename(destination)
    trainer.state.best_model_checkpoint = str(destination.resolve())
    trainer.state.save_to_json(str(destination / 'trainer_state.json'))
    print(f'Best-only final published without a weight copy: {destination}', flush=True)
