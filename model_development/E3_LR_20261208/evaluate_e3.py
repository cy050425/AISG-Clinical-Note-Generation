"""Select E3 using all 20 exposed Validation cases and the corrected loss."""
from common_e3 import *
import argparse, gc, math, shutil
import numpy as np
import mlx.core as mx
from mlx_lm.tuner.trainer import evaluate
from corrected_loss import corrected_loss

def choose(rows):
    candidates = [x for x in rows if x['arm'] == 'E3']
    assert sorted(x['step'] for x in candidates) == [67, 134, 201]
    assert all(math.isfinite(x['loss']) for x in candidates)
    minimum = min(x['loss'] for x in candidates)
    return min((x for x in candidates if x['loss'] <= minimum + 0.0001), key=lambda x: x['step'])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate-saved', action='store_true')
    parser.add_argument('--verify-baseline', action='store_true',
                        help='Also recompute Base and preserved E2-134 Validation loss; no baseline text generation.')
    args = parser.parse_args()
    if not args.evaluate_saved:
        parser.error('Explicit --evaluate-saved required.')
    require_preflight()
    done = read(H / 'training_completed.json')
    assert done['updates'] == 201
    assert sha(H / 'adapters/adapter_config.json') == done['adapter_config_sha256']
    out = H / 'evaluation'
    out.mkdir()
    rows = []
    arms = [('E3', 67), ('E3', 134), ('E3', 201)]
    if args.verify_baseline:
        arms = [('Base', 0), ('E2', 134)] + arms
    for arm, step in arms:
        stage = None
        if arm == 'E2':
            stage = Path(plan()['baseline']['adapter_path'])
            assert sha(stage / 'adapters.safetensors') == plan()['baseline']['adapter_sha256']
        elif arm == 'E3':
            src = Path(done['checkpoints'][str(step)]['path'])
            assert sha(src) == done['checkpoints'][str(step)]['sha256']
            stage = out / f'step_{step:07d}'
            stage.mkdir()
            shutil.copyfile(src, stage / 'adapters.safetensors')
            shutil.copyfile(H / 'adapters/adapter_config.json', stage / 'adapter_config.json')
            assert sha(stage / 'adapters.safetensors') == done['checkpoints'][str(step)]['sha256']
        np.random.seed(0)
        mx.random.seed(0)
        model, tok = load_arm(stage)
        model.eval()
        _, ds = datasets(tok)
        assert len(ds) == 20
        encoded = [ds.process(ds[i]) for i in range(20)]
        assert all(0 < k < len(x) <= 6144 for x, k in encoded)
        assert sum(len(x) - k for x, k in encoded) == 12419
        loss = float(evaluate(model, encoded, batch_size=1, num_batches=-1,
                              max_seq_length=6144, loss=corrected_loss))
        assert math.isfinite(loss), (arm, step, 'Nonfinite full Validation loss')
        row = {'arm': arm, 'step': step, 'loss': loss, 'examples': 20,
               'supervised_tokens': 12419, 'adapter_path': str(stage) if stage else None,
               'adapter_sha256': sha(stage / 'adapters.safetensors') if stage else None}
        rows.append(row)
        dump(out / f'{arm}_{step}.json', row)
        event('E3_common_template_evaluation', **row)
        del model, tok, ds, encoded
        gc.collect()
        mx.clear_cache()
    selected = choose(rows)
    target = out / 'selected_adapter'
    target.mkdir()
    for name in ('adapters.safetensors', 'adapter_config.json'):
        shutil.copyfile(Path(selected['adapter_path']) / name, target / name)
    assert sha(target / 'adapters.safetensors') == selected['adapter_sha256']
    verify_sources()
    dump(out / 'selection.json', {'selected': selected, 'selected_adapter_path': str(target),
         'rule': 'minimum full Validation loss; earliest step within absolute 0.0001 of minimum',
         'scores': rows, 'selection_data_status': 'previously exposed Validation20',
         'test1_used': False, 'primary_generation_step': 134})

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if not isinstance(exc, SystemExit):
            event('E3_evaluation_error', error=repr(exc), automatic_retry=False)
        raise
