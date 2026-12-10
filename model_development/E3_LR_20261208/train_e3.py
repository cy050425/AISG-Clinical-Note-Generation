"""One fresh E3 run; historical E2 batch order is checked before every update."""
from common_e3 import *
import argparse, importlib, math, types
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.trainer import train as installed_train, iterate_batches
from corrected_loss import corrected_loss

CHECKPOINTS = (67, 134, 201)

def require_configuration(c):
    expected = {'resume_adapter_file': None, 'iters': 201, 'learning_rate': 5e-6,
        'seed': 0, 'batch_size': 1, 'grad_accumulation_steps': 1, 'num_layers': 16,
        'max_seq_length': 6144, 'grad_checkpoint': True, 'save_every': 67,
        'steps_per_eval': 67, 'steps_per_report': 1, 'val_batches': -1,
        'optimizer': 'adam', 'fine_tune_type': 'lora', 'lr_schedule': None,
        'mask_prompt': True, 'test': False}
    for key, value in expected.items():
        assert c[key] == value, (key, c[key], value)
    assert c['lora_parameters'] == {'rank': 8, 'scale': 20.0, 'dropout': 0.0}
    assert Path(c['adapter_path']).resolve() == (H / 'adapters').resolve()

def require_order(step, row, expected):
    """Called before yielding the batch that would perform this update."""
    assert 1 <= step <= 201, f'Unexpected update {step}'
    assert len(expected) == 201
    assert row == expected[step - 1], ('E2 schedule mismatch', step, row, expected[step - 1])

class Metrics(TrainingCallback):
    def __init__(self):
        self.optimizer = self.model = self.initial = None
    def save(self, kind, info):
        with (H / 'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'timestamp': now(), 'kind': kind, **info}) + '\n')
    def on_val_loss_report(self, info):
        assert math.isfinite(info['val_loss']), 'Nonfinite online Validation loss'
        self.save('validation_online', info)
    def on_train_loss_report(self, info):
        opt = self.optimizer
        assert math.isfinite(info['train_loss']), 'Nonfinite training loss'
        norm = float(opt.state['e2_gradient_norm'].item())
        finite = bool(opt.state['e2_gradient_finite'].item())
        assert finite and math.isfinite(norm), 'Nonfinite gradient; halt before checkpoint saving'
        update = int(opt.step.item())
        assert update == info['iteration']
        assert math.isclose(float(info['learning_rate']), 5e-6, rel_tol=1e-6, abs_tol=0)
        info = {**info, 'gradient_norm': norm, 'gradients_finite': finite, 'optimizer_updates': update}
        if update in CHECKPOINTS:
            params = dict(tree_flatten(self.model.trainable_parameters()))
            assert len(params) == 224 and params.keys() == self.initial.keys()
            assert all(bool(mx.all(mx.isfinite(x)).item()) for x in params.values())
            delta = mx.sqrt(sum(mx.sum((x.astype(mx.float32) - self.initial[k].astype(mx.float32)) ** 2)
                                for k, x in params.items()))
            info['adapter_delta_from_initial_norm'] = float(delta.item())
            assert math.isfinite(info['adapter_delta_from_initial_norm'])
        self.save('train', info)

def checked_batches(dataset, batch_size, max_seq_length, loop=False, **kwargs):
    assert batch_size == 1 and max_seq_length == 6144
    lookup = {}
    for i in range(len(dataset)):
        tokens, boundary = dataset[i]
        assert 0 < boundary < len(tokens) <= max_seq_length, (i, boundary, len(tokens))
        key = tuple(tokens)
        assert key not in lookup, 'Ambiguous token-to-row mapping'
        lookup[key] = i
    expected = read(H / 'expected_training_order.json')['row_indices'] if loop else None
    for step, (batch, bounds) in enumerate(iterate_batches(
            dataset, batch_size, max_seq_length, loop=loop, **kwargs), 1):
        assert batch.shape[0] == 1 and bounds.shape == (1, 2)
        length = int(bounds[0, 1].item())
        key = tuple(batch[0, :length].tolist())
        assert key in lookup, 'Truncated, altered, or unknown batch'
        row = lookup[key]
        assert int(bounds[0, 0].item()) == dataset[row][1]
        if loop:
            require_order(step, row, expected)
            with (H / 'actual_training_order.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps({'update': step, 'train_row': row}) + '\n')
        yield batch, bounds

def training_bridge(callback, **kwargs):
    assert 'loss' not in kwargs and 'iterate_batches' not in kwargs
    callback.optimizer = attach_gradient_audit(kwargs['optimizer'])
    callback.model = kwargs['model']
    callback.initial = dict(tree_flatten(callback.model.trainable_parameters()))
    mx.eval(callback.initial)
    assert len(callback.initial) == 224
    initial_parameters = parameter_fingerprints(callback.initial)
    initial_rng = rng_fingerprints()
    preflight = read(H / 'preflight_results.json')
    assert initial_parameters == preflight['initial_parameter_fingerprints'], 'Preflight/main initial LoRA mismatch'
    assert initial_rng == preflight['initial_rng_fingerprints'], 'Preflight/main initial RNG mismatch'
    dump(H / 'training_initialization.json', {'timestamp': now(),
        'initial_parameter_fingerprints': initial_parameters, 'initial_rng_fingerprints': initial_rng,
        'fresh_base': True, 'historical_E2_initialization_fingerprints_available': False,
        'optimizer_step': int(callback.optimizer.step.item())})
    assert int(callback.optimizer.step.item()) == 0
    return installed_train(**kwargs, loss=corrected_loss, iterate_batches=checked_batches)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-main-training', action='store_true')
    args = parser.parse_args()
    if not args.start_main_training:
        parser.error('Explicit --start-main-training required; no training has started.')
    require_preflight()
    c = config()
    require_configuration(c)
    for name in ('adapters', 'metrics.jsonl', 'actual_training_order.jsonl', 'training_started.json',
                 'training_initialization.json', 'training_completed.json'):
        assert not (H / name).exists(), f'Existing E3 artifact; automatic restart is prohibited: {name}'
    assert mx.distributed.init().size() == 1
    dump(H / 'training_started.json', {'timestamp': now(), 'config': c,
         'code_hashes': code_hashes(), 'automatic_retry': False, 'test1_used': False})
    tok = tokenizer()
    train_set, valid_set = datasets(tok)
    np.random.seed(0)
    mx.random.seed(0)
    model, reloaded_tok = load_arm()
    assert reloaded_tok.chat_template == tok.chat_template
    lm = importlib.import_module('mlx_lm.lora')
    callback = Metrics()
    original = lm.train
    assert original is installed_train
    lm.train = lambda **kwargs: training_bridge(callback, **kwargs)
    event('E3_main_training_started', config=c, code_hashes=code_hashes(), test1_used=False)
    try:
        lm.train_model(types.SimpleNamespace(**c), model, train_set, valid_set, callback)
    finally:
        lm.train = original
    records = [json.loads(x) for x in (H / 'metrics.jsonl').read_text().splitlines()]
    trained = [x for x in records if x['kind'] == 'train']
    assert [x['iteration'] for x in trained] == list(range(1, 202))
    actual = [json.loads(x) for x in (H / 'actual_training_order.jsonl').read_text().splitlines()]
    assert [x['update'] for x in actual] == list(range(1, 202))
    assert [x['train_row'] for x in actual] == read(H / 'expected_training_order.json')['row_indices']
    checkpoints = {}
    for step in CHECKPOINTS:
        p = H / 'adapters' / f'{step:07d}_adapters.safetensors'
        weights = mx.load(str(p))
        assert len(weights) == 224 and all(bool(mx.all(mx.isfinite(x)).item()) for x in weights.values())
        checkpoints[str(step)] = {'path': str(p), 'sha256': sha(p)}
    assert sha(H / 'adapters/adapters.safetensors') == checkpoints['201']['sha256']
    verify_sources()
    dump(H / 'training_completed.json', {'updates': 201, 'checkpoints': checkpoints,
         'adapter_config_sha256': sha(H / 'adapters/adapter_config.json'),
         'training_order_sha256': sha(H / 'actual_training_order.jsonl'), 'test1_used': False})
    event('E3_main_training_completed', updates=201)

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if not isinstance(exc, SystemExit):
            event('E3_training_error', error=repr(exc), automatic_retry=False)
        raise
