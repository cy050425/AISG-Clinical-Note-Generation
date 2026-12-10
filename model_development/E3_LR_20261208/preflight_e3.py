"""E3 preflight: validation plus two disposable, unsaved Qwen optimizer updates.

This program never calls the main trainer or generation, never saves model weights,
and requires an untouched E3 main-training directory. Run in a fresh process.
A failed check is a hard stop; there is no tolerance relaxation or automatic retry.
"""
from common_e3 import (
    H, R, read, sha, dump, event, plan, config, tokenizer, load_arm, datasets,
    verify_sources, code_hashes, attach_gradient_audit,
    parameter_fingerprints, rng_fingerprints,
)
import ast
import copy
import csv
import gc
import hashlib
import inspect
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.nn.utils import average_gradients
from mlx.utils import tree_flatten, tree_map
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.trainer import (
    default_loss, grad_checkpoint, iterate_batches, train as installed_train,
)
from mlx_lm.tuner.utils import linear_to_lora_layers
from corrected_loss import corrected_loss

E2 = R / "model_development/E2_template_fix_20261115_preflight"
OUT = H / "preflight"
AUDIT_KEYS = {"e2_gradient_norm", "e2_gradient_finite"}
DISPOSABLE_UPDATES = 0
OWN_OUT_CREATED = False
PARITY_POLICY = {
    "comparison": "bitwise equality, identical dtype and shape; no numerical tolerance",
    "rtol": 0.0,
    "atol": 0.0,
    "scope": [
        "initial complete model parameters", "initial LoRA tensors", "initial RNG",
        "post-update LoRA tensors", "post-update frozen parameters",
        "ordinary Adam state (excluding the two audit diagnostics)",
        "loss and supervised token count", "post-update RNG",
    ],
    "failure_action": "Fail preflight; do not weaken tolerance or start main training.",
    "reason": "Same pinned code/device, same parameters/RNG/batch and optimizer math; "
              "audit only adds diagnostic reductions to optimizer state.",
}


def timestamp():
    return datetime.now(ZoneInfo("America/New_York")).isoformat()


def no_main_artifacts():
    """Only the new preflight may exist; any main-training footprint blocks a run."""
    assert H.name == "E3_LR_20261208", H
    assert Path(config()["adapter_path"]).resolve() == (H / "adapters").resolve()
    forbidden = [
        H / "adapters", H / "metrics.jsonl", H / "actual_training_order.jsonl",
        H / "training_completed.json", H / "training_started.json",
        H / "training_initialization.json",
    ]
    assert not any(p.exists() for p in forbidden), [
        str(p) for p in forbidden if p.exists()
    ]
    assert not list(H.rglob("*.safetensors")), "No adapter/model file may exist in E3."
    assert not (H / "generation").exists(), "Preflight must precede generation."


def check_config_and_loss():
    c = config()
    e2 = read(E2 / "effective_config.json")
    fixed_keys = [
        "batch_size", "clear_cache_threshold", "data", "fine_tune_type",
        "grad_accumulation_steps", "grad_checkpoint", "iters", "lora_parameters",
        "lr_schedule", "mask_prompt", "max_seq_length", "model", "num_layers",
        "optimizer", "optimizer_config", "resume_adapter_file", "save_every",
        "seed", "steps_per_eval", "steps_per_report", "trust_remote_code",
        "val_batches",
    ]
    for key in fixed_keys:
        assert c[key] == e2[key], (key, c[key], e2[key])
    assert c["learning_rate"] == 5e-6 and e2["learning_rate"] == 1e-5
    assert c["resume_adapter_file"] is None
    assert c["lora_parameters"] == {"rank": 8, "dropout": 0.0, "scale": 20.0}
    assert c["num_layers"] == 16 and c["iters"] == 201
    assert c["seed"] == 0 and c["batch_size"] == 1
    assert c["grad_checkpoint"] and c["grad_accumulation_steps"] == 1
    assert c["max_seq_length"] == 6144 and c["val_batches"] == -1
    assert c["steps_per_eval"] == c["save_every"] == 67
    assert c["optimizer"] == "adam" and c["optimizer_config"]["adam"] == {}
    assert mx.distributed.init().size() == 1
    assert sha(H / "corrected_loss.py") == sha(E2 / "corrected_loss.py")
    installed = ast.parse(inspect.getsource(default_loss))
    corrected = ast.parse(inspect.getsource(corrected_loss))
    installed.body[0].name = corrected.body[0].name
    count = 0
    for node in ast.walk(installed):
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.LtE):
            node.ops[0] = ast.Lt()
            count += 1
    assert count == 1 and ast.dump(installed) == ast.dump(corrected)
    # The step body below is intentionally copied verbatim from the installed
    # trainer, including average_gradients and accumulation/update branches.
    installed_steps = [
        n for n in ast.walk(ast.parse(inspect.getsource(installed_train)))
        if isinstance(n, ast.FunctionDef) and n.name == "step"
    ]
    local_steps = [
        n for n in ast.walk(ast.parse(Path(__file__).read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "step"
    ]
    assert len(installed_steps) == len(local_steps) == 1
    aa, bb = copy.deepcopy(installed_steps[0]), copy.deepcopy(local_steps[0])
    aa.decorator_list = bb.decorator_list = []
    assert ast.dump(aa) == ast.dump(bb), "Compiled step diverged from installed train."
    return {"fixed_E2_config_fields": fixed_keys, "learning_rate": 5e-6,
            "loss_byte_identical_to_E2": True, "installed_step_AST_identical": True}


def all_data_checks(tok):
    train_set, valid_set = datasets(tok)
    sets = {"train": train_set, "valid": valid_set}
    caches = {name: CacheDataset(ds) for name, ds in sets.items()}
    rows = []
    instruction = read(
        R / "model_development/protocol_v2_20261112/generation_protocol.json"
    )["user_instruction"]
    assert set(tok.eos_token_ids) == {151643, 151645}
    for split, n in [("train", 67), ("valid", 20)]:
        with (Path("data/local/aci-bench/data") /
              (split + ".csv")).open(newline="") as f:
            originals = list(csv.DictReader(f))
        assert len(originals) == len(sets[split]) == n
        for i, original in enumerate(originals):
            d = sets[split][i]
            assert d["prompt"] == instruction + original["dialogue"]
            assert d["completion"] == original["note"]
            ids, offset = caches[split][i]
            length = len(ids)
            assert 0 < offset < length <= 6144, (split, i, length, offset)
            # Preserve the historical CacheDataset behavior (dict has two keys).
            assert caches[split].itemlen(i) == 2
            user = [{"role": "user", "content": d["prompt"]}]
            prefix = tok.apply_chat_template(
                user, add_generation_prompt=True, return_dict=False
            )
            full = tok.apply_chat_template(
                user + [{"role": "assistant", "content": d["completion"]}],
                return_dict=False,
            )
            assert ids == full and ids[:offset] == prefix
            assert len(prefix) == offset
            batch, bounds = next(iterate_batches(
                [(ids, offset)], 1, 6144, seed=0
            ))
            width = batch.shape[1]
            assert bounds.tolist() == [[offset, length]]
            assert batch[0, :length].tolist() == ids
            assert width >= length, "Unexpected truncation"
            positions = np.arange(1, width)
            mask = (positions >= offset) & (positions < length)
            assert not mask[:offset - 1].any()
            assert mask[offset - 1:length - 1].all()
            assert not mask[length - 1:].any()
            eos_positions = [
                j for j in range(offset, length) if ids[j] in tok.eos_token_ids
            ]
            assert eos_positions and all(mask[j - 1] for j in eos_positions)
            rows.append({
                "split": split, "row": i, "encounter_id": original["encounter_id"],
                "length": length, "offset": offset, "supervised": length - offset,
                "padded_width": width, "padding_supervised": 0,
                "first_assistant_included": True, "EOS_included": True,
                "prompt_excluded": True, "no_truncation": True,
                "prompt_sha256": hashlib.sha256(d["prompt"].encode()).hexdigest(),
            })
    assert len(rows) == 87
    assert sum(r["supervised"] for r in rows if r["split"] == "valid") == 12419
    with (OUT / "all87_mask_template.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return sets, caches, rows


def check_recorded_order(caches):
    actual_path = E2 / "actual_training_order.jsonl"
    actual = [json.loads(line) for line in actual_path.read_text().splitlines()
              if line.strip()]
    assert len(actual) == 201
    assert [r["update"] for r in actual] == list(range(1, 202))
    recorded = [r["train_row"] for r in actual]
    assert Counter(recorded) == {i: 3 for i in range(67)}
    expected = read(H / "expected_training_order.json")["row_indices"]
    assert expected == recorded, "Planned order must come from the E2 actual log."
    lookup = {tuple(caches["train"][i][0]): i for i in range(67)}
    assert len(lookup) == 67, "Cannot identify duplicate token sequences uniquely."
    np.random.seed(0)
    simulated, token_hashes, eval_updates = [], [], []
    for update, (batch, bounds) in zip(
        range(1, 202), iterate_batches(caches["train"], 1, 6144, loop=True)
    ):
        ids = batch[0, :int(bounds[0, 1].item())].tolist()
        simulated.append(lookup[tuple(ids)])
        token_hashes.append(hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        # Installed training creates the train batch before full online validation.
        # Reproduce that validation iterator's NumPy RNG consumption exactly.
        if update == 1 or update % 67 == 0 or update == 201:
            count = sum(1 for _ in iterate_batches(caches["valid"], 1, 6144))
            assert count == 20
            eval_updates.append(update - 1)
    assert simulated == recorded == expected
    result = {
        "updates": 201, "actual_E2_log": str(actual_path),
        "actual_E2_log_sha256": sha(actual_path),
        "row_indices": simulated, "ordered_sample_hashes": token_hashes,
        "matches_recorded_actual_E2_order": True,
        "matches_predeclared_E3_order": True,
        "online_eval_completed_updates": eval_updates,
        "historical_initial_LoRA_or_RNG_fingerprints_available": False,
    }
    dump(OUT / "recorded_order_check.json", result)
    return result


def synthetic_gradient_checks():
    cases = []
    for label, lengths, offsets in [
        ("mixed", [5, 7], [2, 3]),
        ("31_32_33", [31, 32, 33], [4, 5, 6]),
        ("exact_max", [6143, 6144], [2, 3]),
        ("minimal", [2, 3], [1, 2]),
    ]:
        seq = []
        for length, offset in zip(lengths, offsets):
            ids = [1 + j % 12 for j in range(length)]
            ids[-1] = 15
            seq.append((ids, offset))
        batch, bounds = next(iterate_batches(seq, len(seq), 6144, seed=0))
        logits = mx.zeros((len(seq), batch.shape[1] - 1, 16))
        loss, ntokens = corrected_loss(lambda x: logits, batch, bounds)
        grad = mx.grad(
            lambda z: corrected_loss(lambda x: z, batch, bounds)[0]
        )(logits)
        mx.eval(loss, ntokens, grad)
        pos = np.arange(1, batch.shape[1])[None, :]
        bound_array = np.array(bounds)
        mask = (pos >= bound_array[:, 0:1]) & (pos < bound_array[:, 1:])
        norm = np.array(mx.sum(mx.abs(grad), axis=-1))
        assert (norm[~mask] == 0).all() and (norm[mask] > 0).all()
        expected = sum(length - offset for length, offset in zip(lengths, offsets))
        assert ntokens.item() == expected
        assert math.isclose(loss.item(), math.log(16), rel_tol=1e-5)
        for i, (offset, length) in enumerate(bounds.tolist()):
            assert norm[i, offset - 1] > 0 and norm[i, length - 2] > 0
        cases.append({
            "case": label, "supervised_tokens": expected,
            "prompt_and_pad_gradient_max": float(norm[~mask].max())
            if (~mask).any() else 0.0,
            "first_assistant_and_EOS_nonzero": True, "loss": float(loss.item()),
        })
    batch, bounds = next(iterate_batches([([1, 2, 3, 4, 15], 2)], 1, 6144, seed=0))
    z = mx.zeros((1, batch.shape[1] - 1, 16))
    old = mx.grad(lambda v: default_loss(lambda x: v, batch, bounds)[0])(z)
    new = mx.grad(lambda v: corrected_loss(lambda x: v, batch, bounds)[0])(z)
    assert mx.sum(mx.abs(old[0, 4])).item() > 0
    assert mx.sum(mx.abs(new[0, 4])).item() == 0
    result = {"cases": cases, "old_padding_error_negative_control_reproduced": True,
              "corrected_padding_gradient_zero": True, "optimizer_updates": 0}
    dump(OUT / "synthetic_gradients.json", result)
    return result


def check_generation_inputs(tok, sets):
    manifest_path = H / "baseline_generation_manifest.json"
    manifest = read(manifest_path)
    assert manifest["passed"]
    cases = manifest["cases"]
    assert len(cases) == 23
    assert Counter(c["split"] for c in cases) == {"train": 3, "valid": 20}
    keys = [(c["split"], c["jsonl_row_index_zero_based"]) for c in cases]
    assert len(set(keys)) == 23
    assert sorted(i for split, i in keys if split == "valid") == list(range(20))
    rows = []
    for case in cases:
        split, row = case["split"], case["jsonl_row_index_zero_based"]
        sample = sets[split][row]
        prompt_sha = hashlib.sha256(sample["prompt"].encode()).hexdigest()
        assert prompt_sha == case["prompt_sha256"]
        assert case["settings"] == plan()["generation"]["generation_parameters"]
        assert case["adapter_sha256"] == plan()["baseline"]["adapter_sha256"]
        ids = tok.apply_chat_template(
            [{"role": "user", "content": sample["prompt"]}],
            add_generation_prompt=True, return_dict=False,
        )
        assert ids == case["input_ids"], (split, row, "baseline token mismatch")
        assert len(ids) + 4096 <= 16384, (split, row, "4096 context overflow")
        assert case["artifacts"], "Baseline provenance artifacts are required."
        for artifact in case["artifacts"]:
            assert sha(artifact["path"]) == artifact["sha256"]
        rows.append({
            "split": split, "row": row, "prompt_sha256": prompt_sha,
            "input_tokens": len(ids),
            "input_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "input_ids": ids, "baseline_prompt_and_token_array_identical": True,
            "within_4096_context_budget": True,
        })
    result = {"cases": rows, "baseline_generation_manifest_sha256": sha(manifest_path),
              "verified_cases": 23, "generated_notes": 0}
    dump(OUT / "generation_input_check.json", result)
    return result


def numpy_snapshot(tree):
    """Host copies for exact comparisons; these are never written as weights."""
    return {name: np.array(value, copy=True) for name, value in tree_flatten(tree)}


def exact_arrays(left, right, label):
    assert left.keys() == right.keys(), (label, "key mismatch")
    for key in left:
        a, b = left[key], right[key]
        assert a.dtype == b.dtype and a.shape == b.shape, (label, key, "type/shape")
        assert a.tobytes() == b.tobytes(), (label, key, "bitwise mismatch")


def run_disposable_arm(instrumented, batch, expected_tokens, expected_template):
    """One fresh model, one compiled update, then release all MLX model state."""
    global DISPOSABLE_UPDATES
    np.random.seed(0)
    mx.random.seed(0)
    started = time.perf_counter()
    model, tok = load_arm()
    assert tok.chat_template == expected_template
    # Installed mlx_lm.lora.train_model resets MLX RNG immediately before LoRA.
    mx.random.seed(0)
    model.freeze()
    linear_to_lora_layers(model, 16, config()["lora_parameters"])
    opt = optim.Adam(learning_rate=5e-6)
    if instrumented:
        opt = attach_gradient_audit(opt)
    initial_flat = dict(tree_flatten(model.trainable_parameters()))
    assert len(initial_flat) == 224
    mx.eval(initial_flat)
    initial_parameter_hashes = parameter_fingerprints(initial_flat)
    initial_rng_hashes = rng_fingerprints()
    initial_arrays = numpy_snapshot(model.trainable_parameters())
    all_initial = parameter_fingerprints(dict(tree_flatten(model.parameters())))
    frozen_initial = {key: value for key, value in all_initial.items()
                      if key not in initial_parameter_hashes}
    layer_type = type(model.layers[0])
    original_call = layer_type.__call__
    assert original_call.__name__ != "checkpointed_fn", (
        "Run preflight in a fresh process; layer already checkpoint-wrapped."
    )
    try:
        grad_checkpoint(model.layers[0])
        assert layer_type.__call__ is not original_call
        loss_value_and_grad = nn.value_and_grad(model, corrected_loss)
        grad_accum_steps = config()["grad_accumulation_steps"]
        state = [model.state, opt.state, mx.random.state]
        # Alias spelling intentionally matches the installed trainer's step AST.
        optimizer = opt

        @partial(mx.compile, inputs=state, outputs=state)
        def step(batch, prev_grad, do_update):
            (lvalue, toks), grad = loss_value_and_grad(model, *batch)

            if prev_grad is not None:
                grad = tree_map(lambda x, y: x + y, grad, prev_grad)

            if do_update:
                grad = average_gradients(grad)
                if grad_accum_steps > 1:
                    grad = tree_map(lambda x: x / grad_accum_steps, grad)
                optimizer.update(model, grad)
                grad = None

            return lvalue, toks, grad

        model.train()
        loss, ntokens, remaining_grad = step(batch, None, True)
        mx.eval(state, loss, ntokens, remaining_grad)
        DISPOSABLE_UPDATES += 1
        assert remaining_grad is None and int(opt.step.item()) == 1
        assert math.isfinite(float(loss.item())) and int(ntokens.item()) == expected_tokens
        after_flat = dict(tree_flatten(model.trainable_parameters()))
        assert all(bool(mx.all(mx.isfinite(v)).item()) for v in after_flat.values())
        after_arrays = numpy_snapshot(model.trainable_parameters())
        assert any(initial_arrays[k].tobytes() != after_arrays[k].tobytes()
                   for k in initial_arrays), "The disposable update changed no LoRA tensor."
        all_after = parameter_fingerprints(dict(tree_flatten(model.parameters())))
        frozen_after = {key: value for key, value in all_after.items()
                        if key not in after_flat}
        assert frozen_initial == frozen_after, "Frozen base parameters changed."
        ordinary_opt = {key: value for key, value in opt.state.items()
                        if key not in AUDIT_KEYS}
        optimizer_arrays = numpy_snapshot(ordinary_opt)
        diagnostic = {}
        if instrumented:
            diagnostic = {
                "gradient_norm": float(opt.state["e2_gradient_norm"].item()),
                "gradients_finite": bool(opt.state["e2_gradient_finite"].item()),
            }
            assert diagnostic["gradients_finite"]
            assert math.isfinite(diagnostic["gradient_norm"]) and diagnostic["gradient_norm"] > 0
        delta_squared = sum(
            float(np.square(after_arrays[k].astype(np.float64) -
                            initial_arrays[k].astype(np.float64)).sum())
            for k in initial_arrays
        )
        record = {
            "instrumented": instrumented, "disposable_optimizer_updates": 1,
            "initial_parameter_fingerprints": initial_parameter_hashes,
            "initial_rng_fingerprints": initial_rng_hashes,
            "initial_all_parameter_fingerprints": all_initial,
            "after_parameter_fingerprints": parameter_fingerprints(after_flat),
            "after_rng_fingerprints": rng_fingerprints(),
            "loss": float(loss.item()), "supervised_tokens": int(ntokens.item()),
            "trainable_tensors": len(after_flat), "frozen_parameters_unchanged": True,
            "adapter_delta_from_initial_norm": math.sqrt(delta_squared),
            "peak_memory_GB": mx.get_peak_memory() / 1e9,
            "elapsed_seconds": time.perf_counter() - started,
            **diagnostic,
        }
        comparison = {
            "parameters": after_arrays, "optimizer": optimizer_arrays,
            "loss": {"loss": np.array(loss), "ntokens": np.array(ntokens)},
        }
        dump(OUT / ("Qwen_instrumented.json" if instrumented else
                    "Qwen_uninstrumented.json"), record)
    finally:
        # grad_checkpoint mutates the layer CLASS, not just one model instance.
        # Undo it before constructing the second arm or returning to a caller.
        layer_type.__call__ = original_call
        assert layer_type.__call__ is original_call
    del model, tok, opt, optimizer, state, initial_flat, after_flat
    del loss_value_and_grad, step, initial_arrays
    gc.collect()
    mx.clear_cache()
    return record, comparison


def qwen_parity(caches, data_rows, expected_template):
    # Construct batch before seed reset so the main-initialization NumPy RNG
    # fingerprint is not contaminated by iterate_batches(seed=0).
    row = min(range(67), key=lambda i: (len(caches["train"][i][0]), i))
    ids, offset = caches["train"][row]
    batch = next(iterate_batches([(ids, offset)], 1, 6144, seed=0))
    expected_tokens = len(ids) - offset
    uninstrumented, u_arrays = run_disposable_arm(False, batch, expected_tokens, expected_template)
    instrumented, i_arrays = run_disposable_arm(True, batch, expected_tokens, expected_template)
    for key in [
        "initial_parameter_fingerprints", "initial_rng_fingerprints",
        "initial_all_parameter_fingerprints", "after_parameter_fingerprints",
        "after_rng_fingerprints",
    ]:
        assert uninstrumented[key] == instrumented[key], (key, "parity mismatch")
    for key in ["parameters", "optimizer", "loss"]:
        exact_arrays(u_arrays[key], i_arrays[key], key)
    result = {
        "passed": True, "comparison_policy": PARITY_POLICY,
        "train_row_zero_based": row,
        "encounter_id": next(r["encounter_id"] for r in data_rows
                             if r["split"] == "train" and r["row"] == row),
        "selection": "Shortest E3 Train token sequence, tie by row index",
        "sequence_tokens": len(ids), "supervised_tokens": expected_tokens,
        "parameters_bitwise_equal": True, "optimizer_state_bitwise_equal": True,
        "loss_bitwise_equal": True, "RNG_equal": True,
        "grad_checkpoint_restored_after_each_arm": True,
        "disposable_Qwen_updates": DISPOSABLE_UPDATES,
        "main_training_updates": 0, "generated_notes": 0,
        "instrumented_gradient_norm": instrumented["gradient_norm"],
        "historical_E2_initialization_identity_verified": False,
        "historical_limitation": "E2 initial LoRA/RNG fingerprints were not saved; "
                                 "these fingerprints establish E3 reproducibility only.",
    }
    assert DISPOSABLE_UPDATES == 2
    dump(OUT / "Qwen_optimizer_parity.json", result)
    del u_arrays, i_arrays
    gc.collect()
    return result, uninstrumented


def run():
    global OWN_OUT_CREATED
    no_main_artifacts()
    assert not OUT.exists() and not (H / "preflight_results.json").exists(), (
        "Preflight outputs already exist; never overwrite or silently retry."
    )
    OUT.mkdir(exist_ok=False)
    OWN_OUT_CREATED = True
    source_state = verify_sources()
    start_code_hashes = code_hashes()
    dump(OUT / "parity_policy_before_execution.json", PARITY_POLICY)
    dump(OUT / "code_hashes_before.json", start_code_hashes)
    event("E3_preflight_started", main_training_authorized=True,
          training_updates=0, disposable_Qwen_updates=0, generated_notes=0)
    configuration = check_config_and_loss()
    tok = tokenizer()
    sets, caches, data_rows = all_data_checks(tok)
    order = check_recorded_order(caches)
    synthetic = synthetic_gradient_checks()
    inputs = check_generation_inputs(tok, sets)
    event("E3_preflight_tokenizer_synthetic_passed", examples=87,
          validation_supervised_tokens=12419, baseline_cases=23,
          actual_E2_order_updates=201, training_updates=0, generated_notes=0)
    parity, initial = qwen_parity(caches, data_rows, tok.chat_template)
    no_main_artifacts()
    preservation = verify_sources()
    assert code_hashes() == start_code_hashes, "Code/config changed during preflight."
    result = {
        "completed_at": timestamp(), "passed": True,
        "training_updates": 0, "main_training_updates": 0,
        "disposable_Qwen_updates": DISPOSABLE_UPDATES, "generated_notes": 0,
        "all87_mask_template_passed": True, "candidate_validation_tokens": 12419,
        "actual_E2_training_order_verified": True,
        "actual_E2_order_sha256": order["actual_E2_log_sha256"],
        "case23_inputs_verified": True, "synthetic_gradient_cases": len(synthetic["cases"]),
        "configuration": configuration, "Qwen_optimizer_parity": parity,
        "initial_parameter_fingerprints": initial["initial_parameter_fingerprints"],
        "initial_rng_fingerprints": initial["initial_rng_fingerprints"],
        "code_hashes": start_code_hashes, "preservation": preservation,
        "Test1_used": False, "actual_main_training_path_not_executed": True,
        "model_weights_saved": False,
        "main_training_authorized_after_pass": True,
        "notes": "Two single-batch updates occurred only in disposable fresh models. "
                 "The main E3 optimizer, adapter directory and training history do not exist.",
    }
    dump(OUT / "preflight_results.json", result)
    dump(H / "preflight_results.json", result)
    event("E3_preflight_completed", passed=True, training_updates=0,
          disposable_Qwen_updates=DISPOSABLE_UPDATES, generated_notes=0)
    print(json.dumps({key: result[key] for key in (
        "passed", "training_updates", "disposable_Qwen_updates", "generated_notes",
        "candidate_validation_tokens", "actual_E2_training_order_verified",
        "case23_inputs_verified",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        run()
    except BaseException as exc:
        failure = {
            "failed_at": timestamp(), "passed": False, "error": repr(exc),
            "training_updates": 0, "disposable_Qwen_updates": DISPOSABLE_UPDATES,
            "generated_notes": 0, "automatic_retry": False,
        }
        # Failure records may be added only to the fresh preflight folder.
        if OWN_OUT_CREATED and not (OUT / "failure.json").exists():
            dump(OUT / "failure.json", failure)
        if OWN_OUT_CREATED:
            event("E3_preflight_error", **failure)
        raise
