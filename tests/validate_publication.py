"""Validate this public research snapshot; never import or execute research runners."""
import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {'.git', '.venv', '__pycache__', 'artifacts', 'local', 'eda_output'}

def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file()
                  and not any(x in IGNORED for x in p.relative_to(ROOT).parts))

def read_json(path):
    return json.loads((ROOT / path).read_text())

def read_csv(path):
    with (ROOT / path).open(newline='') as f:
        return list(csv.DictReader(f))

def main():
    counts = {'python': 0, 'json': 0, 'jsonl': 0, 'notebooks': 0, 'local_links': 0}
    for p in files():
        rel = str(p.relative_to(ROOT))
        assert not p.is_symlink(), rel
        assert p.stat().st_size < 5 * 1024 * 1024, ('oversize', rel)
        assert p.suffix not in {'.safetensors', '.npz', '.xlsx', '.docx', '.zip', '.pem', '.key'}, rel
        if p.suffix == '.png':
            continue
        text = p.read_text()
        # Actual home prefixes and recognizable credential formats, not variable names.
        assert not re.search(r'/(?:Users|home)/[^\s/]+', text), ('private path', rel)
        assert not re.search(r'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY', text), ('credential pattern', rel)
        if p.suffix == '.py':
            tree = ast.parse(text, filename=rel)
            compile(tree, rel, 'exec')
            counts['python'] += 1
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in {
                    'common', 'common_e1', 'common_e2', 'common_e3',
                    'run_planned_training', 'independent_vector_check', 'corrected_loss', 'train_e2', 'evaluate_e2'}:
                    assert (p.parent / (node.module + '.py')).exists(), (rel, node.module)
        elif p.suffix == '.json':
            json.loads(text); counts['json'] += 1
        elif p.suffix == '.jsonl':
            for line in text.splitlines():
                if line.strip(): json.loads(line)
            counts['jsonl'] += 1
        elif p.suffix == '.ipynb':
            nb = json.loads(text); counts['notebooks'] += 1
            for cell in nb['cells']:
                assert not cell.get('outputs') and cell.get('execution_count') is None
                assert not cell.get('attachments')
        elif p.suffix == '.md':
            for target in re.findall(r'\]\(([^)]+)\)', text):
                target = unquote(target.split('#')[0])
                if not target or '://' in target or target.startswith('mailto:'): continue
                assert (p.parent / target).exists(), ('broken local link', rel, target)
                counts['local_links'] += 1
    manifest = read_json('docs/source_manifest.json')
    for row in manifest:
        data = (ROOT / row['published']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row['published_sha256'], row['published']
    e0 = 'model_development/protocol_v2_20261112/main_runs/lora_20261112_030949_872564'
    e1 = 'model_development/E1_padding_mask_fix_20261112_121033_287574'
    e2 = 'model_development/E2_template_fix_20261115_preflight'
    e3 = 'model_development/E3_LR_20261208'
    for name, base in [('E0', e0), ('E1', e1), ('E2', e2), ('E3', e3)]:
        rows = [json.loads(s) for s in (ROOT / base / 'metrics.jsonl').read_text().splitlines()]
        train = [x for x in rows if x['kind'] == 'train']
        valid = [x for x in rows if x['kind'] == 'validation_online']
        assert [x['iteration'] for x in train] == list(range(1, 202)), name
        assert [x['iteration'] for x in valid] == [0, 66, 133, 200], name
        assert all(math.isfinite(x['train_loss']) for x in train), name
        config = read_json(base + '/effective_config.json')
        assert config == read_json('configs/' + name + '/effective_config.json'), name
        assert config['iters'] == 201 and config['seed'] == 0 and config['batch_size'] == 1
        assert config['max_seq_length'] == 6144
        assert config['learning_rate'] == (5e-6 if name == 'E3' else 1e-5)
    mask = read_csv(e1 + '/mask_comparison_all87.csv')
    assert len(mask) == 87
    assert sum(int(x['padding_before']) for x in mask) == 87
    assert sum(int(x['padding_after']) for x in mask) == 0
    assert all(x[k] == 'True' for x in mask for k in ['assistant_first_included', 'EOS_included', 'prompt_excluded'])
    scores = read_csv(e1 + '/evaluation/checkpoint_scores.csv')
    expected = {('Base', '0'): 2.003015041, ('E0', '134'): .948432982, ('E1', '134'): .947735846}
    for row in scores:
        assert int(row['supervised_tokens']) == 12499 and int(row['validation_examples']) == 20
        key = (row['arm'], row['step'])
        if key in expected: assert abs(float(row['validation_loss']) - expected[key]) < 1e-9
    s2 = read_json(e2 + '/evaluation/selection.json')
    assert s2['selected']['step'] == 134
    assert all(x['supervised_tokens'] == 12419 for x in s2['scores'])
    s3 = read_json(e3 + '/analysis/summary.json')
    assert s3['E3_loss_selected_step'] == 201
    assert s3['verification']['new_attempts'] == 46
    assert s3['verification']['reused_E2_attempts'] == 23
    assert [s3['arms'][k]['all23_EOS_count'] for k in ['E2_fixed134','E3_fixed134','E3_selected']] == [17,12,15]
    assert all(not x['technical_gates_passed'] for x in s3['arms'].values())
    print(json.dumps({'status': 'passed', 'files': len(files()), 'copied_artifacts': len(manifest),
                      **counts, 'model_loads': 0, 'training_updates': 0, 'generation_attempts': 0}, indent=2))

if __name__ == '__main__':
    main()
