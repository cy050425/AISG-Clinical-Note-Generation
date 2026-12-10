import csv,hashlib,importlib.metadata,json,sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
HERE=Path(__file__).resolve().parent
PROTOCOL=HERE.parent/'protocol_v2_20261112'
MODEL_MANIFEST=PROTOCOL/'main_runs/lora_20261112_030949_872564/analysis/selected_model_manifest.json'
EXPECTED_ADAPTER_SHA='1df2afa476d57ec7a5ea10605fcc63a5cdfdaa4b054be4717371f4f78442fb10'
EXPECTED_PROTOCOL_SHA='3f62548216328830240be125d660815d94a475630b4379f91b82cb31f230d815'
def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def text_sha(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def dump(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def jsonl(path,rows):
    with Path(path).open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
def read_jsonl(path):return [json.loads(l) for l in Path(path).read_text().splitlines()]
def csv_write(path,rows):
    assert rows
    with Path(path).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with Path(path).open(encoding='utf-8',newline='') as f:loaded=list(csv.DictReader(f))
    assert len(loaded)==len(rows)
    for before,after in zip(rows,loaded):
        for k,value in before.items():assert after[k]==('' if value is None else str(value)),k

def log(event,**info):
    row={'timestamp':now(),'event':event,'run':str(HERE),**info}
    line=json.dumps(row,ensure_ascii=False)+'\n'
    for p in (HERE/'events.jsonl',HERE.parent/'Model_Development_Log.jsonl'):
        with p.open('a',encoding='utf-8') as f:f.write(line)
    print(json.dumps(row,ensure_ascii=False),flush=True)

def verify_environment():
    model=json.loads(MODEL_MANIFEST.read_text())
    assert sys.version_info[:3]==(3,13,5)
    for name,version in model['versions'].items():assert importlib.metadata.version(name)==version,(name,version)
    assert sha(PROTOCOL/'generation_protocol.json')==EXPECTED_PROTOCOL_SHA==model['generation_protocol_sha256']
    assert sha(Path(model['adapter_directory'])/'adapters.safetensors')==EXPECTED_ADAPTER_SHA==model['adapter_weights_sha256']
    assert sha(Path(model['adapter_directory'])/'adapter_config.json')==model['adapter_config_sha256']
    source=json.loads((PROTOCOL/'input_manifest.json').read_text())
    for path,meta in source['files'].items():assert sha(path)==meta['sha256'],path
    return model,source
