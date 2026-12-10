"""Isolated E3 helpers: pinned local inputs and writes confined to this new run."""
import os, sys, json, hashlib, importlib.metadata
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent
R=H.parent.parent
OPENED=set()
BLOCKED=[]
def inside(path):
    return Path(path).resolve().is_relative_to(H)
def audit(name,args):
    if name=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
        path=Path(os.fsdecode(args[0])).absolute()
        if 'test1' in str(path).lower():
            BLOCKED.append(str(path))
            raise PermissionError('Test1 file access is prohibited in E3')
        mode=args[1] if len(args)>1 else None
        flags=args[2] if len(args)>2 else 0
        write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        if write and not inside(path):
            BLOCKED.append(str(path))
            raise PermissionError('E3 write outside isolated run: '+str(path))
        OPENED.add(str(path))
sys.addaudithook(audit)
def now():
    return datetime.now(ZoneInfo('America/New_York')).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):
    return json.loads(Path(p).read_text())
def dump(p,x):
    assert inside(p)
    with Path(p).open('x',encoding='utf-8') as f:
        json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def event(name,**info):
    with (H/'events.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps({'timestamp':now(),'event':name,**info},ensure_ascii=False,allow_nan=False)+'\n')
def plan():
    return read(H/'plan.json')
def config():
    return read(H/'effective_config.json')
def template():
    i=plan()['intervention']
    assert sha(i['template_source'])==i['source_file_sha256']
    value=read(i['template_source'])['chat_template']
    assert hashlib.sha256(value.encode()).hexdigest()==i['template_sha256']
    return value
def set_template(tok):
    tok.chat_template=template()
    assert tok.chat_template==template()
    return tok
def tokenizer(candidate=True):
    from mlx_lm.utils import load_tokenizer,load_config
    path=Path(config()['model'])
    tok=load_tokenizer(path,{'local_files_only':True,'trust_remote_code':False},eos_token_ids=load_config(path)['eos_token_id'])
    if candidate:set_template(tok)
    assert set(tok.eos_token_ids)=={151643,151645}
    return tok
def load_arm(adapter=None):
    from mlx_lm import load
    model,tok=load(config()['model'],adapter_path=str(adapter) if adapter else None,tokenizer_config={'local_files_only':True,'trust_remote_code':False})
    set_template(tok)
    assert set(tok.eos_token_ids)=={151643,151645}
    return model,tok
def datasets(tok):
    from mlx_lm.tuner.datasets import CompletionsDataset
    result=[]
    for split,n in [('train',67),('valid',20)]:
        path=Path(config()['data'])/(split+'.jsonl')
        rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        assert len(rows)==n and all(set(x)=={'prompt','completion'} for x in rows)
        result.append(CompletionsDataset(rows,tok,'prompt','completion',True))
    return tuple(result)
def verify_sources():
    protected=read(H/'preservation_before.json')
    bad=[p for p,x in protected.items() if sha(p)!=x['sha256']]
    assert not bad,bad
    versions=read(H/'environment_manifest.json')['versions']
    assert all(importlib.metadata.version(k)==v for k,v in versions.items())
    assert sha(H/'corrected_loss.py')==plan()['intervention']['loss_source_sha256']
    assert sha(Path(plan()['baseline']['adapter_path'])/'adapters.safetensors')==plan()['baseline']['adapter_sha256']
    assert not BLOCKED,BLOCKED
    return {'protected_files':len(protected),'unchanged':True,'versions':versions}
CODE_FILES=('common_e3.py','corrected_loss.py','train_e3.py','evaluate_e3.py','generate_e3.py','preflight_e3.py','effective_config.json','plan.json','case_manifest.json','expected_training_order.json','baseline_generation_manifest.json','preservation_before.json','environment_manifest.json')
def code_hashes():
    return {name:sha(H/name) for name in CODE_FILES}
def require_preflight():
    q=read(H/'preflight_results.json')
    assert q['passed']
    assert q.get('main_training_updates',q.get('training_updates'))==0
    assert q['code_hashes']==code_hashes(),'Code/config changed after preflight; revalidation required.'
    verify_sources()
def parameter_fingerprints(flatdict):
    """Raw uint8 view does not change values or consume RNG."""
    import mlx.core as mx
    import numpy as np
    mx.eval(list(flatdict.values()))
    return {name:hashlib.sha256(np.asarray(value.view(mx.uint8)).tobytes()).hexdigest()
            for name,value in sorted(flatdict.items())}
def rng_fingerprints():
    import numpy as np
    import mlx.core as mx
    ns=np.random.get_state()
    nd={'algorithm':ns[0],'keys':ns[1].tolist(),'position':int(ns[2]),'has_gauss':int(ns[3]),'cached_gaussian':float(ns[4])}
    ms=[np.asarray(x).tolist() for x in mx.random.state]
    encode=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return {'numpy_sha256':encode(nd),'mlx_sha256':encode(ms)}
def attach_gradient_audit(optimizer):
    """Identical to E2 instrumentation; changes diagnostics only."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    original=optimizer.update
    optimizer.state['e2_gradient_norm']=mx.array(0.,mx.float32)
    optimizer.state['e2_gradient_finite']=mx.array(True)
    def update(model,gradients):
        arrays=[g for _,g in tree_flatten(gradients)]
        optimizer.state['e2_gradient_norm']=mx.sqrt(sum(mx.sum(g.astype(mx.float32)**2) for g in arrays))
        optimizer.state['e2_gradient_finite']=mx.all(mx.stack([mx.all(mx.isfinite(g)) for g in arrays]))
        return original(model,gradients)
    optimizer.update=update
    return optimizer
