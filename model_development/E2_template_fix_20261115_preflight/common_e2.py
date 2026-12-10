"""Isolated E2 helpers; imports never train, generate, or write existing files."""
import os,sys,json,hashlib,importlib.metadata
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false';sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;R=H.parent
OPENED=set();BLOCKED=[]
def audit(event,args):
 if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
  path=os.fsdecode(args[0]);absolute=str(Path(path).absolute())
  if 'test1' in absolute.lower():
   BLOCKED.append(absolute);raise PermissionError('Test1 file access is prohibited in E2')
  OPENED.add(absolute)
sys.addaudithook(audit)
def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False)
def event(name,**info):
 with (H/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'timestamp':now(),'event':name,**info},ensure_ascii=False)+'\n')
def plan():return read(H/'plan.json')
def config():return read(H/'effective_config.json')
def template():
 i=plan()['intervention'];assert sha(i['template_source'])==i['source_file_sha256']
 text=read(i['template_source'])['chat_template'];assert hashlib.sha256(text.encode()).hexdigest()==i['template_sha256'];return text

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
 set_template(tok);assert set(tok.eos_token_ids)=={151643,151645}
 return model,tok

def datasets(tok):
 from mlx_lm.tuner.datasets import CompletionsDataset
 result={}
 for split,n in [('train',67),('valid',20)]:
  path=Path(config()['data'])/(split+'.jsonl')
  rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
  assert len(rows)==n and all(set(x)=={'prompt','completion'} for x in rows)
  result[split]=CompletionsDataset(rows,tok,'prompt','completion',True)
 return result

def verify_sources():
 protected=read(H/'preservation_before.json');bad=[p for p,x in protected.items() if sha(p)!=x['sha256']]
 assert not bad,bad
 versions=read(R/'E1_padding_mask_fix_20261112_121033_287574/input_manifest.json')['versions']
 assert all(importlib.metadata.version(k)==v for k,v in versions.items())
 assert sha(H/'corrected_loss.py')==plan()['intervention']['loss_source_sha256']
 assert sha(Path(plan()['baseline']['adapter_path'])/'adapters.safetensors')==plan()['baseline']['adapter_sha256']
 return {'protected_files':len(protected),'unchanged':True,'versions':versions}

def code_hashes():return {p.name:sha(p) for p in H.iterdir() if p.suffix in {'.py','.json'} and p.name in ['common_e2.py','corrected_loss.py','train_e2.py','evaluate_e2.py','generate_e2.py','preflight_e2.py','effective_config.json','plan.json','case_manifest.json']}

def require_preflight():
 q=read(H/'preflight_results.json');assert q['passed'] and q['training_updates']==0
 assert q['code_hashes']==code_hashes(),'Code/config changed after preflight; new validation required.'
 verify_sources()

def attach_gradient_audit(optimizer):
 """Expose diagnostics in compiled optimizer state without changing Adam update math."""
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
