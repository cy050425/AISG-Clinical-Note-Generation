import os,json,csv,hashlib,sys,math,traceback,importlib.metadata
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
H=Path(__file__).resolve().parent;P=H.parent/'protocol_v2_20261112'
E0=P/'main_runs/lora_20261112_030949_872564'
E0_ADAPTER=E0/'checkpoint_evaluation_20261112_041834_186085/selected_adapter'
def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def log(event,**x):
 r={'timestamp':now(),'experiment_id':'E1_padding_mask_fix','event':event,'directory':str(H),**x}
 for p in [H/'events.jsonl',H.parent/'Model_Development_Log.jsonl']:
  with p.open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 print(json.dumps(r,ensure_ascii=False),flush=True)
def csvout(p,rows):
 with Path(p).open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def protocol():return json.loads((P/'generation_protocol.json').read_text())
def verify():
 m=json.loads((H/'input_manifest.json').read_text())
 for p,v in m['protected_files'].items():assert sha(p)==v,p
 for p,v in m['versions'].items():assert importlib.metadata.version(p)==v,p
 return m
