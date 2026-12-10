"""D3-B: three existing models x23 first generations, cap4096, zero retries/training/Test1."""
import os,sys,json,hashlib,csv,math,time,gc,argparse,traceback,importlib.metadata
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
RUN=Path(__file__).resolve().parent;ROOT=RUN.parent
E=ROOT/'E2_template_fix_20261115_preflight'
E1=ROOT/'E1_padding_mask_fix_20261112_121033_287574'
PLAN_DIR=ROOT/'E2_diagnosis_and_E3_plan_20261121'
D3A=ROOT/'D3A_EOS_prefix_diagnostics_20261121_004012'
EOS=[151643,151645];TAGS=['<tool_call>','</tool_call>','<think>','</think>']
OPENED=set();BLOCKED=[]
def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(name,data):
 with (RUN/name).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def emit(event,**kw):
 row={'timestamp':now(),'event':event,**kw}
 with (RUN/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
 print(json.dumps(row,ensure_ascii=False),flush=True)
def append(name,data):
 with (RUN/name).open('a',encoding='utf-8') as f:f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
def check_path(p,write=False):
 if not isinstance(p,(str,bytes,os.PathLike)):return
 raw=os.fsdecode(p);real=Path(raw).absolute().resolve()
 if 'test1' in raw.lower() or 'test1' in str(real).lower():
  BLOCKED.append({'path':raw,'reason':'Test1'});raise PermissionError('Test1 access forbidden')
 if write and not real.is_relative_to(RUN):
  BLOCKED.append({'path':raw,'reason':'write outside new run'});raise PermissionError('Write outside isolated run forbidden: '+str(real))
 if not write and real.is_relative_to(ROOT) and not real.is_relative_to(RUN) and str(real) not in PROTECTED:
  BLOCKED.append({'path':raw,'reason':'project read outside manifest'});raise PermissionError('Unlisted project input: '+str(real))
 return str(real)
def audit(event,args):
 if event=='open' and args:
  mode=args[1] if len(args)>1 else None;flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  p=check_path(args[0],writing)
  if p:OPENED.add(p)
 elif event in ['os.remove','os.rmdir','os.mkdir','os.chmod','os.utime'] and args:check_path(args[0],True)
 elif event in ['os.rename','os.replace'] and args:check_path(args[0],True);check_path(args[1],True)
 elif event in ['socket.connect','socket.connect_ex']:raise PermissionError('Offline diagnosis forbids network')
def protect_before():
 paths=set()
 for folder in [E,E1,PLAN_DIR,D3A]:
  for p in folder.rglob('*'):
   if p.is_file() and p.name!='.DS_Store' and '__pycache__' not in p.parts:
    assert 'test1' not in str(p).lower();paths.add(p.resolve())
 config=read(E/'effective_config.json')
 paths.add(Path(read(E/'plan.json')['intervention']['template_source']).resolve())
 for p in Path(config['model']).iterdir():
  if p.is_file():paths.add(p.resolve())
 for split in ['train','valid']:paths.add((Path(config['data'])/(split+'.jsonl')).resolve())
 package=Path(__import__('importlib').util.find_spec('mlx_lm').origin).parent.parent
 for rel in ['mlx_lm/generate.py','mlx_lm/sample_utils.py','mlx_lm/models/cache.py','mlx_lm/models/qwen3.py','mlx_lm/tokenizer_utils.py','mlx_lm/tuner/datasets.py','mlx_lm/utils.py']:
  paths.add(package/rel)
 data={str(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(paths)}
 dump('preservation_before.json',data);return data
def finish_preservation(name):
 changed=[p for p,d in PROTECTED.items() if sha(p)!=d['sha256']]
 dump(name,{'timestamp':now(),'protected_files':len(PROTECTED),'changed':changed,'all_unchanged':not changed,'blocked_accesses':BLOCKED,'Test1_opened':False,'optimizer_updates':0,'retry_attempts':0,'opened_project_inputs':sorted(p for p in OPENED if p.startswith(str(ROOT)) and not p.startswith(str(RUN)))})
 assert not changed,changed
 assert not BLOCKED,BLOCKED
def suffix(ids):
 for period in range(1,min(1024,len(ids)//4)+1):
  start=len(ids)-period
  while start>0 and ids[start-1]==ids[start-1+period]:start-=1
  if len(ids)-start>=max(256,4*period):return {'period_tokens':period,'start_zero_based':start,'suffix_tokens':len(ids)-start,'fraction':(len(ids)-start)/len(ids)}
 return None
def metrics(ids,raw,finish):
 assert 1<=len(ids)<=4096
 assert not any(t in EOS for t in ids[:-1])
 eos=finish=='stop' and ids[-1] in EOS
 assert eos or (finish=='length' and len(ids)==4096 and ids[-1] not in EOS)
 content=ids[:-1] if eos else ids
 grams=[tuple(content[i:i+4]) for i in range(max(0,len(content)-3))]
 repeat=1-len(set(grams))/len(grams) if grams else 0.
 per=suffix(content)
 return {'EOS':eos,'finish_reason':finish,'terminal_token_id':ids[-1],'output_tokens':len(ids),'content_tokens':len(content),'empty':not raw.strip(),'EOS_only':eos and not content,'short_under4tokens':len(content)<4,'rep4':repeat,'unique_token_ratio':len(set(content))/len(content) if content else 0.,'unexpected_tags':{t:raw.count(t) for t in TAGS},'raw_characters':len(raw),'periodic_suffix':per,'periodic_suffix_fraction':per['fraction'] if per else 0.}
def prepare():
 global PROTECTED
 PROTECTED=protect_before();sys.addaudithook(audit);(RUN/'events.jsonl').touch(exist_ok=False)
 p=read(E/'plan.json');cfg=read(E/'effective_config.json');g=p['generation']['generation_parameters']
 assert g['temperature']==0 and g['top_p']==1 and g['top_k']==0 and g['min_p']==0 and g['prefill_step_size']==512
 assert g['max_output_tokens']==4096 and set(g['eos_token_ids'])==set(EOS)
 assert g['repetition_penalty'] is None and g['presence_penalty']==g['frequency_penalty']==0 and g['extra_stop_strings']==[]
 assert g['max_kv_size'] is None and g['kv_bits'] is None
 versions=read(E1/'input_manifest.json')['versions'];assert all(importlib.metadata.version(k)==v for k,v in versions.items())
 assert read(D3A/'completion.json')['status']=='complete'
 assert sha(p['intervention']['template_source'])==p['intervention']['source_file_sha256']
 template=read(p['intervention']['template_source'])['chat_template'];assert hashlib.sha256(template.encode()).hexdigest()==p['intervention']['template_sha256']
 from mlx_lm.utils import load_tokenizer,load_config
 tok=load_tokenizer(Path(cfg['model']),{'local_files_only':True,'trust_remote_code':False},eos_token_ids=load_config(Path(cfg['model']))['eos_token_id'])
 tok.chat_template=template;assert set(tok.eos_token_ids)==set(EOS)
 data={}
 for split,n in [('train',67),('valid',20)]:
  data[split]=[json.loads(x) for x in (Path(cfg['data'])/(split+'.jsonl')).read_text().splitlines() if x.strip()]
  assert len(data[split])==n and all(set(x)=={'prompt','completion'} for x in data[split])
 selection=read(E/'evaluation/selection.json');model_specs=[]
 for label,arm,step in [('Base','Base',0),('E2-67','E2',67),('E2-201','E2',201)]:
  row=[x for x in selection['scores'] if x['arm']==arm and x['step']==step][0]
  if row['adapter_path']:assert sha(Path(row['adapter_path'])/'adapters.safetensors')==row['adapter_sha256']
  model_specs.append({'model':label,'adapter_path':row['adapter_path'],'adapter_sha256':row['adapter_sha256']})
 paired=list(csv.DictReader((E/'continuation_20261115/paired_results_with_encounter_ids.csv').open()))
 d3a_inputs=read(D3A/'inputs_manifest.json');old_ref={(r['split'],r['row_index']):r for r in d3a_inputs['reference_cases']}
 cases=[];baseline=[]
 for oldcase in read(E/'case_manifest.json')['cases']:
  split=oldcase['split'];idx=oldcase['jsonl_row_index_zero_based']
  mapping=[x for x in paired if x['split']==split and int(x['row_zero_based'])==idx];assert len(mapping)==1
  cid=mapping[0]['encounter_id'];prompt=data[split][idx]['prompt']
  prompt_sha=hashlib.sha256(prompt.encode()).hexdigest();assert prompt_sha==oldcase['prompt_sha256']
  ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,return_dict=False)
  assert len(ids)+4096<=16384
  prev=old_ref[(split,idx)];assert prev['encounter_id']==cid and prev['ids'][:prev['offset']]==ids
  c={'encounter_id':cid,'split':split,'jsonl_row_index_zero_based':idx,'E1_anchor_case':oldcase['E1_anchor_case'],'prompt':prompt,'prompt_sha256':prompt_sha,'input_ids':ids,'input_ids_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()}
  cases.append(c)
  for label,arm in [('E1-134','E1_fixed134'),('E2-134','E2_fixed134')]:
   folder=E/'generation'/f'{split}_{idx:03d}_{arm}_4096'
   req=read(folder/'request.json');res=read(folder/'result.json')
   assert req['case']['input_ids']==ids and req['case']['prompt']==prompt and req['settings']==g and req['budget']==4096
   expected=[x for x in selection['scores'] if x['arm']==label.split('-')[0] and x['step']==134][0]
   assert req['adapter_sha256']==expected['adapter_sha256']
   assert sha(Path(expected['adapter_path'])/'adapters.safetensors')==expected['adapter_sha256']
   stream=[json.loads(x) for x in (folder/'tokens.jsonl').read_text().splitlines()]
   oldids=[x['id'] for x in stream];raw=(folder/'raw_output.txt').read_text()
   assert sha(folder/'raw_output.txt')==res['raw_sha256']
   assert all(x['finish_reason'] is None for x in stream[:-1])
   computed=metrics(oldids,raw,stream[-1]['finish_reason'])
   for key in ['EOS','finish_reason','terminal_token_id','output_tokens','empty','short_under4tokens','unexpected_tags']:assert computed[key]==res[key],(cid,label,key)
   assert abs(computed['rep4']-res['rep4'])<1e-12
   baseline.append({'model':label,'encounter_id':cid,'split':split,'jsonl_row_index_zero_based':idx,'origin':'reused_historical_first_attempt','budget':4096,'input_ids_sha256':c['input_ids_sha256'],'prompt_sha256':prompt_sha,'adapter_sha256':req['adapter_sha256'],**computed,'raw_sha256':sha(folder/'raw_output.txt'),'tokens_sha256':sha(folder/'tokens.jsonl'),'request_sha256':sha(folder/'request.json'),'source_directory':str(folder)})
 assert len(cases)==23 and len({x['encounter_id'] for x in cases})==23
 assert sum(x['split']=='valid' for x in cases)==20 and sum(x['split']=='train' for x in cases)==3
 assert len(baseline)==46
 import statistics
 e1median=statistics.median(x['rep4'] for x in baseline if x['model']=='E1-134' and x['split']=='valid')
 assert abs(e1median-0.14954229797979796)<1e-12
 dump('baseline_results.json',baseline)
 dump('inputs_manifest.json',{'cases':cases,'models':model_specs,'base_model':cfg['model'],'template':template,'versions':versions,'generation_settings':g,'expected_new_attempts':69,'expected_reused_attempts':46,'validation_E1_rep4_median':e1median})
 dump('execution_protocol.json',{'stage':'D3-B only','authorization':'User explicitly requested Base/E2-67/E2-201 xsame23, cap4096, no retry, no training, noTest1, preserve existing files.','created_at':now(),'runner_sha256':sha(__file__),'source_plan_sha256':sha(PLAN_DIR/'next_experiment_plan.json'),'models':[x['model'] for x in model_specs],'attempts_per_model':23,'max_attempts':69,'max_output_tokens':4096,'max_total_returned_tokens':282624,'retry_attempts':0,'length_finish_policy':'Save failure and continue next independent first attempt; do not retry or change settings.','hard_stop':['hash/version/prompt mismatch','nonfinite model/logprobs','wrong EOS/finish/token accounting','context overflow/input truncation','runtime error','Test1/unlisted project file access','attempt to write outside new run'],'generation':'Installed stream_generate, same512 prefill, fresh cache, no processors/draft/extra stops; seed0 everycase.','training':False,'Test1':False,'raw_output_postprocessing':False,'historical_E2_selection_unchanged':True,'scope_after_run':'Report and recommend only; no automatic additional experiment.'})
 finish_preservation('preflight_preservation.json');emit('preflight_passed',new_attempts=69,reused_attempts=46,protected_files=len(PROTECTED))
def run():
 global PROTECTED
 PROTECTED=read(RUN/'preservation_before.json');sys.addaudithook(audit)
 inp=read(RUN/'inputs_manifest.json');proto=read(RUN/'execution_protocol.json')
 assert sha(__file__)==proto['runner_sha256']
 assert all(sha(p)==d['sha256'] for p,d in PROTECTED.items())
 assert all(importlib.metadata.version(k)==v for k,v in inp['versions'].items())
 import numpy as np
 import mlx.core as mx
 from mlx_lm import load,stream_generate
 from mlx_lm.sample_utils import make_sampler
 from mlx.utils import tree_flatten
 (RUN/'results.jsonl').touch(exist_ok=False);(RUN/'generation').mkdir()
 rows=[];g=inp['generation_settings']
 emit('generation_started',models=[m['model'] for m in inp['models']],attempts=69,budget=4096,retries=0)
 for spec in inp['models']:
  label=spec['model'];emit('model_loading',model=label)
  model,tok=load(inp['base_model'],adapter_path=spec['adapter_path'],tokenizer_config={'local_files_only':True,'trust_remote_code':False})
  model.eval();tok.chat_template=inp['template'];assert set(tok.eos_token_ids)==set(EOS)
  assert all(bool(mx.all(mx.isfinite(v)).item()) for _,v in tree_flatten(model.parameters()))
  if spec['adapter_path']:assert sha(Path(spec['adapter_path'])/'adapters.safetensors')==spec['adapter_sha256']
  for c in inp['cases']:
   folder=RUN/'generation'/f"{c['split']}_{c['jsonl_row_index_zero_based']:03d}_{label}_4096";folder.mkdir()
   assert tok.apply_chat_template([{'role':'user','content':c['prompt']}],add_generation_prompt=True,return_dict=False)==c['input_ids']
   assert hashlib.sha256(c['prompt'].encode()).hexdigest()==c['prompt_sha256']
   assert len(c['input_ids'])+4096<=16384
   if spec['adapter_path']:assert sha(Path(spec['adapter_path'])/'adapters.safetensors')==spec['adapter_sha256']
   dump(str(folder.relative_to(RUN)/'request.json'),{'case':c,'model':label,'budget':4096,'attempt_number':1,'settings':g,'adapter_sha256':spec['adapter_sha256'],'base_model':inp['base_model']})
   np.random.seed(0);mx.random.seed(0);ids=[];parts=[];last=None;t0=time.perf_counter()
   emit('case_started',model=label,case=c['encounter_id'],split=c['split'],completed_attempts=len(rows))
   with (folder/'raw_output.txt').open('x',encoding='utf-8') as f,(folder/'tokens.jsonl').open('x',encoding='utf-8') as tf:
    for x in stream_generate(model,tok,prompt=c['input_ids'],max_tokens=4096,sampler=make_sampler(temp=g['temperature'],top_p=g['top_p'],top_k=g['top_k'],min_p=g['min_p']),prefill_step_size=512,max_kv_size=None):
     # Observe log probabilities without changing logits or sampler.
     assert bool(mx.all(mx.isfinite(x.logprobs)).item()),'Nonfinite log probabilities'
     ids.append(int(x.token));parts.append(x.text)
     assert len(ids)<=4096
     f.write(x.text);f.flush();tf.write(json.dumps({'id':int(x.token),'finish_reason':x.finish_reason})+'\n');tf.flush();last=x
     if len(ids)%512==0:emit('case_progress',model=label,case=c['encounter_id'],output_tokens=len(ids),seconds=round(time.perf_counter()-t0,2))
   assert last is not None and len(ids)==last.generation_tokens
   assert last.prompt_tokens==len(c['input_ids'])
   assert (folder/'raw_output.txt').read_text()==''.join(parts)
   raw=''.join(parts);computed=metrics(ids,raw,last.finish_reason)
   row={'model':label,'encounter_id':c['encounter_id'],'split':c['split'],'jsonl_row_index_zero_based':c['jsonl_row_index_zero_based'],'origin':'new_first_attempt','budget':4096,'input_ids_sha256':c['input_ids_sha256'],'prompt_sha256':c['prompt_sha256'],'adapter_sha256':spec['adapter_sha256'],**computed,'seconds':time.perf_counter()-t0,'raw_sha256':sha(folder/'raw_output.txt'),'tokens_sha256':sha(folder/'tokens.jsonl'),'request_sha256':sha(folder/'request.json'),'source_directory':str(folder)}
   dump(str(folder.relative_to(RUN)/'result.json'),row);append('results.jsonl',row);rows.append(row);mx.clear_cache()
   emit('case_completed',model=label,case=c['encounter_id'],EOS=row['EOS'],tokens=len(ids),rep4=round(row['rep4'],6),completed_attempts=len(rows),seconds=round(row['seconds'],2))
  emit('model_completed',model=label,cases=23,EOS=sum(x['EOS'] for x in rows if x['model']==label),peak_memory_GB=mx.get_peak_memory()/1e9)
  del model,tok;gc.collect();mx.clear_cache()
 assert len(rows)==69 and len({(x['model'],x['encounter_id']) for x in rows})==69
 assert sum(x['output_tokens'] for x in rows)<=282624
 baseline=read(RUN/'baseline_results.json');combined=baseline+rows
 assert len(combined)==115 and len({(x['model'],x['encounter_id']) for x in combined})==115
 for label in ['Base','E1-134','E2-67','E2-134','E2-201']:
  r=[x for x in combined if x['model']==label];assert len(r)==23 and sum(x['split']=='valid' for x in r)==20
 dump('all_model_results.json',combined)
 finish_preservation('final_preservation.json')
 dump('completion.json',{'timestamp':now(),'status':'complete','new_attempts':69,'reused_attempts':46,'combined_results':115,'new_output_tokens':sum(x['output_tokens'] for x in rows),'retry_attempts':0,'optimizer_updates':0,'Test1_opened':False,'extra_experiments_started':False,'historical_E2_selection_unchanged':True})
 emit('generation_completed',new_attempts=69,reused_attempts=46,combined_results=115,retries=0)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args()
 assert args.prepare != args.run,'Choose exactly one mode'
 try:
  if args.prepare:prepare()
  else:run()
 except BaseException as exc:
  try:
   dump('failure_'+datetime.now().strftime('%H%M%S')+'.json',{'timestamp':now(),'error':repr(exc),'traceback':traceback.format_exc(),'blocked_accesses':BLOCKED,'automatic_retry':False})
   if 'PROTECTED' in globals():finish_preservation('failure_preservation_'+datetime.now().strftime('%H%M%S')+'.json')
  except BaseException:pass
  raise
