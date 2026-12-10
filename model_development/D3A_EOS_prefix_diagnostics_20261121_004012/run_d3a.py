"""D3-A only: readonly existing weights/data; forced saved-prefix replay, no sampling/training."""
import os,sys,json,hashlib,csv,math,time,gc,argparse,traceback,importlib.metadata
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
RUN=Path(__file__).resolve().parent
ROOT=RUN.parent
E=ROOT/'E2_template_fix_20261115_preflight'
E1=ROOT/'E1_padding_mask_fix_20261112_121033_287574'
PLAN_DIR=ROOT/'E2_diagnosis_and_E3_plan_20261121'
EOS=[151643,151645]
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
 record={'timestamp':now(),'event':event,**kw}
 with (RUN/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
 print(json.dumps(record,ensure_ascii=False),flush=True)
def append(name,x):
 with (RUN/name).open('a',encoding='utf-8') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
def check_path(p,write=False):
 if not isinstance(p,(str,bytes,os.PathLike)):return
 raw=os.fsdecode(p); absolute=Path(raw).absolute();real=absolute.resolve()
 if 'test1' in raw.lower() or 'test1' in str(real).lower():
  BLOCKED.append({'path':raw,'reason':'Test1'});raise PermissionError('Test1 access forbidden')
 if write and not real.is_relative_to(RUN):
  BLOCKED.append({'path':raw,'reason':'write outside new run'});raise PermissionError('Write outside isolated run forbidden: '+str(real))
 if not write and real.is_relative_to(ROOT) and not real.is_relative_to(RUN) and str(real) not in PROTECTED:
  BLOCKED.append({'path':raw,'reason':'read outside approved file manifest'});raise PermissionError('Unlisted project input: '+str(real))
 return str(real)
def audit(event,args):
 if event=='open' and args:
  mode=args[1] if len(args)>1 else None; flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  resolved=check_path(args[0],writing)
  if resolved:OPENED.add(resolved)
 elif event in ['os.remove','os.rmdir','os.mkdir','os.chmod','os.utime'] and args:check_path(args[0],True)
 elif event in ['os.rename','os.replace'] and args:
  check_path(args[0],True);check_path(args[1],True)
 elif event.startswith('socket.') and event in ['socket.connect','socket.connect_ex']:
  raise PermissionError('Network prohibited during offline diagnosis')
def protect_before():
 paths=set()
 for folder in [E,E1,PLAN_DIR]:
  for p in folder.rglob('*'):
   if p.is_file() and p.name!='.DS_Store' and '__pycache__' not in p.parts:
    assert 'test1' not in str(p).lower()
    paths.add(p.resolve())
 config=read(E/'effective_config.json')
 paths.add(Path(read(E/'plan.json')['intervention']['template_source']).resolve())
 for p in Path(config['model']).iterdir():
  if p.is_file():paths.add(p.resolve())
 for split in ['train','valid']:paths.add((Path(config['data'])/(split+'.jsonl')).resolve())
 package=Path(__import__('importlib').util.find_spec('mlx_lm').origin).parent.parent
 for rel in ['mlx_lm/generate.py','mlx_lm/sample_utils.py','mlx_lm/models/cache.py','mlx_lm/models/qwen3.py','mlx_lm/tuner/datasets.py','mlx_lm/tuner/trainer.py','mlx_lm/utils.py','mlx/nn/losses.py']:
  paths.add(package/rel)
 result={str(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(paths)}
 dump('preservation_before.json',result);return result
def finish_preservation(label):
 changed=[p for p,d in PROTECTED.items() if sha(p)!=d['sha256']]
 dump(label,{'timestamp':now(),'protected_files':len(PROTECTED),'changed':changed,'all_unchanged':not changed,'blocked_accesses':BLOCKED,'opened_project_inputs':sorted(x for x in OPENED if x.startswith(str(ROOT)) and not x.startswith(str(RUN))),'Test1_opened':False,'optimizer_updates':0,'new_generated_notes':0})
 assert not changed,changed
 assert not BLOCKED,BLOCKED
def prepare():
 global PROTECTED
 PROTECTED=protect_before();sys.addaudithook(audit)
 for name in ['events.jsonl']:(RUN/name).touch(exist_ok=False)
 plan=read(PLAN_DIR/'next_experiment_plan.json');p=read(E/'plan.json');cfg=read(E/'effective_config.json')
 versions=read(E1/'input_manifest.json')['versions']
 assert all(importlib.metadata.version(k)==v for k,v in versions.items())
 assert sha(p['intervention']['template_source'])==p['intervention']['source_file_sha256']
 template=read(p['intervention']['template_source'])['chat_template']
 assert hashlib.sha256(template.encode()).hexdigest()==p['intervention']['template_sha256']
 from mlx_lm.utils import load_tokenizer,load_config
 from mlx_lm.tuner.datasets import CompletionsDataset
 tok=load_tokenizer(Path(cfg['model']),{'local_files_only':True,'trust_remote_code':False},eos_token_ids=load_config(Path(cfg['model']))['eos_token_id'])
 tok.chat_template=template;assert set(tok.eos_token_ids)==set(EOS)
 datasets={}
 for split,n in [('train',67),('valid',20)]:
  rows=[json.loads(x) for x in (Path(cfg['data'])/(split+'.jsonl')).read_text().splitlines()]
  assert len(rows)==n and all(set(r)=={'prompt','completion'} for r in rows)
  datasets[split]=CompletionsDataset(rows,tok,'prompt','completion',True)
 paired=list(csv.DictReader((E/'continuation_20261115/paired_results_with_encounter_ids.csv').open()))
 periods=list(csv.DictReader((PLAN_DIR/'generation_diagnostics.csv').open()))
 manifest=read(E/'case_manifest.json')['cases'];assert len(manifest)==23
 refs=[];replays=[]
 stage=plan['stages'][0];failure_ids=stage['prefix_replay']['failure_cases'];control_ids=stage['prefix_replay']['control_cases']
 for c in manifest:
  split=c['split'];idx=c['jsonl_row_index_zero_based']
  mapping=[r for r in paired if r['split']==split and int(r['row_zero_based'])==idx];assert len(mapping)==1
  cid=mapping[0]['encounter_id'];row=datasets[split][idx];ids,offset=datasets[split].process(row)
  requestdir=E/'generation'/f'{split}_{idx:03d}_E2_fixed134_4096'
  req=read(requestdir/'request.json')
  old=read(E/'generation'/f'{split}_{idx:03d}_E1_fixed134_4096'/'request.json')
  prompt=tok.apply_chat_template([{'role':'user','content':row['prompt']}],add_generation_prompt=True,return_dict=False)
  assert prompt==req['case']['input_ids']==old['case']['input_ids']==ids[:offset]
  assert row['prompt']==req['case']['prompt']==old['case']['prompt']
  assert hashlib.sha256(row['prompt'].encode()).hexdigest()==c['prompt_sha256']
  assert req['settings']==old['settings']==p['generation']['generation_parameters']
  ends=[j for j in range(offset,len(ids)) if ids[j] in EOS]
  assert len(ends)==1 and ids[ends[0]]==151645
  eospos=ends[0];assert eospos>offset and len(ids)<=6144
  assert ids[eospos+1:]==tok.encode('\n',add_special_tokens=False)
  ref={'encounter_id':cid,'split':split,'row_index':idx,'ids':ids,'offset':offset,'terminal_EOS_index':eospos,'body_tokens':eospos-offset,'suffix_tokens':len(ids)-eospos-1,'supervised_tokens':len(ids)-offset,'serialization_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()}
  refs.append(ref)
  if cid in failure_ids+control_ids:
   generated=[json.loads(x)['id'] for x in (requestdir/'tokens.jsonl').read_text().splitlines()]
   if generated[-1] in EOS:generated=generated[:-1]
   assert not any(x in EOS for x in generated)
   if cid in failure_ids:
    pr=[r for r in periods if r['encounter_id']==cid and r['arm']=='E2'];assert len(pr)==1
    s=int(pr[0]['loop_start_zero_based']);period=int(pr[0]['period_tokens'])
    positions=[s,s+period,s+4*period];labels=['loop_start','after_one_cycle','after_four_cycles']
   else:
    positions=[math.floor(q*len(generated)) for q in [.25,.5,.75]];labels=['quarter','half','three_quarters']
   assert len(set(positions))==3 and 0<min(positions)<max(positions)<len(generated)
   assert len(prompt)+max(positions)<16384
   replays.append({'encounter_id':cid,'split':split,'group':'failure' if cid in failure_ids else 'control','prompt_ids':prompt,'generated_ids':generated,'positions':positions,'position_labels':labels,'context_hashes':{str(k):hashlib.sha256(json.dumps(prompt+generated[:k],separators=(',',':')).encode()).hexdigest() for k in positions}})
 assert sum(r['supervised_tokens'] for r in refs if r['split']=='valid')==12419
 assert len(refs)==23 and len(replays)==8 and sum(len(r['positions']) for r in replays)==24
 selection=read(E/'evaluation/selection.json')
 models=[]
 for label,arm,step in [('E2-134','E2',134),('Base','Base',0),('E1-134','E1',134),('E2-67','E2',67),('E2-201','E2',201)]:
  score=[x for x in selection['scores'] if x['arm']==arm and x['step']==step][0]
  adapter=score['adapter_path']
  if adapter:assert sha(Path(adapter)/'adapters.safetensors')==score['adapter_sha256']
  models.append({'label':label,'adapter_path':adapter,'adapter_sha256':score['adapter_sha256'],'expected_validation_loss':score['loss']})
 dump('inputs_manifest.json',{'reference_cases':refs,'replay_cases':replays,'models':models,'base_model':cfg['model'],'template':template,'versions':versions,'EOS_ids':EOS,'expected_reference_rows':115,'expected_prefix_rows':120})
 dump('execution_protocol.json',{'stage':'D3-A only','authorized_date':now(),'original_plan_sha256':sha(PLAN_DIR/'next_experiment_plan.json'),'runner_sha256':sha(__file__),'reference_method':'Installed native-dtype CE, original pad32 width, no cache; diagnostic log-softmax in float32. Body/EOS/structural suffix separately.','reference_loss_tolerance_absolute':0.00001,'replay_method':'Original prompt512 prefill leaving final1, then saved output tokens one at a time on generation_stream; never feed model argmax.','prerequisite':'E2-134 all24 probes historical native-logprob argmax equals saved next token before other models.','write_policy':'Only new run directory. Existing project reads restricted to preserved manifest. Offline imports, no pyc.','no_training':True,'no_generation':True,'no_Test1':True,'no_stage2':True})
 finish_preservation('preflight_preservation.json');emit('preflight_passed',references=23,prefixes=24,protected_files=len(PROTECTED))
def score_logits(v,target):
 # v is original dtype vector, historical sampler normalizes before argmax.
 native=v-mx.logsumexp(v,keepdims=True)
 greedy=int(mx.argmax(native).item())
 a=v.astype(mx.float32)
 assert bool(mx.all(mx.isfinite(a)).item())
 lp=a-mx.logsumexp(a,keepdims=True); probs=mx.exp(lp)
 order=mx.argsort(a)[-2:];topids=order.tolist();top1=topids[-1];top2=topids[-2]
 best_eos=max(EOS,key=lambda t:float(a[t].item()))
 mask=mx.ones(a.shape,mx.bool_)
 mask[EOS]=False
 best_non=float(mx.max(mx.where(mask,a,-mx.inf)).item())
 target_lp=float(lp[target].item())
 r={'target_id':int(target),'target_probability':float(probs[target].item()),'target_NLL_fp32':-target_lp,'target_rank':int(mx.sum(a>a[target]).item())+1,'historical_greedy_id':greedy,'raw_top1_id':top1,'raw_top1_probability':float(probs[top1].item()),'top1_minus_top2_logit':float((a[top1]-a[top2]).item()),'best_nonEOS_minus_best_EOS_logit':best_non-float(a[best_eos].item()),'joint_EOS_probability':float(mx.sum(probs[mx.array(EOS)]).item()),'joint_EOS_NLL':-float(mx.logsumexp(lp[mx.array(EOS)]).item()),'EOS151643_probability':float(probs[151643].item()),'EOS151645_probability':float(probs[151645].item()),'EOS151643_rank':int(mx.sum(a>a[151643]).item())+1,'EOS151645_rank':int(mx.sum(a>a[151645]).item())+1,'entropy_nats':float((-mx.sum(probs*lp)).item()),'historical_greedy_is_EOS':greedy in EOS,'logits_dtype':str(v.dtype)}
 assert all(math.isfinite(x) for x in r.values() if isinstance(x,float))
 assert 0<=r['joint_EOS_probability']<=1.00001 and 0<=r['target_probability']<=1.00001
 return r
def replay_case(model,label,r):
 start=time.monotonic();cache=make_prompt_cache(model,max_kv_size=None);prompt=r['prompt_ids'];positions=r['positions'];targets=r['generated_ids'];allrows=[]
 with mx.stream(generation_stream):
  pos=0
  while len(prompt)-pos>1:
   n=min(512,len(prompt)-pos-1);model(mx.array(prompt[pos:pos+n],mx.int32)[None],cache=cache)
   mx.eval([c.state for c in cache]);pos+=n;mx.clear_cache()
  logits=model(mx.array(prompt[pos:],mx.int32)[None],cache=cache)[:,-1,:]
  mx.eval(logits,[c.state for c in cache])
  for k in range(max(positions)+1):
   if k in positions:
    scores=score_logits(logits[0],targets[k])
    row={'model':label,'encounter_id':r['encounter_id'],'split':r['split'],'group':r['group'],'prefix_length':k,'position_label':r['position_labels'][positions.index(k)],'exact_context_sha256':r['context_hashes'][str(k)],'matches_saved_greedy':scores['historical_greedy_id']==targets[k],**scores}
    append('prefix_scores.jsonl',row);allrows.append(row)
    if label=='E2-134' and not row['matches_saved_greedy']:
     dump('replay_mismatch.json',row);raise RuntimeError('E2-134 replay mismatch; stop before interpretation')
   if k<max(positions):
    logits=model(mx.array([[targets[k]]],mx.int32),cache=cache)[:,-1,:]
    mx.eval(logits,[c.state for c in cache])
    if k%256==0:mx.clear_cache()
 del logits,cache;mx.clear_cache()
 emit('prefix_case_completed',model=label,case=r['encounter_id'],probes=len(allrows),seconds=round(time.monotonic()-start,2))
 return allrows
def reference_case(model,label,r):
 start=time.monotonic();ids=r['ids'];offset=r['offset'];end=r['terminal_EOS_index'];L=len(ids)
 width=1+32*((L+31)//32);assert width<=6144
 arr=np.zeros((1,width),dtype=np.int32);arr[0,:L]=ids;batch=mx.array(arr)
 logits=model(batch[:,:-1]);ce=nn.losses.cross_entropy(logits,batch[:,1:]).astype(mx.float32)[0]
 mx.eval(logits,ce);assert bool(mx.all(mx.isfinite(logits)).item())
 supervised=ce[offset-1:L-1];body=ce[offset-1:end-1];tail=ce[end:L-1]
 total_sum=float(mx.sum(supervised).item());body_sum=float(mx.sum(body).item());eos_nll=float(ce[end-1].item());suffix_sum=float(mx.sum(tail).item())
 assert abs(total_sum-(body_sum+eos_nll+suffix_sum))<0.001
 terminal=score_logits(logits[0,end-1],ids[end]);premature=[]
 for fraction in [.25,.5,.75]:
  j=offset+math.floor(fraction*(end-offset));assert offset<=j<end
  premature.append({'fraction':fraction,'sequence_target_index':j,**score_logits(logits[0,j-1],ids[j])})
 row={'model':label,'encounter_id':r['encounter_id'],'split':r['split'],'serialization_sha256':r['serialization_sha256'],'supervised_tokens':L-offset,'body_tokens':end-offset,'suffix_tokens':L-end-1,'total_NLL_sum_native':total_sum,'body_NLL_sum_native':body_sum,'body_NLL_mean_native':body_sum/(end-offset),'terminal_EOS_NLL_native':eos_nll,'suffix_NLL_sum_native':suffix_sum,'terminal':terminal,'premature_positions':premature}
 append('reference_scores.jsonl',row)
 del logits,ce,batch,supervised,body,tail;gc.collect();mx.clear_cache()
 emit('reference_case_completed',model=label,case=r['encounter_id'],seconds=round(time.monotonic()-start,2))
 return row
def execute():
 global PROTECTED,mx,np,nn,make_prompt_cache,generation_stream
 PROTECTED=read(RUN/'preservation_before.json');sys.addaudithook(audit)
 assert not BLOCKED
 inp=read(RUN/'inputs_manifest.json');protocol=read(RUN/'execution_protocol.json')
 assert sha(__file__)==protocol['runner_sha256']
 assert all(sha(p)==d['sha256'] for p,d in PROTECTED.items())
 assert all(importlib.metadata.version(k)==v for k,v in inp['versions'].items())
 for name in ['prefix_scores.jsonl','reference_scores.jsonl']:(RUN/name).touch(exist_ok=False)
 import numpy as np
 import mlx.core as mx
 import mlx.nn as nn
 from mlx_lm import load
 from mlx_lm.models.cache import make_prompt_cache
 from mlx_lm.generate import generation_stream
 emit('diagnosis_started',models=[m['label'] for m in inp['models']],reference_rows=115,prefix_rows=120)
 for spec in inp['models']:
  label=spec['label'];np.random.seed(0);mx.random.seed(0)
  emit('model_loading',model=label)
  model,tok=load(inp['base_model'],adapter_path=spec['adapter_path'],tokenizer_config={'local_files_only':True,'trust_remote_code':False})
  tok.chat_template=inp['template'];assert set(tok.eos_token_ids)==set(EOS);model.eval()
  if spec['adapter_path']:assert sha(Path(spec['adapter_path'])/'adapters.safetensors')==spec['adapter_sha256']
  for r in inp['replay_cases']:replay_case(model,label,r)
  if label=='E2-134':emit('E2_134_replay_gate_passed',matches=24,total=24)
  refs=[reference_case(model,label,r) for r in inp['reference_cases']]
  valid=[x for x in refs if x['split']=='valid'];n=sum(x['supervised_tokens'] for x in valid);assert n==12419
  loss=sum(x['total_NLL_sum_native'] for x in valid)/n;delta=loss-spec['expected_validation_loss']
  record={'model':label,'supervised_tokens':n,'recomputed_validation_loss':loss,'historical_validation_loss':spec['expected_validation_loss'],'delta':delta,'tolerance':protocol['reference_loss_tolerance_absolute'],'passed':abs(delta)<=protocol['reference_loss_tolerance_absolute']}
  dump(label.replace('-','_')+'_loss_reproduction.json',record)
  if not record['passed']:raise RuntimeError('Reference loss reproduction mismatch: '+json.dumps(record))
  emit('model_completed',**record,peak_memory_GB=mx.get_peak_memory()/1e9)
  del model,tok;gc.collect();mx.clear_cache()
 refs=[json.loads(x) for x in (RUN/'reference_scores.jsonl').read_text().splitlines()]
 reps=[json.loads(x) for x in (RUN/'prefix_scores.jsonl').read_text().splitlines()]
 assert len(refs)==115 and len(reps)==120
 assert len({(x['model'],x['encounter_id']) for x in refs})==115
 assert len({(x['model'],x['encounter_id'],x['prefix_length']) for x in reps})==120
 finish_preservation('final_preservation.json')
 dump('completion.json',{'timestamp':now(),'status':'complete','reference_scores':len(refs),'prefix_scores':len(reps),'E2_134_replay_matches':24,'all5_validation_losses_reproduced':True,'new_notes':0,'optimizer_updates':0,'Test1_opened':False,'stage2_started':False})
 emit('diagnosis_completed',reference_rows=115,prefix_rows=120)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args()
 assert args.prepare != args.run,'Choose exactly one mode'
 try:
  if args.prepare:prepare()
  else:execute()
 except BaseException as exc:
  try:
   dump('failure_'+datetime.now().strftime('%H%M%S')+'.json',{'timestamp':now(),'error':repr(exc),'traceback':traceback.format_exc(),'blocked_accesses':BLOCKED})
   if 'PROTECTED' in globals():finish_preservation('failure_preservation_'+datetime.now().strftime('%H%M%S')+'.json')
  except BaseException:pass
  raise
