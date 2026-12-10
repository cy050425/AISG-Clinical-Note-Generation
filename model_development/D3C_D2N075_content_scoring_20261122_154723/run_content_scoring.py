"""Authorized D2N075 content probes:12 new+21 reused; forced scoring only."""
import os,sys,json,hashlib,math,time,gc,argparse,traceback,importlib.metadata,re,copy
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
RUN=Path(__file__).resolve().parent
ROOT=RUN.parent
PLAN=ROOT/'D3C_D2N075_content_plan_20261122_095232'
D3B=ROOT/'D3B_generation_stability_20261121_013338'
EOS=[151643,151645]
LABELS=['Base','E2-134','E2-201']
TEMPLATE_SHA='64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326'
PLAN_SHA='65ee8571dcd4490d70a6494998def41a4d873961248d6555a96ed30b474e5a82'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(RUN/'runtime_tmp'),XDG_CACHE_HOME=str(RUN/'runtime_cache'))
OPENED=set();BLOCKED=[]
COUNTERS={'forced_output_token_steps':0,'prompt_tokens':0,'prefill_chunk_tokens':0,'final_prompt_steps':0,'probe_scores':0,'trajectory_model_combinations':0}

def now(): return datetime.now(ZoneInfo('America/New_York')).isoformat()

def read(p): return json.loads(Path(p).read_text())

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def ids_sha(ids): return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def dump(name,obj):
 with (RUN/name).open('x',encoding='utf8') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)

def append(name,obj):
 with (RUN/name).open('a',encoding='utf8') as f:f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')

def event(name,**kw):
 d={'timestamp':now(),'event':name,**kw}; append('events.jsonl',d); print(json.dumps(d,ensure_ascii=False),flush=True)

def check_path(p,write=False):
 if not isinstance(p,(str,bytes,os.PathLike)):return
 raw=os.fsdecode(p);real=Path(raw).absolute().resolve()
 if re.search(r'test[_ -]?1',raw,re.I) or re.search(r'test[_ -]?1',str(real),re.I):
  BLOCKED.append({'path':raw,'reason':'forbidden split'});raise PermissionError('Forbidden split access')
 if write and not real.is_relative_to(RUN):
  BLOCKED.append({'path':raw,'reason':'write outside D3-C'});raise PermissionError('Write outside D3-C: '+str(real))
 project=ROOT.parent
 if not write and real.is_relative_to(project) and not real.is_relative_to(RUN) and str(real) not in PROTECTED:
  BLOCKED.append({'path':raw,'reason':'unlisted project input'});raise PermissionError('Unlisted input: '+str(real))
 return str(real)

def audit(ev,args):
 if ev=='open' and args:
  mode=args[1] if len(args)>1 else None;flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
  write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  p=check_path(args[0],write)
  if p:OPENED.add(p)
 elif ev in ['os.remove','os.rmdir','os.mkdir','os.chmod','os.utime','os.truncate'] and args:check_path(args[0],True)
 elif ev in ['os.rename','os.replace','os.link','os.symlink'] and args:
  check_path(args[0],True);check_path(args[1],True)
 elif ev in ['socket.connect','socket.connect_ex','subprocess.Popen','os.system']:raise PermissionError('Network/subprocess disabled')

def preservation(name):
 changed=[p for p,v in PROTECTED.items() if sha(p)!=v['sha256'] or Path(p).stat().st_size!=v['bytes']]
 dump(name,{'timestamp':now(),'protected_files':len(PROTECTED),'changed':changed,'all_unchanged':not changed,'blocked_accesses':BLOCKED,'opened_project_files':sorted(p for p in OPENED if p.startswith(str(ROOT.parent)) and not p.startswith(str(RUN))),'Test1_opened':False,'optimizer_updates':0,'new_generated_notes':0})
 assert not changed, changed
 assert not BLOCKED, BLOCKED

def score_logits(v,target,tok,evidence_path):
 native=v-mx.logsumexp(v,keepdims=True);a=v.astype(mx.float32);lp=a-mx.logsumexp(a,keepdims=True);probs=mx.exp(lp)
 assert bool(mx.all(mx.isfinite(native)).item()) and bool(mx.all(mx.isfinite(lp)).item()) and bool(mx.all(mx.isfinite(probs)).item())
 greedy=int(mx.argmax(native).item());raw_greedy=int(mx.argmax(v).item())
 top=mx.argsort(a)[-8:].tolist()[::-1];eosbest=max(EOS,key=lambda t:float(a[t].item()))
 mask=mx.ones(a.shape,mx.bool_);mask[EOS]=False;nonid=int(mx.argmax(mx.where(mask,a,-mx.inf)).item())
 def token(t):return {'id':int(t),'text':tok.decode([int(t)]),'logit':float(a[t].item()),'probability':float(probs[t].item()),'rank':int(mx.sum(a>a[t]).item())+1}
 r={'target_id':target,'target_text':tok.decode([target]),'target_probability':float(probs[target].item()),'target_NLL_fp32':-float(lp[target].item()),'target_rank':int(mx.sum(a>a[target]).item())+1,'native_greedy_id':greedy,'native_greedy_text':tok.decode([greedy]),'native_greedy_is_EOS':greedy in EOS,'matches_saved_native':greedy==target,'raw_argmax_id':raw_greedy,'raw_argsort_top1_id':top[0],'raw_top_tie_count':int(mx.sum(a==mx.max(a)).item()),'native_top_tie_count':int(mx.sum(native==mx.max(native)).item()),'raw_native_argmax_disagree':raw_greedy!=greedy,'top1':token(top[0]),'top2':token(top[1]),'top_k':[token(t) for t in top],'top1_minus_top2_logit':float((a[top[0]]-a[top[1]]).item()),'EOS151643':token(151643),'EOS151645':token(151645),'joint_EOS_probability':float(mx.sum(probs[mx.array(EOS)]).item()),'joint_EOS_NLL':-float(mx.logsumexp(lp[mx.array(EOS)]).item()),'best_nonEOS_id':nonid,'best_EOS_id':eosbest,'best_nonEOS_minus_best_EOS_logit':float((a[nonid]-a[eosbest]).item()),'entropy_nats':float((-mx.sum(probs*lp)).item()),'probability_sum':float(mx.sum(probs).item()),'logits_dtype':str(v.dtype),'logits_finite':True,'probabilities_finite':True,'raw_evidence_file':str(evidence_path.relative_to(RUN))}
 r['fixed_token_readouts']={str(t):{**token(t),'NLL_fp32':-float(lp[t].item()),'is_native_greedy':t==greedy} for t in [501,23795,220]}
 r['pleasant_minus_new_logit']=float((a[23795]-a[501]).item())
 assert all(math.isfinite(x) for x in r.values() if isinstance(x,float))
 assert 0<=r['joint_EOS_probability']<=1.00001 and 0<=r['target_probability']<=1.00001 and abs(r['probability_sum']-1)<1e-4
 with evidence_path.open('xb') as f:np.savez_compressed(f,logits_fp32=np.array(a),native_logprobs_fp32=np.array(native.astype(mx.float32)))
 r['raw_evidence_sha256']=sha(evidence_path)
 return r

def replay(model,tok,label,s,phase):
 start=time.monotonic();prompt=s['prompt_ids'];saved=s['saved_ids'];maxk=s['max_k'];probes={p['k']:p for p in s['probes']}
 cache=make_prompt_cache(model,max_kv_size=None);local_forced=0;np.random.seed(0);mx.random.seed(0)
 event('trajectory_started',phase=phase,scoring_model=label,source_id=s['source_id'],max_k=maxk)
 with mx.stream(generation_stream):
  pos=0
  while len(prompt)-pos>1:
   n=min(512,len(prompt)-pos-1);assert COUNTERS['prompt_tokens']+n<=FROZEN_BUDGET['prompt_tokens'];prefill=model(mx.array(prompt[pos:pos+n],mx.int32)[None],cache=cache)
   mx.eval(prefill,[c.state for c in cache]);assert bool(mx.all(mx.isfinite(prefill)).item())
   COUNTERS['prompt_tokens']+=n;COUNTERS['prefill_chunk_tokens']+=n;pos+=n;del prefill;mx.clear_cache()
  assert COUNTERS['prompt_tokens']+1<=FROZEN_BUDGET['prompt_tokens']
  logits=model(mx.array(prompt[pos:],mx.int32)[None],cache=cache)[:,-1,:];mx.eval(logits,[c.state for c in cache]);COUNTERS['prompt_tokens']+=1;COUNTERS['final_prompt_steps']+=1
  for k in range(maxk+1):
   assert bool(mx.all(mx.isfinite(logits)).item()),'Nonfinite step logits'
   if k in probes:
    p=probes[k];assert ids_sha(prompt+saved[:k])==p['context_sha256'] and len(prompt)+k==p['context_length'] and saved[k]==p['saved_target_id']
    scores=score_logits(logits[0],saved[k],tok,RUN/'new_logits'/f'{s["source_id"]}__by_{label}__k{k:04d}.npz')
    row={'phase':phase,'source_model':s['source_model'],'scoring_model':label,'source_id':s['source_id'],'case_id':s['case_id'],'split':s['split'],'case_group':s['case_group'],'source_finish':s['source_finish'],**p,**scores,'status':'scored_new_in_this_run'}
    append('probe_scores.jsonl',row);COUNTERS['probe_scores']+=1
    assert COUNTERS['probe_scores']<=12
    if phase=='self_replay':
     append('self_replay_checks.jsonl',{'source_id':s['source_id'],'k':k,'saved_id':saved[k],'native_greedy_id':scores['native_greedy_id'],'passed':scores['matches_saved_native'],'context_sha256':p['context_sha256']})
     if not scores['matches_saved_native']:dump('self_replay_mismatch.json',row);raise RuntimeError('Native self replay mismatch; no cross-model interpretation')
    if label=='E2-201' and k==30:
     check={'timestamp':now(),'source_id':s['source_id'],'k':30,'scoring_model':label,'own_source_id':'E2-201__D2N075','context_sha256':p['context_sha256'],'expected_own_native_id':220,'observed_native_id':scores['native_greedy_id'],'primary_saved_target_id':saved[k],'passed':scores['native_greedy_id']==220,'extra_forward':0,'extra_probe_scores':0}
     dump('shared_prefix_replay_validation.json',check)
     if not check['passed']:raise RuntimeError('E2-201 shared-prefix own replay mismatch; no retry')
     event('shared_prefix_replay_gate_passed',scoring_model=label,k=30,native_id=220,cumulative=dict(COUNTERS))
   if k<maxk:
    assert COUNTERS['forced_output_token_steps']<FROZEN_BUDGET['forced_output_token_steps']<=273
    logits=model(mx.array([[saved[k]]],mx.int32),cache=cache)[:,-1,:];mx.eval(logits,[c.state for c in cache]);COUNTERS['forced_output_token_steps']+=1;local_forced+=1
    if k%256==0:mx.clear_cache()
  assert local_forced==maxk
 del logits,cache;mx.clear_cache();COUNTERS['trajectory_model_combinations']+=1
 event('trajectory_completed',phase=phase,scoring_model=label,source_id=s['source_id'],probes=len(probes),forced_output_steps=local_forced,prompt_tokens=len(prompt),seconds=round(time.monotonic()-start,3),cumulative=dict(COUNTERS))

def prepare():
 assert read(RUN/'historical_hash_check.json')['pass']
 assert len(PROTECTED)==1531 and all(sha(p)==v['sha256'] and Path(p).stat().st_size==v['bytes'] for p,v in PROTECTED.items())
 assert sha(PLAN/'next_scoring_plan_NOT_EXECUTED.json')==PLAN_SHA
 plan=read(PLAN/'next_scoring_plan_NOT_EXECUTED.json');prior=read(PLAN/'source_probe_manifest.json')
 for name,key in [('source_probe_manifest.json','source_manifest_sha256'),('reuse_validation.json','reuse_validation_sha256'),('source_comparison_evidence.json','comparison_evidence_sha256'),('build_content_plan.py','builder_sha256')]:assert sha(PLAN/name)==plan[key]
 assert plan['new_positions']==[30,48,71,91] and plan['reuse_positions']==[43,44,66,67,86,87,110]
 assert hashlib.sha256(prior['template'].encode()).hexdigest()==prior['template_sha256']==TEMPLATE_SHA
 assert {k:importlib.metadata.version(k) for k in prior['versions']}==prior['versions']
 assert [x['label'] for x in prior['models']]==LABELS
 b=prior['budget'];assert b==plan['budget']
 assert b['trajectory_model_combinations']==3 and b['new_probe_model_scores']==12 and b['reused_probe_model_scores']==21 and b['combined_probe_model_scores']==33
 assert b['forced_output_token_steps']==273 and b['prompt_tokens']==5295 and b['prefill_chunk_tokens']==5292 and b['final_prompt_steps']==3 and b['max_new_context_length']==1856 and b['max_combined_context_length']==1875
 src=copy.deepcopy(prior['source']);src['case_group']='recovered'
 assert src['source_id']=='E2-134__D2N075' and src['case_id']=='D2N075' and src['split']=='valid' and src['max_k']==91
 assert len(src['prompt_ids'])==1765 and len(src['saved_ids'])==4096
 assert ids_sha(src['prompt_ids'])==src['prompt_ids_sha256'] and ids_sha(src['saved_ids'])==src['saved_ids_sha256']
 source_checks=[];own201=None
 for ss in prior['comparison_sources']:
  for v in ss['source_files'].values():assert sha(v['path'])==v['sha256'] and Path(v['path']).stat().st_size==v['bytes']
  req=read(ss['source_files']['request.json']['path']);res=read(ss['source_files']['result.json']['path']);c=req['case']
  ids=[json.loads(x)['id'] for x in Path(ss['source_files']['tokens.jsonl']['path']).read_text().splitlines()]
  assert c['input_ids']==src['prompt_ids'] and ids_sha(ids)==ss['saved_ids_sha256'] and len(ids)==ss['saved_token_count']
  assert req['budget']==4096 and req['settings']==prior['source_generation_settings']
  assert res['finish_reason']==ss['source_finish']
  if ss['source_id']=='E2-201__D2N075':own201=ids
  if ss['source_id']=='E2-134__D2N075':
   assert ids==src['saved_ids'] and res['finish_reason']=='length' and not any(t in EOS for t in ids)
   d3b=read(D3B/'inputs_manifest.json');mapping=[x for x in d3b['cases'] if x['split']==c['split'] and x['jsonl_row_index_zero_based']==c['jsonl_row_index_zero_based']]
   assert len(mapping)==1 and mapping[0]['encounter_id']=='D2N075' and c.get('encounter_id') in (None,'D2N075') and res.get('encounter_id') in (None,'D2N075')
   assert c['prompt']==mapping[0]['prompt'] and c['input_ids']==mapping[0]['input_ids']
   assert hashlib.sha256(c['prompt'].encode()).hexdigest()==c['prompt_sha256']==mapping[0]['prompt_sha256']
   assert req['adapter_sha256']==next(x['adapter_sha256'] for x in prior['models'] if x['label']=='E2-134')
  source_checks.append({'source_id':ss['source_id'],'source_files_hashed':4,'prompt_exact':True,'saved_ids_hash_match':True,'passed':True})
 assert own201 is not None and own201[:30]==src['saved_ids'][:30] and own201[30]==220 and src['saved_ids'][30]==501
 shared=prior['shared_prefix_replay'];assert shared['expected_native_greedy_id']==220 and shared['context_sha256']==ids_sha(src['prompt_ids']+own201[:30])
 assert [p['k'] for p in src['probes']]==[30,48,71,91]
 for p in src['probes']:
  k=p['k'];assert p['context_sha256']==ids_sha(src['prompt_ids']+src['saved_ids'][:k]) and p['context_length']==len(src['prompt_ids'])+k and p['saved_target_id']==src['saved_ids'][k]
  assert p['context_length']<=1856<16384
  p['position_types']=[p['role']];p['cycle_phase']=4 if k in [48,91] else None;p['repeat_candidate_id']=None
 assert src['max_k']*3==273 and len(src['probes'])*3==12
 for spec in prior['models']:
  if spec['adapter_path']:assert sha(Path(spec['adapter_path'])/'adapters.safetensors')==spec['adapter_sha256']
 assert sha(prior['tokenizer_file']['path'])==prior['tokenizer_file']['sha256']
 oldfile=PLAN/'reused_scores.jsonl';oldrows=[json.loads(x) for x in oldfile.read_text().splitlines()]
 assert len(oldrows)==21 and {(r['k'],r['scoring_model']) for r in oldrows}=={(k,m) for k in plan['reuse_positions'] for m in LABELS}
 with (RUN/'reused_scores.jsonl').open('xb') as f:f.write(oldfile.read_bytes())
 checks=[]
 for idx,row in enumerate(oldrows):
  assert row['source_id']==src['source_id'] and row['context_sha256']==ids_sha(src['prompt_ids']+src['saved_ids'][:row['k']])
  assert row['target_id']==row['saved_target_id']==src['saved_ids'][row['k']]
  original=PLAN/row['raw_evidence_file'];dest=RUN/row['raw_evidence_file'];assert sha(original)==row['raw_evidence_sha256']
  dest.parent.mkdir(parents=True,exist_ok=True)
  with dest.open('xb') as f:f.write(original.read_bytes())
  assert sha(dest)==row['raw_evidence_sha256']
  checks.append({'row_index_zero_based':idx,'k':row['k'],'model':row['scoring_model'],'original_score_file':str(oldfile),'original_score_file_sha256':sha(oldfile),'original_row_sha256':hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'raw_source':str(original),'raw_copy':str(dest.relative_to(RUN)),'raw_sha256':sha(dest),'historical_origin':row['origin'],'passed':True})
 assert sha(RUN/'reused_scores.jsonl')==sha(oldfile)
 dump('reuse_validation.json',{'status':'passed','reused_scores':21,'model_calls_for_reuse':0,'reused_JSONL_byte_identical':True,'original_score_file':str(oldfile),'original_score_file_sha256':sha(oldfile),'checks':checks})
 inp=copy.deepcopy(prior);inp.update(created_at=now(),status='EXECUTION_INPUTS_FROZEN',source=src,authorized_by='Current user instruction to execute the frozen D2N075 minimum plan in a new folder.',plan_file=str(PLAN/'next_scoring_plan_NOT_EXECUTED.json'),plan_sha256=PLAN_SHA)
 dump('source_probe_manifest.json',inp)
 dump('static_preflight_validation.json',{'timestamp':now(),'passed':True,'source_checks':source_checks,'versions':prior['versions'],'template_hash':TEMPLATE_SHA,'shared_prefix_own_201_ID220_verified':True,'runtime_replay_not_yet_executed':True,'budget':b,'protected_files':len(PROTECTED)})
 dump('execution_protocol.json',{'created_at':now(),'runner_sha256':sha(__file__),'input_manifest_sha256':sha(RUN/'source_probe_manifest.json'),'protected_manifest_sha256':sha(RUN/'preservation_before.json'),'reuse_scores_sha256':sha(RUN/'reused_scores.jsonl'),'frozen_plan_sha256':PLAN_SHA,'budget':b,'execution_order':['E2-134 self4 gate','E2-201 k30 shared self gate then remaining3 cross scores','Base4 cross scores'],'fixed_readout_IDs':[501,23795,220],'fixed_readout_extra_forward':0,'original_numerical_path_preserved':True,'scoring_attempts_max':1,'retries':0,'new_generations':0,'training':False,'Test1_access':False,'historical_selection':'E2-134','submission_primary':'E0'})
 preservation('preflight_preservation.json');event('preflight_passed',budget=b,reused_scores=21,protected_files=len(PROTECTED))

def execute():
 global mx,np,make_prompt_cache,generation_stream,FROZEN_BUDGET
 inp=read(RUN/'source_probe_manifest.json');protocol=read(RUN/'execution_protocol.json')
 for n,k in [('run_content_scoring.py','runner_sha256'),('source_probe_manifest.json','input_manifest_sha256'),('preservation_before.json','protected_manifest_sha256'),('reused_scores.jsonl','reuse_scores_sha256')]:assert sha(RUN/n)==protocol[k]
 assert sha(PLAN/'next_scoring_plan_NOT_EXECUTED.json')==PLAN_SHA==protocol['frozen_plan_sha256']
 assert all(sha(p)==v['sha256'] and Path(p).stat().st_size==v['bytes'] for p,v in PROTECTED.items())
 assert {k:importlib.metadata.version(k) for k in inp['versions']}==inp['versions']
 assert read(RUN/'independent_preflight_review.json')['passed']
 FROZEN_BUDGET=inp['budget'];assert FROZEN_BUDGET==protocol['budget']
 assert not list(RUN.glob('failure_*.json'))
 dump('run_attempt.json',{'timestamp':now(),'attempt':1,'max_attempts':1,'no_retry':True,'runner_sha256':sha(__file__)})
 for n in ['probe_scores.jsonl','self_replay_checks.jsonl']:(RUN/n).touch(exist_ok=False)
 (RUN/'new_logits').mkdir(exist_ok=False)
 import numpy as np
 import mlx.core as mx
 from mlx_lm import load
 from mlx_lm.models.cache import make_prompt_cache
 from mlx_lm.generate import generation_stream
 event('execution_started',budget=FROZEN_BUDGET)
 for label in ['E2-134','E2-201','Base']:
  phase='self_replay' if label=='E2-134' else 'cross_model'
  if phase=='cross_model':assert read(RUN/'self_replay_validation.json')['passed']
  if label=='Base':assert read(RUN/'shared_prefix_replay_validation.json')['passed']
  spec=next(x for x in inp['models'] if x['label']==label);np.random.seed(0);mx.random.seed(0);event('model_loading',phase=phase,model=label)
  model,tok=load(inp['base_model'],adapter_path=spec['adapter_path'],tokenizer_config={'local_files_only':True,'trust_remote_code':False});model.eval();tok.chat_template=inp['template'];assert set(tok.eos_token_ids)==set(EOS)
  replay(model,tok,label,inp['source'],phase)
  if phase=='self_replay':
   checks=[json.loads(x) for x in (RUN/'self_replay_checks.jsonl').read_text().splitlines()];assert len(checks)==4 and all(x['passed'] for x in checks)
   dump('self_replay_validation.json',{'timestamp':now(),'passed':True,'new_checks':4,'new_matches':4,'reused_historical_self_scores':7,'additional_replay_for_reused_scores':0});event('new_self_replay_gate_passed',checks=4)
  event('model_completed',model=label,phase=phase,peak_memory_GB=mx.get_peak_memory()/1e9);del model,tok;gc.collect();mx.clear_cache()
 expected={'forced_output_token_steps':273,'prompt_tokens':5295,'prefill_chunk_tokens':5292,'final_prompt_steps':3,'probe_scores':12,'trajectory_model_combinations':3};assert COUNTERS==expected
 newrows=[json.loads(x) for x in (RUN/'probe_scores.jsonl').read_text().splitlines()];oldrows=[json.loads(x) for x in (RUN/'reused_scores.jsonl').read_text().splitlines()];assert len(newrows)==12 and len(oldrows)==21
 combined=[{**r,'origin':'new_forward','current_run_origin':'new_forward'} for r in newrows]+[{**r,'current_run_origin':'reused_without_model_call'} for r in oldrows]
 assert len({(r['k'],r['scoring_model']) for r in combined})==33
 for row in sorted(combined,key=lambda r:(r['k'],LABELS.index(r['scoring_model']))):append('combined_scores.jsonl',row)
 preservation('execution_preservation.json')
 dump('completion.json',{'timestamp':now(),'status':'forward_complete_pending_independent_review','actual_new':COUNTERS,'new_scores':12,'reused_scores':21,'combined_scores':33,'new_E2_134_self_replay_matches':4,'E2_201_shared_prefix_self_replay_matches':1,'extra_replay_forward_calls':0,'new_notes':0,'training_updates':0,'Test1_opened':False,'retries':0,'historical_selection':'E2-134','submission_primary':'E0','other_experiments_started':False})
 event('forward_scoring_completed',actual_new=COUNTERS,reused_scores=21,combined_scores=33)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',action='store_true');args=ap.parse_args();assert args.prepare!=args.run
 PROTECTED=read(RUN/'preservation_before.json');sys.addaudithook(audit)
 try:
  for p in [RUN/'runtime_tmp',RUN/'runtime_cache']:p.mkdir(exist_ok=True)
  if args.prepare:prepare()
  else:execute()
 except BaseException as e:
  dump('failure_'+datetime.now().strftime('%H%M%S')+'.json',{'timestamp':now(),'error':repr(e),'traceback':traceback.format_exc(),'actual':COUNTERS,'blocked_accesses':BLOCKED,'no_retry':True})
  try:preservation('failure_preservation_'+datetime.now().strftime('%H%M%S')+'.json')
  except BaseException:pass
  raise
