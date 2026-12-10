"""D2N075 authorized follow-up: 12 new scores + 9 reused; no generation/training."""
import os,sys,json,hashlib,math,time,gc,argparse,traceback,importlib.metadata,csv,re,copy
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
RUN=Path(__file__).resolve().parent
ROOT=RUN.parent
OLD=ROOT/'D3C_saved_prefix_trajectory_20261122_043410'
D3B=ROOT/'D3B_generation_stability_20261121_013338'
EOS=[151643,151645]
LABELS=['Base','E2-134','E2-201']
TEMPLATE_SHA='64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326'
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
   n=min(512,len(prompt)-pos-1);prefill=model(mx.array(prompt[pos:pos+n],mx.int32)[None],cache=cache)
   mx.eval(prefill,[c.state for c in cache]);assert bool(mx.all(mx.isfinite(prefill)).item())
   COUNTERS['prompt_tokens']+=n;COUNTERS['prefill_chunk_tokens']+=n;pos+=n;del prefill;mx.clear_cache()
  logits=model(mx.array(prompt[pos:],mx.int32)[None],cache=cache)[:,-1,:];mx.eval(logits,[c.state for c in cache]);COUNTERS['prompt_tokens']+=1;COUNTERS['final_prompt_steps']+=1
  for k in range(maxk+1):
   assert bool(mx.all(mx.isfinite(logits)).item()),'Nonfinite step logits'
   if k in probes:
    p=probes[k];assert ids_sha(prompt+saved[:k])==p['context_sha256'] and len(prompt)+k==p['context_length'] and saved[k]==p['saved_target_id']
    scores=score_logits(logits[0],saved[k],tok,RUN/'raw_logits'/f'{s["source_id"]}__by_{label}__k{k:04d}.npz')
    row={'phase':phase,'source_model':s['source_model'],'scoring_model':label,'source_id':s['source_id'],'case_id':s['case_id'],'split':s['split'],'case_group':s['case_group'],'source_finish':s['source_finish'],**p,**scores}
    append('probe_scores.jsonl',row);COUNTERS['probe_scores']+=1
    assert COUNTERS['probe_scores']<=12
    if phase=='self_replay':
     append('self_replay_checks.jsonl',{'source_id':s['source_id'],'k':k,'saved_id':saved[k],'native_greedy_id':scores['native_greedy_id'],'passed':scores['matches_saved_native'],'context_sha256':p['context_sha256']})
     if not scores['matches_saved_native']:dump('self_replay_mismatch.json',row);raise RuntimeError('Native self replay mismatch; no cross-model interpretation')
   if k<maxk:
    assert COUNTERS['forced_output_token_steps']<FROZEN_BUDGET['forced_output_token_steps']<=201
    logits=model(mx.array([[saved[k]]],mx.int32),cache=cache)[:,-1,:];mx.eval(logits,[c.state for c in cache]);COUNTERS['forced_output_token_steps']+=1;local_forced+=1
    if k%256==0:mx.clear_cache()
  assert local_forced==maxk
 del logits,cache;mx.clear_cache();COUNTERS['trajectory_model_combinations']+=1
 event('trajectory_completed',phase=phase,scoring_model=label,source_id=s['source_id'],probes=len(probes),forced_output_steps=local_forced,prompt_tokens=len(prompt),seconds=round(time.monotonic()-start,3),cumulative=dict(COUNTERS))

def prepare():
 assert read(RUN/'historical_hash_check.json')['pass']
 assert all(sha(p)==v['sha256'] for p,v in PROTECTED.items())
 prior=read(OLD/'source_probe_manifest.json');proposal=read(OLD/'D3C_followup_window_proposal_NOT_EXECUTED.json');oldprotocol=read(OLD/'execution_protocol.json')
 assert sha(OLD/'source_probe_manifest.json')==oldprotocol['input_manifest_sha256']
 assert hashlib.sha256(prior['template'].encode()).hexdigest()==TEMPLATE_SHA
 assert {k:importlib.metadata.version(k) for k in prior['versions']}==prior['versions']
 assert [m['label'] for m in prior['models']]==proposal['scoring_models']==LABELS
 assert proposal['case_id']=='D2N075' and proposal['source_id']=='E2-134__D2N075'
 expected={'trajectory_model_combinations':3,'new_probe_model_scores':12,'reused_D3C_probe_model_scores':9,'forced_output_token_steps':201,'prompt_tokens':5295,'prefill_chunk_tokens':5292,'final_prompt_steps':3,'max_new_context_length':1832}
 assert proposal['proposed_new_budget']==expected
 src=copy.deepcopy(next(s for s in prior['sources'] if s['source_id']==proposal['source_id']))
 assert src['source_files']==proposal['source_files']
 for v in src['source_files'].values():assert sha(v['path'])==v['sha256'] and Path(v['path']).stat().st_size==v['bytes']
 req=read(src['source_files']['request.json']['path']);res=read(src['source_files']['result.json']['path']);c=req['case']
 tokens=[json.loads(x)['id'] for x in Path(src['source_files']['tokens.jsonl']['path']).read_text().splitlines()]
 assert tokens==src['saved_ids'] and c['input_ids']==src['prompt_ids']
 d3b=read(D3B/'inputs_manifest.json');mapping=[x for x in d3b['cases'] if x['split']==c['split'] and x['jsonl_row_index_zero_based']==c['jsonl_row_index_zero_based']]
 assert len(mapping)==1 and mapping[0]['encounter_id']=='D2N075' and c.get('encounter_id') in (None,'D2N075') and res.get('encounter_id') in (None,'D2N075')
 assert c['prompt']==mapping[0]['prompt'] and c['input_ids']==mapping[0]['input_ids']
 assert hashlib.sha256(c['prompt'].encode()).hexdigest()==c['prompt_sha256']==mapping[0]['prompt_sha256']
 assert req['settings']==prior['source_generation_settings'] and req['budget']==4096 and req['adapter_sha256']==next(x['adapter_sha256'] for x in prior['models'] if x['label']=='E2-134')
 assert src['source_finish']==res['finish_reason']=='length' and len(tokens)==4096 and not any(t in EOS for t in tokens)
 assert src['periodic_suffix']['start_zero_based']==87 and src['periodic_suffix']['period_tokens']==23
 motif=tokens[87:110];occ=[i for i in range(len(tokens)-22) if tokens[i:i+23]==motif];assert occ[0]==44 and 87 in occ and tokens[44:67]==motif
 positions=proposal['positions'];newpositions=[p for p in positions if p['status']=='new_forward_proposed_only'];reusedpositions=[p for p in positions if p['status']=='reuse_D3C_score']
 assert [p['k'] for p in newpositions]==[43,44,66,67] and [p['k'] for p in reusedpositions]==[86,87,110]
 for p in positions:
  assert p['context_length']==len(src['prompt_ids'])+p['k'] and p['context_sha256']==ids_sha(src['prompt_ids']+tokens[:p['k']]) and p['saved_target_id']==tokens[p['k']]
  assert p['context_length']<=16384
 roles={43:'before_first_canonical_motif',44:'first_canonical_motif_start',66:'first_canonical_motif_last_token',67:'after_first_canonical_motif',86:'before_periodic_suffix',87:'periodic_suffix_start',110:'next_suffix_cycle_start'}
 src['probes']=[{**{k:v for k,v in p.items() if k!='status'},'position_types':[roles[p['k']]],'cycle_phase':None,'repeat_candidate_id':None} for p in newpositions]
 src['max_k']=67;src['forced_output_steps_per_model']=67;src['prompt_tokens_per_model']=len(src['prompt_ids']);src['prefill_chunk_tokens_per_model']=len(src['prompt_ids'])-1
 assert len(src['prompt_ids'])==1765 and len(src['probes'])*3==12 and src['max_k']*3==201
 for spec in prior['models']:
  if spec['adapter_path']:assert sha(Path(spec['adapter_path'])/'adapters.safetensors')==spec['adapter_sha256']
 (RUN/'reused_logits').mkdir(exist_ok=False)
 oldrows=[json.loads(x) for x in (OLD/'probe_scores.jsonl').read_text().splitlines()];reused=[];reuse_checks=[]
 for p in reusedpositions:
  for label in LABELS:
   selected=[r for r in oldrows if r['source_id']==src['source_id'] and r['scoring_model']==label and r['k']==p['k']];assert len(selected)==1
   oldrow=selected[0]
   for k in ['context_sha256','context_length','saved_target_id']:assert oldrow[k]==p[k]
   assert oldrow['target_id']==tokens[p['k']]
   original=OLD/oldrow['raw_evidence_file'];assert sha(original)==oldrow['raw_evidence_sha256']
   dest=RUN/'reused_logits'/original.name
   with dest.open('xb') as f:f.write(original.read_bytes())
   assert sha(dest)==oldrow['raw_evidence_sha256']
   row=copy.deepcopy(oldrow);row.update(origin='reused_D3C_no_model_call',followup_position_role=roles[p['k']],original_score_file=str(OLD/'probe_scores.jsonl'),original_score_file_sha256=sha(OLD/'probe_scores.jsonl'),original_raw_evidence_file=str(original),original_row_sha256=hashlib.sha256(json.dumps(oldrow,sort_keys=True,separators=(',',':')).encode()).hexdigest(),raw_evidence_file=str(dest.relative_to(RUN)))
   if label=='E2-134':assert row['matches_saved_native']
   reused.append(row);reuse_checks.append({'k':p['k'],'model':label,'context_sha256':p['context_sha256'],'original_row_sha256':row['original_row_sha256'],'copied_raw_sha256':sha(dest),'passed':True})
 assert len(reused)==9
 for row in reused:append('reused_scores.jsonl',row)
 dump('reuse_validation.json',{'status':'passed','reused_scores':9,'original_model_calls':0,'checks':reuse_checks})
 inp={'created_at':now(),'stage':'D3-C D2N075 follow-up','source':src,'all_positions':positions,'position_roles':roles,'models':prior['models'],'base_model':prior['base_model'],'template':prior['template'],'template_sha256':TEMPLATE_SHA,'versions':prior['versions'],'EOS_ids':EOS,'source_generation_settings':prior['source_generation_settings'],'budget':expected,'proposal_file':str(OLD/'D3C_followup_window_proposal_NOT_EXECUTED.json'),'proposal_sha256':sha(OLD/'D3C_followup_window_proposal_NOT_EXECUTED.json'),'previous_input_manifest_sha256':sha(OLD/'source_probe_manifest.json')}
 dump('source_probe_manifest.json',inp)
 dump('execution_protocol.json',{'created_at':now(),'stage':'D3-C D2N075 follow-up','runner_sha256':sha(__file__),'input_manifest_sha256':sha(RUN/'source_probe_manifest.json'),'protected_manifest_sha256':sha(RUN/'preservation_before.json'),'reuse_scores_sha256':sha(RUN/'reused_scores.jsonl'),'budget':expected,'order':['E2-134 new self4 passed first','Base new4','E2-201 new4'],'reuse':'9 old scores and their raw vectors copied byte-for-byte, no model rerun','numerical_path':'Identical D3C score_logits and replay numerical operations; fresh cache,prefill512 leaving final1,generation_stream,saved-token forced inputs only','hard_stop':['hash/version/source/context mismatch','self replay mismatch','nonfinite','budget overflow','runtime error'],'new_notes':0,'training':False,'Test1':False,'retries':0,'historical_selection':'E2-134','submission_primary':'E0'})
 preservation('preflight_preservation.json');event('preflight_passed',budget=expected,reused_scores=9,protected_files=len(PROTECTED))

def execute():
 global mx,np,make_prompt_cache,generation_stream,FROZEN_BUDGET
 inp=read(RUN/'source_probe_manifest.json');protocol=read(RUN/'execution_protocol.json')
 for n,k in [('run_followup.py','runner_sha256'),('source_probe_manifest.json','input_manifest_sha256'),('preservation_before.json','protected_manifest_sha256'),('reused_scores.jsonl','reuse_scores_sha256')]:assert sha(RUN/n)==protocol[k]
 assert all(sha(p)==v['sha256'] for p,v in PROTECTED.items())
 assert {k:importlib.metadata.version(k) for k in inp['versions']}==inp['versions']
 FROZEN_BUDGET=inp['budget'];assert FROZEN_BUDGET==protocol['budget']
 for n in ['probe_scores.jsonl','self_replay_checks.jsonl']:(RUN/n).touch(exist_ok=False)
 (RUN/'raw_logits').mkdir(exist_ok=False)
 import numpy as np
 import mlx.core as mx
 from mlx_lm import load
 from mlx_lm.models.cache import make_prompt_cache
 from mlx_lm.generate import generation_stream
 event('execution_started',budget=FROZEN_BUDGET)
 for label in ['E2-134','Base','E2-201']:
  phase='self_replay' if label=='E2-134' else 'cross_model'
  if phase=='cross_model':assert read(RUN/'self_replay_validation.json')['passed']
  spec=next(x for x in inp['models'] if x['label']==label);np.random.seed(0);mx.random.seed(0);event('model_loading',phase=phase,model=label)
  model,tok=load(inp['base_model'],adapter_path=spec['adapter_path'],tokenizer_config={'local_files_only':True,'trust_remote_code':False});model.eval();tok.chat_template=inp['template'];assert set(tok.eos_token_ids)==set(EOS)
  replay(model,tok,label,inp['source'],phase)
  if phase=='self_replay':
   checks=[json.loads(x) for x in (RUN/'self_replay_checks.jsonl').read_text().splitlines()];assert len(checks)==4 and all(x['passed'] for x in checks)
   dump('self_replay_validation.json',{'timestamp':now(),'passed':True,'new_checks':4,'new_matches':4,'reused_historical_self_checks':3,'additional_replay_for_reused_scores':0});event('new_self_replay_gate_passed',checks=4)
  event('model_completed',model=label,phase=phase,peak_memory_GB=mx.get_peak_memory()/1e9);del model,tok;gc.collect();mx.clear_cache()
 expected={'forced_output_token_steps':201,'prompt_tokens':5295,'prefill_chunk_tokens':5292,'final_prompt_steps':3,'probe_scores':12,'trajectory_model_combinations':3};assert COUNTERS==expected
 newrows=[json.loads(x) for x in (RUN/'probe_scores.jsonl').read_text().splitlines()];oldrows=[json.loads(x) for x in (RUN/'reused_scores.jsonl').read_text().splitlines()];assert len(newrows)==12 and len(oldrows)==9
 combined=[]
 for row in newrows:combined.append({**row,'origin':'new_forward','followup_position_role':inp['position_roles'][str(row['k'])]})
 combined.extend(oldrows);assert len({(r['k'],r['scoring_model']) for r in combined})==21
 for row in sorted(combined,key=lambda r:(r['k'],LABELS.index(r['scoring_model']))):append('combined_scores.jsonl',row)
 preservation('execution_preservation.json')
 dump('completion.json',{'timestamp':now(),'status':'forward_complete_pending_independent_review','actual_new':COUNTERS,'reused_scores':9,'combined_scores':21,'new_self_replay_matches':4,'new_notes':0,'training_updates':0,'Test1_opened':False,'retries':0,'historical_selection':'E2-134','submission_primary':'E0','other_experiments_started':False})
 event('forward_scoring_completed',actual_new=COUNTERS,reused_scores=9,combined_scores=21)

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
