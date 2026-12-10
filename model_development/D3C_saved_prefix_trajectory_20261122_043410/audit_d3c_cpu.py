"""Independent D3-C audit: CPU NumPy/stdlib only; never import a model or runner."""
import sys, os, json, hashlib, math, csv, re, traceback, importlib.metadata
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
os.environ.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TMPDIR=str(RUN/'runtime_tmp'))
EOS = [151643,151645]
VERIFIED = 0
MAX_ERRORS = {'NLL_absolute':0.0,'probability_relative_nonunderflow':0.0,'probability_absolute':0.0,'entropy_absolute':0.0,'probability_sum_absolute':0.0}

def now(): return datetime.now(ZoneInfo('America/New_York')).isoformat()
def safe(p):
 p=Path(p).resolve()
 if re.search(r'test[_ -]?1',str(p),re.I): raise PermissionError('Forbidden split')
 return p

def read(p): return json.loads(safe(p).read_text())
def lines(p): return [json.loads(x) for x in safe(p).read_text().splitlines() if x.strip()]
def sha(p):
 h=hashlib.sha256()
 with safe(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
def ids_hash(xs): return hashlib.sha256(json.dumps(xs,separators=(',',':')).encode()).hexdigest()
def dump(name,obj):
 p=RUN/name
 assert p.parent==RUN
 with p.open('x',encoding='utf8') as f: json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def exact(a,b,label):
 if a!=b: raise AssertionError((label,a,b))
def near(actual,expected,label,absolute=3e-5,relative=0.0):
 if not math.isfinite(float(actual)) or abs(float(actual)-float(expected))>absolute+relative*abs(float(expected)):
  raise AssertionError((label,actual,float(expected),absolute,relative))
 return abs(float(actual)-float(expected))
def prob(actual,expected,label):
 delta=near(actual,expected,label,absolute=1e-44,relative=5e-5)
 MAX_ERRORS['probability_absolute']=max(MAX_ERRORS['probability_absolute'],delta)
 rel=delta/abs(float(expected)) if expected>1e-37 else 0.0
 MAX_ERRORS['probability_relative_nonunderflow']=max(MAX_ERRORS['probability_relative_nonunderflow'],rel)
 return rel

def periodic(xs):
 n=len(xs)
 for p in range(1,min(1024,n//4)+1):
  last=next((i for i in range(n-p-1,-1,-1) if xs[i]!=xs[i+p]),-1)
  start=last+1
  if n-start>=max(256,4*p): return {'period_tokens':p,'start_zero_based':start,'suffix_tokens':n-start,'fraction':(n-start)/n}
 return None

def audit():
 global VERIFIED
 started=now()
 protocol=read(RUN/'execution_protocol.json');manifest=read(RUN/'source_probe_manifest.json');completion=read(RUN/'completion.json')
 for name,key in [('run_d3c.py','runner_sha256'),('source_probe_manifest.json','input_manifest_sha256'),('model_version_manifest.json','model_manifest_sha256'),('preservation_before.json','protected_manifest_sha256')]: exact(sha(RUN/name),protocol[key],name+' frozen hash')
 exact(manifest['budget'],protocol['budget'],'protocol budget')
 exact({k:importlib.metadata.version(k) for k in manifest['versions']},manifest['versions'],'package versions')
 sources=manifest['sources'];labels=[m['label'] for m in manifest['models']];exact(labels,['Base','E2-134','E2-201'],'models')
 exact(len(sources),27,'source count');source_by_id={s['source_id']:s for s in sources};exact(len(source_by_id),27,'unique sources')
 expected_rows={};source_hash_checks=0;period_checks=[]
 for s in sources:
  prompt=s['prompt_ids'];saved=s['saved_ids'];exact(ids_hash(prompt),s['prompt_ids_sha256'],'prompt hash');exact(ids_hash(saved),s['saved_ids_sha256'],'saved hash')
  for f in s['source_files'].values():
   exact(sha(f['path']),f['sha256'],'original source hash');exact(safe(f['path']).stat().st_size,f['bytes'],'source byte size');source_hash_checks+=1
  req=read(s['source_files']['request.json']['path'])['case'];tokens=lines(s['source_files']['tokens.jsonl']['path']);exact(req['input_ids'],prompt,'original prompt IDs');exact([t['id'] for t in tokens],saved,'original saved IDs')
  exact(req['split'],s['split'],'source split');assert req.get('encounter_id') in (None,s['case_id'])
  eos=saved[-1] in EOS;body=saved[:-1] if eos else saved;per=periodic(body);exact(per,s['periodic_suffix'],'periodic suffix')
  if eos:
   L=len(body);positions=sorted(set(k for k in [0,L//4,L//2,3*L//4,L-2,L-1,L] if 0<=k<len(saved)))
  else:
   assert per is not None;start=per['start_zero_based'];period=per['period_tokens'];positions=sorted(set(k for k in [start-32,start-1,start,start+period//4,start+period//2,start+3*period//4,start+period] if 0<=k<len(saved)))
  exact(positions,[p['k'] for p in s['probes']],'probe positions');exact(max(positions),s['max_k'],'max k')
  for p in s['probes']:
   k=p['k'];exact(p['context_sha256'],ids_hash(prompt+saved[:k]),'context hash');exact(p['context_length'],len(prompt)+k,'context length');exact(p['saved_target_id'],saved[k],'saved target');assert len(prompt)+k<=16384
   for label in labels: expected_rows[(s['source_id'],k,label)]=(s,p)
  period_checks.append({'source_id':s['source_id'],'periodic_suffix':per,'probes':positions})
 budget={'source_trajectories':len(sources),'scoring_models':len(labels),'trajectory_model_combinations':len(sources)*len(labels),'unique_source_probes':sum(len(s['probes']) for s in sources),'probe_model_scores':len(expected_rows),'self_replay_scores':sum(len(s['probes']) for s in sources),'cross_model_scores':2*sum(len(s['probes']) for s in sources),'forced_output_token_steps':len(labels)*sum(s['max_k'] for s in sources),'prompt_tokens':len(labels)*sum(len(s['prompt_ids']) for s in sources),'prefill_chunk_tokens':len(labels)*sum(len(s['prompt_ids'])-1 for s in sources),'final_prompt_steps':len(sources)*len(labels),'max_context_length':max(p['context_length'] for s in sources for p in s['probes'])}
 for k,v in budget.items():exact(manifest['budget'][k],v,'budget '+k)
 assert budget['probe_model_scores']<=567 and budget['forced_output_token_steps']<=100000
 rows=lines(RUN/'probe_scores.jsonl');exact(len(rows),len(expected_rows),'score row count');row_keys=[(r['source_id'],r['k'],r['scoring_model']) for r in rows];exact(set(row_keys),set(expected_rows),'score identities');exact(len(row_keys),len(set(row_keys)),'no duplicate scores')
 import numpy as np
 exact(np.__version__,manifest['versions']['numpy'],'numpy version')
 output=RUN/'D3C_independent_probe_verification.csv'
 headers=['source_id','case_id','split','source_model','scoring_model','phase','k','context_sha256','target_id','native_greedy_id','self_replay_match','raw_native_argmax_disagree','target_NLL_abs_error','joint_EOS_NLL_abs_error','entropy_abs_error','passed']
 dtype_counts={};native_match_by_pair={};raw_native_disagreements=0;raw_evidence_paths=set()
 with output.open('x',newline='',encoding='utf8') as csvfile:
  writer=csv.DictWriter(csvfile,fieldnames=headers);writer.writeheader();csvfile.flush()
  for row in rows:
   key=(row['source_id'],row['k'],row['scoring_model']);s,p=expected_rows[key]
   for name in ['source_model','case_id','split','case_group','source_finish']:exact(row[name],s[name],'row '+name)
   for name in ['k','position_types','context_length','context_sha256','saved_target_id','cycle_phase','repeat_candidate_id']:exact(row[name],p[name],'row '+name)
   phase='self_replay' if row['scoring_model']==s['source_model'] else 'cross_model';exact(row['phase'],phase,'phase');exact(row['target_id'],p['saved_target_id'],'target ID')
   evidence=safe(RUN/row['raw_evidence_file']);assert evidence.is_relative_to(RUN/'raw_logits');exact(sha(evidence),row['raw_evidence_sha256'],'evidence hash');assert evidence not in raw_evidence_paths;raw_evidence_paths.add(evidence)
   with np.load(evidence,allow_pickle=False) as data:
    exact(set(data.files),{'logits_fp32','native_logprobs_fp32'},'NPZ arrays');raw=data['logits_fp32'];native=data['native_logprobs_fp32'];exact(str(raw.dtype),'float32','raw dtype');exact(str(native.dtype),'float32','native storage dtype');exact(raw.shape,native.shape,'vector shapes');exact(raw.ndim,1,'vector dim');assert raw.size>max(EOS) and np.isfinite(raw).all() and np.isfinite(native).all()
    dtype_counts[row['logits_dtype']]=dtype_counts.get(row['logits_dtype'],0)+1
    if 'bfloat16' in row['logits_dtype']:
     assert np.all((raw.view(np.uint32)&65535)==0) and np.all((native.view(np.uint32)&65535)==0),'native BF16 evidence representability'
    elif 'float16' in row['logits_dtype']:
     assert np.array_equal(raw,raw.astype(np.float16).astype(np.float32)) and np.array_equal(native,native.astype(np.float16).astype(np.float32))
    a=raw.astype(np.float64);maximum=float(np.max(a));lse=maximum+math.log(float(np.exp(a-maximum).sum(dtype=np.float64)));lp=a-lse;probs=np.exp(lp)
    target=row['target_id'];rawid=int(np.argmax(raw));nativeid=int(np.argmax(native));targetrank=int(np.count_nonzero(a>a[target]))+1
    exact(row['raw_argmax_id'],rawid,'raw argmax');exact(row['native_greedy_id'],nativeid,'native argmax');exact(row['target_rank'],targetrank,'target strict rank');exact(row['matches_saved_native'],nativeid==target,'native saved match');exact(row['native_greedy_is_EOS'],nativeid in EOS,'native EOS');exact(row['raw_top_tie_count'],int(np.count_nonzero(a==maximum)),'raw ties');exact(row['native_top_tie_count'],int(np.count_nonzero(native==np.max(native))),'native ties');exact(row['raw_native_argmax_disagree'],rawid!=nativeid,'raw/native disagreement')
    if phase=='self_replay':assert nativeid==target,'self replay mismatch'
    pair=s['source_model']+' -> '+row['scoring_model'];native_match_by_pair.setdefault(pair,{'matches':0,'total':0});native_match_by_pair[pair]['matches']+=int(nativeid==target);native_match_by_pair[pair]['total']+=1;raw_native_disagreements+=int(rawid!=nativeid)
    def check_token(t,label):
     token=t['id'];exact(t['logit'],float(a[token]),label+' logit');exact(t['rank'],int(np.count_nonzero(a>a[token]))+1,label+' rank');prob(t['probability'],probs[token],label+' p')
    top=row['top_k'];exact(len(top),8,'top8 length');exact(len({t['id'] for t in top}),8,'top8 unique');topvalues=[float(a[t['id']]) for t in top];exact(topvalues,sorted(topvalues,reverse=True),'top8 ordering');exact(topvalues,sorted(np.partition(a,-8)[-8:].tolist(),reverse=True),'top8 values')
    exact(row['top1'],top[0],'top1');exact(row['top2'],top[1],'top2');exact(row['raw_argsort_top1_id'],top[0]['id'],'argsort top1')
    for i,t in enumerate(top):check_token(t,'top'+str(i+1))
    for eosid in EOS:exact(row['EOS'+str(eosid)]['id'],eosid,'EOS ID');check_token(row['EOS'+str(eosid)],'EOS'+str(eosid))
    exact(row['top1_minus_top2_logit'],topvalues[0]-topvalues[1],'top margin')
    non=a.copy();non[EOS]=-np.inf;nonid=int(np.argmax(non));eosbest=max(EOS,key=lambda t:a[t]);exact(row['best_nonEOS_id'],nonid,'nonEOS ID');exact(row['best_EOS_id'],eosbest,'EOS best ID');exact(row['best_nonEOS_minus_best_EOS_logit'],float(a[nonid]-a[eosbest]),'EOS margin')
    prob(row['target_probability'],probs[target],'target p');prob(row['joint_EOS_probability'],float(probs[EOS].sum()),'joint EOS p')
    nllerror=near(row['target_NLL_fp32'],-lp[target],'target NLL');eoslogits=a[EOS];eosmax=float(np.max(eoslogits));eoslse=eosmax+math.log(float(np.exp(eoslogits-eosmax).sum()));eosnllerror=near(row['joint_EOS_NLL'],lse-eoslse,'EOS NLL')
    MAX_ERRORS['NLL_absolute']=max(MAX_ERRORS['NLL_absolute'],nllerror,eosnllerror)
    entropy=float(-np.sum(probs*lp,dtype=np.float64));enterror=near(row['entropy_nats'],entropy,'entropy',absolute=5e-5);MAX_ERRORS['entropy_absolute']=max(MAX_ERRORS['entropy_absolute'],enterror);sumerror=near(row['probability_sum'],1.0,'probability sum',absolute=1e-4);MAX_ERRORS['probability_sum_absolute']=max(MAX_ERRORS['probability_sum_absolute'],sumerror)
    exact(row['logits_finite'],True,'finite logits flag');exact(row['probabilities_finite'],True,'finite p flag')
    writer.writerow({'source_id':row['source_id'],'case_id':row['case_id'],'split':row['split'],'source_model':row['source_model'],'scoring_model':row['scoring_model'],'phase':row['phase'],'k':row['k'],'context_sha256':row['context_sha256'],'target_id':target,'native_greedy_id':nativeid,'self_replay_match':nativeid==target if phase=='self_replay' else '', 'raw_native_argmax_disagree':rawid!=nativeid,'target_NLL_abs_error':nllerror,'joint_EOS_NLL_abs_error':eosnllerror,'entropy_abs_error':enterror,'passed':True});csvfile.flush();VERIFIED+=1
   if VERIFIED%63==0:print(json.dumps({'event':'CPU_probes_verified','count':VERIFIED,'total':len(rows)}),flush=True)
 raw_files={p.resolve() for p in (RUN/'raw_logits').glob('*.npz')};exact(raw_files,raw_evidence_paths,'all raw evidence accounted')
 checks=lines(RUN/'self_replay_checks.jsonl');selfrows=[r for r in rows if r['phase']=='self_replay'];exact(len(checks),len(selfrows),'self checks count');checkidx={(x['source_id'],x['k']):x for x in checks};exact(len(checkidx),budget['self_replay_scores'],'self checks unique')
 for row in selfrows:
  check=checkidx[(row['source_id'],row['k'])];exact(check['saved_id'],row['target_id'],'self saved ID');exact(check['native_greedy_id'],row['native_greedy_id'],'self native');exact(check['passed'],True,'self passed');exact(check['context_sha256'],row['context_sha256'],'self context')
 self_validation=read(RUN/'self_replay_validation.json');exact(self_validation['passed'],True,'self gate');exact(self_validation['checks'],budget['self_replay_scores'],'self gate count')
 events=lines(RUN/'events.jsonl');gate=[i for i,e in enumerate(events) if e['event']=='all_self_replays_passed'];exact(len(gate),1,'one self gate');cross_start=[i for i,e in enumerate(events) if e.get('phase')=='cross_model'];assert cross_start and gate[0]<min(cross_start),'self gate before all cross work'
 completed=[e for e in events if e['event']=='trajectory_completed'];started_events=[e for e in events if e['event']=='trajectory_started'];expected_combos={(s['source_id'],label) for s in sources for label in labels};exact(len(completed),budget['trajectory_model_combinations'],'completed combinations');exact(len(started_events),len(completed),'started combinations');exact({(e['source_id'],e['scoring_model']) for e in completed},expected_combos,'combination identities')
 actual={'forced_output_token_steps':sum(e['forced_output_steps'] for e in completed),'prompt_tokens':sum(e['prompt_tokens'] for e in completed),'prefill_chunk_tokens':sum(e['prompt_tokens']-1 for e in completed),'final_prompt_steps':len(completed),'probe_scores':sum(e['probes'] for e in completed),'trajectory_model_combinations':len(completed)}
 exact(actual,completion['actual'],'actual completion counters')
 for k,v in actual.items():exact(v,budget['probe_model_scores' if k=='probe_scores' else k],'actual/planned '+k)
 for e in completed:
  s=source_by_id[e['source_id']];exact(e['forced_output_steps'],s['max_k'],'trajectory forced steps');exact(e['prompt_tokens'],len(s['prompt_ids']),'trajectory prompts');exact(e['probes'],len(s['probes']),'trajectory probes')
 exact(sum(e['event']=='execution_started' for e in events),1,'one run');exact(sum(e['event']=='forward_scoring_completed' for e in events),1,'one completion');exact(completion['new_notes'],0,'new notes');exact(completion['training_updates'],0,'training');exact(completion['retries'],0,'retries');exact(completion['Test1_opened'],False,'forbidden split');exact(completion['additional_experiments_started'],False,'followup');exact(completion['historical_E2_selection'],'E2-134','historical selection');exact(completion['submission_primary'],'E0','submission')
 protection=read(RUN/'preservation_before.json');changed=[]
 for path,expected in protection.items():
  actual_sha=sha(path)
  if actual_sha!=expected['sha256'] or safe(path).stat().st_size!=expected['bytes']:changed.append(path)
 exact(changed,[],'protected hashes and bytes')
 result={'started_at':started,'completed_at':now(),'reviewer':'independent numerical_review agent','status':'passed','method':'Independent stdlib/NumPy CPU recomputation from each full saved raw logit vector and native-normalized vector; no model imports, model loading, runner imports, model forward, or generation.','score_rows_verified':VERIFIED,'self_replay_rows_verified':len(selfrows),'cross_rows_verified':len(rows)-len(selfrows),'raw_evidence_files_verified':len(raw_evidence_paths),'source_files_hashed':source_hash_checks,'protected_files_hashed':len(protection),'protected_files_unchanged':True,'frozen_hashes_match':True,'same_prefix_context_hashes_all_three_models':True,'all_27_self_replays_precede_cross_scoring':True,'budget_recomputed':budget,'actual_counters_recomputed_from_events':actual,'max_numerical_errors':MAX_ERRORS,'numerical_tolerances':{'FP32_NLL_absolute':3e-5,'probability_relative':5e-5,'probability_underflow_absolute':1e-44,'entropy_absolute':5e-5,'probability_sum_absolute':1e-4,'ranks_argmax_logit_margins_ids_hashes':'exact'},'native_dtype_counts':dtype_counts,'native_saved_match_by_source_and_scorer':native_match_by_pair,'raw_native_argmax_disagreements':raw_native_disagreements,'period_and_position_checks':period_checks,'script_sha256':sha(__file__),'verification_csv_sha256':sha(output),'limitations':['Native argmax is independently recomputed from saved native-normalized vectors; MLX native reduction arithmetic itself is not reexecuted.','Single-token decoded display strings are not independently retokenized or clinically interpreted.','Sparse probe evidence does not estimate complete loop escape probability or earliest causal divergence.'],'model_forward_by_reviewer':0,'Test1_access':False,'new_generated_notes':0,'training_updates':0,'historical_E2_selection':'E2-134','submission_primary':'E0'}
 dump('D3C_independent_numerical_audit.json',result)
 print(json.dumps({'event':'CPU_audit_passed','verified':VERIFIED,'protected_files':len(protection),'max_errors':MAX_ERRORS,'actual':actual},ensure_ascii=False),flush=True)

if __name__=='__main__':
 try:audit()
 except BaseException as exc:
  dump('D3C_independent_numerical_audit_failure.json',{'timestamp':now(),'status':'failed','error':repr(exc),'traceback':traceback.format_exc(),'verified_probe_rows_before_failure':VERIFIED,'maximum_errors_observed':MAX_ERRORS,'model_forward_by_reviewer':0,'no_automatic_retry':True})
  raise
