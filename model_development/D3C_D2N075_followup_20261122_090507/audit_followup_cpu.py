"""Independent CPU-only follow-up audit. No model/runner import or forward."""
import sys,os,json,hashlib,math,csv,re,traceback,importlib.metadata
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
RUN=Path(__file__).resolve().parent
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TMPDIR=str(RUN/'runtime_tmp'))
EOS=[151643,151645];VERIFIED=0
MAX_ERRORS={'NLL_absolute':0.0,'probability_relative_nonunderflow':0.0,'probability_absolute':0.0,'entropy_absolute':0.0,'probability_sum_absolute':0.0}
def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()
def safe(p):
 p=Path(p).resolve()
 if re.search(r'test[_ -]?1',str(p),re.I):raise PermissionError('Forbidden split')
 return p
def read(p):return json.loads(safe(p).read_text())
def rows(p):return [json.loads(x) for x in safe(p).read_text().splitlines() if x.strip()]
def sha(p):
 h=hashlib.sha256()
 with safe(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ih(xs):return hashlib.sha256(json.dumps(xs,separators=(',',':')).encode()).hexdigest()
def dump(n,x):
 p=RUN/n;assert p.parent==RUN
 with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def exact(a,b,label):
 if a!=b:raise AssertionError((label,a,b))
def near(a,b,label,atol=3e-5,rtol=0.0):
 delta=abs(float(a)-float(b))
 if not math.isfinite(float(a)) or delta>atol+rtol*abs(float(b)):raise AssertionError((label,a,float(b),atol,rtol))
 return delta
def probability(a,b,label):
 d=near(a,b,label,atol=1e-44,rtol=5e-5);rel=d/abs(float(b)) if b>1e-37 else 0.0;MAX_ERRORS['probability_absolute']=max(MAX_ERRORS['probability_absolute'],d);MAX_ERRORS['probability_relative_nonunderflow']=max(MAX_ERRORS['probability_relative_nonunderflow'],rel)
def audit():
 global VERIFIED
 started=now();m=read(RUN/'source_probe_manifest.json');p=read(RUN/'execution_protocol.json');completion=read(RUN/'completion.json');s=m['source'];labels=[x['label'] for x in m['models']]
 exact(labels,['Base','E2-134','E2-201'],'labels');exact(s['source_id'],'E2-134__D2N075','source')
 for n,k in [('run_followup.py','runner_sha256'),('source_probe_manifest.json','input_manifest_sha256'),('preservation_before.json','protected_manifest_sha256'),('reused_scores.jsonl','reuse_scores_sha256')]:exact(sha(RUN/n),p[k],'frozen '+n)
 exact({k:importlib.metadata.version(k) for k in m['versions']},m['versions'],'versions')
 exact(m['budget'],p['budget'],'budget');expected={'trajectory_model_combinations':3,'new_probe_model_scores':12,'reused_D3C_probe_model_scores':9,'forced_output_token_steps':201,'prompt_tokens':5295,'prefill_chunk_tokens':5292,'final_prompt_steps':3,'max_new_context_length':1832};exact(m['budget'],expected,'authorized budget')
 for f in s['source_files'].values():exact(sha(f['path']),f['sha256'],'source hash');exact(safe(f['path']).stat().st_size,f['bytes'],'source size')
 req=read(s['source_files']['request.json']['path'])['case'];saved=[x['id'] for x in rows(s['source_files']['tokens.jsonl']['path'])];prompt=req['input_ids'];exact(prompt,s['prompt_ids'],'prompt');exact(saved,s['saved_ids'],'saved');exact(ih(prompt),s['prompt_ids_sha256'],'prompt hash');exact(ih(saved),s['saved_ids_sha256'],'saved hash');exact(req['split'],'valid','split');assert req.get('encounter_id') in (None,'D2N075')
 exact(len(prompt),1765,'prompt length');exact(s['max_k'],67,'max new k');exact([x['k'] for x in s['probes']],[43,44,66,67],'new positions');positions={x['k']:x for x in m['all_positions']};exact(set(positions),{43,44,66,67,86,87,110},'all positions')
 for k,q in positions.items():exact(q['context_sha256'],ih(prompt+saved[:k]),'context hash');exact(q['context_length'],len(prompt)+k,'context length');exact(q['saved_target_id'],saved[k],'target')
 exact(max(q['context_length'] for q in s['probes']),expected['max_new_context_length'],'max new context');exact(3*s['max_k'],201,'forced count');exact(3*len(prompt),5295,'prompt budget')
 new=rows(RUN/'probe_scores.jsonl');reused=rows(RUN/'reused_scores.jsonl');combined=rows(RUN/'combined_scores.jsonl');exact(len(new),12,'new count');exact(len(reused),9,'reused count');exact(len(combined),21,'combined count')
 expected_keys={(k,label) for k in positions for label in labels};exact({(x['k'],x['scoring_model']) for x in combined},expected_keys,'all score keys');exact(len({(x['k'],x['scoring_model']) for x in new}),12,'new unique');exact({x['k'] for x in new},{43,44,66,67},'new keys');exact({x['k'] for x in reused},{86,87,110},'reuse keys')
 cidx={(x['k'],x['scoring_model']):x for x in combined};reusechecks=[]
 for x in new:
  c=cidx[(x['k'],x['scoring_model'])];exact(c,{**x,'origin':'new_forward','followup_position_role':m['position_roles'][str(x['k'])]},'combined new copy')
 for x in reused:
  exact(cidx[(x['k'],x['scoring_model'])],x,'combined reused copy');exact(x['origin'],'reused_D3C_no_model_call','reuse origin');exact(sha(x['original_score_file']),x['original_score_file_sha256'],'old score file hash');old=[v for v in rows(x['original_score_file']) if v['source_id']==x['source_id'] and v['k']==x['k'] and v['scoring_model']==x['scoring_model']];exact(len(old),1,'old unique');old=old[0];exact(hashlib.sha256(json.dumps(old,sort_keys=True,separators=(',',':')).encode()).hexdigest(),x['original_row_sha256'],'old row hash')
  for key,value in old.items():
   if key!='raw_evidence_file':exact(x[key],value,'reused score field '+key)
  exact(sha(RUN/x['raw_evidence_file']),sha(x['original_raw_evidence_file']),'copied NPZ bytes');reusechecks.append({'k':x['k'],'model':x['scoring_model'],'original_row_hash':x['original_row_sha256'],'copied_raw_sha256':x['raw_evidence_sha256'],'passed':True})
 import numpy as np
 exact(np.__version__,m['versions']['numpy'],'numpy version');evidence_paths=set();dtypecounts={};matches={};ties=0;native_raw_disagreements=0;argsort_native_disagreements=0
 output=RUN/'independent_probe_verification.csv'
 with output.open('x',newline='',encoding='utf8') as f:
  writer=csv.DictWriter(f,fieldnames=['k','scoring_model','origin','context_sha256','target_id','native_greedy_id','target_NLL_abs_error','joint_EOS_NLL_abs_error','entropy_abs_error','passed']);writer.writeheader();f.flush()
  for row in combined:
   k=row['k'];q=positions[k];exact(row['source_id'],s['source_id'],'source ID');exact(row['source_model'],'E2-134','source model');exact(row['case_id'],'D2N075','case ID');exact(row['split'],'valid','split');exact(row['source_finish'],'length','source finish')
   for name in ['context_sha256','context_length','saved_target_id']:exact(row[name],q[name],'row '+name)
   exact(row['target_id'],saved[k],'target ID');phase='self_replay' if row['scoring_model']=='E2-134' else 'cross_model';exact(row['phase'],phase,'phase')
   if row['origin']=='new_forward':
    npb=next(x for x in s['probes'] if x['k']==k)
    for name in ['position_types','cycle_phase','repeat_candidate_id']:exact(row[name],npb[name],'new probe '+name)
   evidence=safe(RUN/row['raw_evidence_file']);assert evidence.is_relative_to(RUN/('raw_logits' if row['origin']=='new_forward' else 'reused_logits'));exact(sha(evidence),row['raw_evidence_sha256'],'raw hash');assert evidence not in evidence_paths;evidence_paths.add(evidence)
   with np.load(evidence,allow_pickle=False) as z:
    exact(set(z.files),{'logits_fp32','native_logprobs_fp32'},'raw arrays');raw=z['logits_fp32'];native=z['native_logprobs_fp32'];exact(str(raw.dtype),'float32','raw dtype');exact(str(native.dtype),'float32','native dtype');exact(raw.shape,native.shape,'vector shape');exact(raw.ndim,1,'vector dimensionality');assert raw.size>max(EOS) and np.isfinite(raw).all() and np.isfinite(native).all()
    dtypecounts[row['logits_dtype']]=dtypecounts.get(row['logits_dtype'],0)+1
    if 'bfloat16' in row['logits_dtype']:assert np.all((raw.view(np.uint32)&65535)==0) and np.all((native.view(np.uint32)&65535)==0)
    a=raw.astype(np.float64);maximum=float(a.max());lse=maximum+math.log(float(np.exp(a-maximum).sum(dtype=np.float64)));lp=a-lse;ps=np.exp(lp);target=row['target_id'];rawid=int(raw.argmax());nativeid=int(native.argmax())
    exact(row['native_greedy_id'],nativeid,'native argmax');exact(row['raw_argmax_id'],rawid,'raw argmax');exact(row['matches_saved_native'],nativeid==target,'saved match');exact(row['native_greedy_is_EOS'],nativeid in EOS,'EOS selected');exact(row['target_rank'],int(np.count_nonzero(a>a[target]))+1,'target rank');exact(row['raw_top_tie_count'],int(np.count_nonzero(a==maximum)),'raw ties');exact(row['native_top_tie_count'],int(np.count_nonzero(native==native.max())),'native ties');exact(row['raw_native_argmax_disagree'],rawid!=nativeid,'raw native disagreement')
    if phase=='self_replay':assert nativeid==target
    matches.setdefault(row['scoring_model'],{'matches':0,'total':0});matches[row['scoring_model']]['matches']+=int(nativeid==target);matches[row['scoring_model']]['total']+=1;ties+=int(row['raw_top_tie_count']>1);native_raw_disagreements+=int(rawid!=nativeid);argsort_native_disagreements+=int(row['raw_argsort_top1_id']!=nativeid)
    top=row['top_k'];exact(len(top),8,'top8');exact(len({x['id'] for x in top}),8,'top8 unique');topv=[float(a[x['id']]) for x in top];exact(topv,sorted(np.partition(a,-8)[-8:].tolist(),reverse=True),'top8 values');exact(row['top1'],top[0],'top1');exact(row['top2'],top[1],'top2');exact(row['raw_argsort_top1_id'],top[0]['id'],'argsort top1')
    for t in top+[row['EOS151643'],row['EOS151645']]:
     ident=t['id'];exact(t['logit'],float(a[ident]),'token logit');exact(t['rank'],int(np.count_nonzero(a>a[ident]))+1,'token rank');probability(t['probability'],ps[ident],'token p')
    exact(row['EOS151643']['id'],151643,'EOS1 ID');exact(row['EOS151645']['id'],151645,'EOS2 ID');exact(row['top1_minus_top2_logit'],topv[0]-topv[1],'top margin');non=a.copy();non[EOS]=-np.inf;nonid=int(non.argmax());best=max(EOS,key=lambda t:a[t]);exact(row['best_nonEOS_id'],nonid,'best nonEOS');exact(row['best_EOS_id'],best,'best EOS');exact(row['best_nonEOS_minus_best_EOS_logit'],float(a[nonid]-a[best]),'EOS margin')
    probability(row['target_probability'],ps[target],'target p');probability(row['joint_EOS_probability'],float(ps[EOS].sum()),'joint EOS p');nllerr=near(row['target_NLL_fp32'],-lp[target],'target NLL');emax=float(a[EOS].max());elogsum=emax+math.log(float(np.exp(a[EOS]-emax).sum()));eoserr=near(row['joint_EOS_NLL'],lse-elogsum,'EOS NLL');MAX_ERRORS['NLL_absolute']=max(MAX_ERRORS['NLL_absolute'],nllerr,eoserr);entropy=float(-np.sum(ps*lp,dtype=np.float64));enterr=near(row['entropy_nats'],entropy,'entropy',atol=5e-5);MAX_ERRORS['entropy_absolute']=max(MAX_ERRORS['entropy_absolute'],enterr);sumerr=near(row['probability_sum'],1.0,'probability sum',atol=1e-4);MAX_ERRORS['probability_sum_absolute']=max(MAX_ERRORS['probability_sum_absolute'],sumerr);exact(row['logits_finite'],True,'logit finite');exact(row['probabilities_finite'],True,'prob finite')
    writer.writerow({'k':k,'scoring_model':row['scoring_model'],'origin':row['origin'],'context_sha256':row['context_sha256'],'target_id':target,'native_greedy_id':nativeid,'target_NLL_abs_error':nllerr,'joint_EOS_NLL_abs_error':eoserr,'entropy_abs_error':enterr,'passed':True});f.flush();VERIFIED+=1
 exact({x.resolve() for dirname in ['raw_logits','reused_logits'] for x in (RUN/dirname).glob('*.npz')},evidence_paths,'all vectors accounted')
 selfchecks=rows(RUN/'self_replay_checks.jsonl');exact(len(selfchecks),4,'new self4');exact({x['k'] for x in selfchecks},{43,44,66,67},'self positions');assert all(x['passed'] and x['saved_id']==saved[x['k']] and x['native_greedy_id']==saved[x['k']] and x['context_sha256']==positions[x['k']]['context_sha256'] for x in selfchecks);sv=read(RUN/'self_replay_validation.json');exact(sv['passed'],True,'self gate');exact(sv['new_matches'],4,'new self matches');exact(sv['reused_historical_self_checks'],3,'old self checks');exact(sv['additional_replay_for_reused_scores'],0,'no replay old')
 events=rows(RUN/'events.jsonl');gate=[i for i,e in enumerate(events) if e['event']=='new_self_replay_gate_passed'];exact(len(gate),1,'single gate');cross=[i for i,e in enumerate(events) if e.get('phase')=='cross_model'];assert cross and gate[0]<min(cross);exact([e['model'] for e in events if e['event']=='model_loading'],['E2-134','Base','E2-201'],'single load order');done=[e for e in events if e['event']=='trajectory_completed'];exact(len(done),3,'new trajectories');exact({(e['source_id'],e['scoring_model']) for e in done},{(s['source_id'],x) for x in labels},'trajectory keys')
 for e in done:exact(e['forced_output_steps'],67,'new max k');exact(e['prompt_tokens'],1765,'new prompt');exact(e['probes'],4,'new probes')
 actual={'forced_output_token_steps':sum(e['forced_output_steps'] for e in done),'prompt_tokens':sum(e['prompt_tokens'] for e in done),'prefill_chunk_tokens':sum(e['prompt_tokens']-1 for e in done),'final_prompt_steps':len(done),'probe_scores':sum(e['probes'] for e in done),'trajectory_model_combinations':len(done)};exact(actual,completion['actual_new'],'actual counters');exact(actual,{'forced_output_token_steps':201,'prompt_tokens':5295,'prefill_chunk_tokens':5292,'final_prompt_steps':3,'probe_scores':12,'trajectory_model_combinations':3},'actual budget');exact(completion['reused_scores'],9,'reused count');exact(completion['combined_scores'],21,'combined count');exact(sum(e['event']=='execution_started' for e in events),1,'single run');exact(sum(e['event']=='forward_scoring_completed' for e in events),1,'single completion')
 for k,v in [('new_notes',0),('training_updates',0),('Test1_opened',False),('retries',0),('historical_selection','E2-134'),('submission_primary','E0'),('other_experiments_started',False)]:exact(completion[k],v,'completion '+k)
 protected=read(RUN/'preservation_before.json');changed=[]
 for path,v in protected.items():
  if sha(path)!=v['sha256'] or safe(path).stat().st_size!=v['bytes']:changed.append(path)
 exact(changed,[],'protected files')
 result={'started_at':started,'completed_at':now(),'reviewer':'independent numerical_review agent','status':'passed','method':'CPU NumPy FP64 recomputation from all21 saved raw vectors and native-normalized vectors, independent source/reuse/hash/event accounting. No model or runner import/load/forward.','new_scores_verified':12,'reused_scores_verified':9,'combined_scores_verified':VERIFIED,'new_self_replay_matches':4,'reused_self_matches':3,'reused_original_fields_and_NPZ_bytes_unchanged':True,'reuse_checks':reusechecks,'new_self_gate_before_cross':True,'actual_new_recomputed_from_events':actual,'planned_budget_verified':expected,'same_prefix_hashes_all_three_models':True,'source_files_hashed':4,'protected_files_hashed':len(protected),'all_protected_unchanged':True,'native_dtype_counts':dtypecounts,'native_saved_match_counts':matches,'raw_top_tied_rows':ties,'raw_native_argmax_disagreements':native_raw_disagreements,'argsort_native_disagreements':argsort_native_disagreements,'max_numerical_errors':MAX_ERRORS,'tolerances_unchanged_from_D3C':{'NLL_absolute':3e-5,'probability_relative':5e-5,'probability_underflow_absolute':1e-44,'entropy_absolute':5e-5,'probability_sum_absolute':1e-4,'IDs_ranks_ties_logits_margins_hashes':'exact'},'limitations':['Native argmax is verified from stored native-normalized vectors; MLX native reduction arithmetic is not reexecuted.','Display token strings are not retokenized or clinically scored.','Sparse forced-prefix scores do not estimate full-cycle exit probability or establish causal entry location.'],'audit_script_sha256':sha(__file__),'verification_csv_sha256':sha(output),'model_forward_by_reviewer':0,'audit_retries':0,'Test1_access':False}
 dump('independent_numerical_audit.json',result);print(json.dumps({'event':'CPU_audit_passed','new':12,'reused':9,'verified':VERIFIED,'protected_files':len(protected),'max_errors':MAX_ERRORS,'actual_new':actual},ensure_ascii=False),flush=True)
if __name__=='__main__':
 try:audit()
 except BaseException as e:
  dump('independent_numerical_audit_failure.json',{'timestamp':now(),'status':'failed','error':repr(e),'traceback':traceback.format_exc(),'verified_rows':VERIFIED,'max_errors':MAX_ERRORS,'model_forward_by_reviewer':0,'no_automatic_retry':True});raise
