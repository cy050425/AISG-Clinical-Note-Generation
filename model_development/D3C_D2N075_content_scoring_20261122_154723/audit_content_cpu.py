"""Independent content-probe audit: saved vectors only, no model operations."""
import sys,os,json,hashlib,csv,re,traceback,importlib.metadata
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
RUN=Path(__file__).resolve().parent
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TMPDIR=str(RUN/'runtime_tmp'))
from independent_vector_check import verify_vector,exact
VERIFIED=0
MAX_ERRORS={'NLL_absolute':0.0,'probability_relative_nonunderflow':0.0,'probability_absolute':0.0,'entropy_absolute':0.0,'probability_sum_absolute':0.0}
PLAN_SHA='65ee8571dcd4490d70a6494998def41a4d873961248d6555a96ed30b474e5a82'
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
def rowsha(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def dump(name,obj):
 p=RUN/name;assert p.parent==RUN
 with p.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def audit():
 global VERIFIED
 started=now();m=read(RUN/'source_probe_manifest.json');protocol=read(RUN/'execution_protocol.json');completion=read(RUN/'completion.json');plan=read(m['plan_file']);source=m['source'];labels=[x['label'] for x in m['models']]
 exact(sha(m['plan_file']),PLAN_SHA,'original frozen plan');exact(m['plan_sha256'],PLAN_SHA,'input plan hash');exact(protocol['frozen_plan_sha256'],PLAN_SHA,'protocol plan hash')
 for name,key in [('run_content_scoring.py','runner_sha256'),('source_probe_manifest.json','input_manifest_sha256'),('preservation_before.json','protected_manifest_sha256'),('reused_scores.jsonl','reuse_scores_sha256')]:exact(sha(RUN/name),protocol[key],'frozen '+name)
 exact(m['budget'],plan['budget'],'plan budget');exact(m['budget'],protocol['budget'],'protocol budget');exact(labels,['Base','E2-134','E2-201'],'models');exact({k:importlib.metadata.version(k) for k in m['versions']},m['versions'],'versions');exact(hashlib.sha256(m['template'].encode()).hexdigest(),m['template_sha256'],'template');exact(sha(m['tokenizer_file']['path']),m['tokenizer_file']['sha256'],'tokenizer')
 for model in m['models']:
  if model['adapter_path']:exact(sha(Path(model['adapter_path'])/'adapters.safetensors'),model['adapter_sha256'],'adapter '+model['label'])
 prompt=source['prompt_ids'];saved=source['saved_ids'];exact(len(prompt),1765,'prompt length');exact(len(saved),4096,'saved length');exact(ih(prompt),source['prompt_ids_sha256'],'prompt hash');exact(ih(saved),source['saved_ids_sha256'],'saved hash');exact(source['source_id'],'E2-134__D2N075','source');exact(source['max_k'],91,'max new k');new_positions=[30,48,71,91];old_positions=[43,44,66,67,86,87,110];exact([x['k'] for x in source['probes']],new_positions,'new positions');exact(m['reused_positions'],old_positions,'reuse positions')
 source_files_hashed=0;own201=None
 for c in m['comparison_sources']:
  for f in c['source_files'].values():exact(sha(f['path']),f['sha256'],'original source hash');exact(safe(f['path']).stat().st_size,f['bytes'],'source size');source_files_hashed+=1
  req=read(c['source_files']['request.json']['path'])['case'];ids=[x['id'] for x in rows(c['source_files']['tokens.jsonl']['path'])];exact(req['input_ids'],prompt,'comparison prompt');exact(ih(ids),c['saved_ids_sha256'],'comparison saved hash')
  if c['source_id']=='E2-134__D2N075':exact(ids,saved,'primary saved IDs')
  if c['source_id']=='E2-201__D2N075':own201=ids
 assert own201 is not None;exact(own201[:30],saved[:30],'shared first30');exact(own201[30],220,'own E2-201 target');exact(saved[30],501,'primary k30 target');exact(m['shared_prefix_replay']['context_sha256'],ih(prompt+saved[:30]),'shared context')
 for p in source['probes']:exact(p['context_sha256'],ih(prompt+saved[:p['k']]),'new context');exact(p['context_length'],len(prompt)+p['k'],'new context length');exact(p['saved_target_id'],saved[p['k']],'new target')
 budget={'trajectory_model_combinations':3,'new_probe_model_scores':12,'reused_probe_model_scores':21,'combined_probe_model_scores':33,'forced_output_token_steps':3*max(new_positions),'prompt_tokens':3*len(prompt),'prefill_chunk_tokens':3*(len(prompt)-1),'final_prompt_steps':3,'max_new_context_length':len(prompt)+max(new_positions),'max_combined_context_length':len(prompt)+max(new_positions+old_positions)}
 for key,value in budget.items():exact(m['budget'][key],value,'budget '+key)
 new=rows(RUN/'probe_scores.jsonl');reused=rows(RUN/'reused_scores.jsonl');combined=rows(RUN/'combined_scores.jsonl');exact(len(new),12,'new12');exact(len(reused),21,'reused21');exact(len(combined),33,'combined33');exact({(x['k'],x['scoring_model']) for x in new},{(k,l) for k in new_positions for l in labels},'new keys');exact({(x['k'],x['scoring_model']) for x in reused},{(k,l) for k in old_positions for l in labels},'reuse keys');exact(len({(x['k'],x['scoring_model']) for x in combined}),33,'all unique keys')
 cidx={(x['k'],x['scoring_model']):x for x in combined}
 for row in new:exact(cidx[(row['k'],row['scoring_model'])],{**row,'origin':'new_forward','current_run_origin':'new_forward'},'combined new record')
 for row in reused:exact(cidx[(row['k'],row['scoring_model'])],{**row,'current_run_origin':'reused_without_model_call'},'combined preserved old record')
 reuse=read(RUN/'reuse_validation.json');original_reuse_file=Path(reuse['original_score_file']);exact(sha(original_reuse_file),reuse['original_score_file_sha256'],'immediate reuse source file');exact((RUN/'reused_scores.jsonl').read_bytes(),safe(original_reuse_file).read_bytes(),'byte-identical old JSONL');exact(reuse['model_calls_for_reuse'],0,'reuse no model');reusechecks=[]
 for entry,row in zip(reuse['checks'],reused):
  exact(entry['original_row_sha256'],rowsha(row),'reused canonical row');exact(entry['historical_origin'],row['origin'],'historical origin');exact(entry['k'],row['k'],'reuse k');exact(entry['model'],row['scoring_model'],'reuse model');exact(sha(entry['raw_source']),row['raw_evidence_sha256'],'original raw');exact(sha(RUN/entry['raw_copy']),row['raw_evidence_sha256'],'copied raw');reusechecks.append({'k':row['k'],'model':row['scoring_model'],'row_sha256':rowsha(row),'raw_sha256':row['raw_evidence_sha256'],'passed':True})
 exact(len(reusechecks),21,'reuse checks')
 evidence_paths=set();native_counts={};dtypecounts={};fixed_rows=[];raw_ties=0;raw_native_disagree=0;argsort_native_disagree=0
 csvpath=RUN/'independent_probe_verification.csv'
 with csvpath.open('x',newline='',encoding='utf8') as f:
  writer=csv.DictWriter(f,fieldnames=['k','scoring_model','current_run_origin','historical_origin','context_sha256','target_id','native_greedy_id','matches_primary_saved_target','fixed_readout_count','target_NLL_abs_error','joint_EOS_NLL_abs_error','entropy_abs_error','passed']);writer.writeheader();f.flush()
  for row in combined:
   k=row['k'];label=row['scoring_model'];isnew=row['current_run_origin']=='new_forward';exact(isnew,k in new_positions,'current origin');exact(row['source_id'],'E2-134__D2N075','row source');exact(row['source_model'],'E2-134','source model');exact(row['case_id'],'D2N075','case');exact(row['split'],'valid','split');exact(row['source_finish'],'length','source finish');exact(row['target_id'],saved[k],'target ID');exact(row['saved_target_id'],saved[k],'saved target');exact(row['context_sha256'],ih(prompt+saved[:k]),'same prefix hash');exact(row['context_length'],len(prompt)+k,'context length');exact(row['phase'],'self_replay' if label=='E2-134' else 'cross_model','phase')
   evidence=safe(RUN/row['raw_evidence_file']);assert evidence.is_relative_to(RUN/('new_logits' if isnew else row['raw_evidence_file'].split('/')[0]));assert evidence.is_relative_to(RUN);exact(sha(evidence),row['raw_evidence_sha256'],'NPZ hash');assert evidence not in evidence_paths;evidence_paths.add(evidence)
   result=verify_vector(row,evidence,isnew)
   for key,value in result['errors'].items():MAX_ERRORS[key]=max(MAX_ERRORS[key],value)
   if label=='E2-134':exact(result['native_greedy_id'],saved[k],'own E2-134 replay')
   if isnew and label=='E2-201' and k==30:exact(result['native_greedy_id'],220,'shared own E2-201 replay');exact(result['matches_saved_native'],False,'different primary target remains normal')
   group=('new' if isnew else 'reused')+'__'+label;native_counts.setdefault(group,{'matches':0,'total':0});native_counts[group]['matches']+=int(result['matches_saved_native']);native_counts[group]['total']+=1;dtypecounts[row['logits_dtype']]=dtypecounts.get(row['logits_dtype'],0)+1;raw_ties+=int(result['raw_top_tie_count']>1);raw_native_disagree+=int(result['raw_argmax_id']!=result['native_greedy_id']);argsort_native_disagree+=int(result['argsort_native_disagreement'])
   for token_id,v in result['fixed_values_fp64'].items():fixed_rows.append({'k':k,'scoring_model':label,'token_id':int(token_id),**v,'passed':True})
   writer.writerow({'k':k,'scoring_model':label,'current_run_origin':row['current_run_origin'],'historical_origin':row['origin'],'context_sha256':row['context_sha256'],'target_id':saved[k],'native_greedy_id':result['native_greedy_id'],'matches_primary_saved_target':result['matches_saved_native'],'fixed_readout_count':result['fixed_readout_count'],'target_NLL_abs_error':result['target_NLL_abs_error'],'joint_EOS_NLL_abs_error':result['joint_EOS_NLL_abs_error'],'entropy_abs_error':result['errors']['entropy_absolute'],'passed':True});f.flush();VERIFIED+=1
 exact(len(fixed_rows),36,'fixed readout36 values');fixedpath=RUN/'independent_fixed_readout_verification.csv'
 with fixedpath.open('x',newline='',encoding='utf8') as f:
  writer=csv.DictWriter(f,fieldnames=['k','scoring_model','token_id','probability_fp64','NLL_fp64','rank','logit','is_native_greedy','passed']);writer.writeheader();writer.writerows(fixed_rows)
 allvectors={p.resolve() for dirname in ['new_logits','raw_logits','reused_logits'] for p in (RUN/dirname).glob('*.npz')};exact(allvectors,evidence_paths,'all33 evidence files accounted')
 selfchecks=rows(RUN/'self_replay_checks.jsonl');exact(len(selfchecks),4,'new self4');exact({x['k'] for x in selfchecks},set(new_positions),'new self positions')
 for x in selfchecks:exact(x['saved_id'],saved[x['k']],'self target');exact(x['native_greedy_id'],saved[x['k']],'self native');exact(x['passed'],True,'self passed');exact(x['context_sha256'],ih(prompt+saved[:x['k']]),'self context')
 sv=read(RUN/'self_replay_validation.json');exact(sv['new_matches'],4,'source self gate');exact(sv['reused_historical_self_scores'],7,'old self7');exact(sv['additional_replay_for_reused_scores'],0,'no old replay')
 shared=read(RUN/'shared_prefix_replay_validation.json');exact(shared['passed'],True,'shared gate');exact(shared['expected_own_native_id'],220,'shared expected');exact(shared['observed_native_id'],220,'shared observed');exact(shared['primary_saved_target_id'],501,'shared primarytarget');exact(shared['context_sha256'],ih(prompt+saved[:30]),'shared gatecontext');exact(shared['extra_forward'],0,'shared extra forward');exact(shared['extra_probe_scores'],0,'shared extra probes')
 events=rows(RUN/'events.jsonl');exact([e['model'] for e in events if e['event']=='model_loading'],['E2-134','E2-201','Base'],'model order');selfg=[i for i,e in enumerate(events) if e['event']=='new_self_replay_gate_passed'];sharedg=[i for i,e in enumerate(events) if e['event']=='shared_prefix_replay_gate_passed'];exact(len(selfg),1,'single selfgate');exact(len(sharedg),1,'single sharedgate');assert selfg[0]<min(i for i,e in enumerate(events) if e.get('phase')=='cross_model');assert sharedg[0]<next(i for i,e in enumerate(events) if e['event']=='model_loading' and e['model']=='Base')
 cumulative=events[sharedg[0]]['cumulative'];exact(cumulative,{'forced_output_token_steps':121,'prompt_tokens':3530,'prefill_chunk_tokens':3528,'final_prompt_steps':2,'probe_scores':5,'trajectory_model_combinations':1},'shared gate before later E2-201 scoring');done=[e for e in events if e['event']=='trajectory_completed'];exact(len(done),3,'trajectories');exact({e['scoring_model'] for e in done},set(labels),'trajectory models')
 for e in done:exact(e['source_id'],source['source_id'],'trajectory source');exact(e['forced_output_steps'],91,'forced pertrajectory');exact(e['prompt_tokens'],1765,'prompt pertrajectory');exact(e['probes'],4,'probes pertrajectory')
 actual={'forced_output_token_steps':sum(e['forced_output_steps'] for e in done),'prompt_tokens':sum(e['prompt_tokens'] for e in done),'prefill_chunk_tokens':sum(e['prompt_tokens']-1 for e in done),'final_prompt_steps':len(done),'probe_scores':sum(e['probes'] for e in done),'trajectory_model_combinations':len(done)};exact(actual,completion['actual_new'],'completion counters');exact(actual,{'forced_output_token_steps':273,'prompt_tokens':5295,'prefill_chunk_tokens':5292,'final_prompt_steps':3,'probe_scores':12,'trajectory_model_combinations':3},'actual cap');attempt=read(RUN/'run_attempt.json');exact(attempt['attempt'],1,'attempt');exact(attempt['max_attempts'],1,'attempt cap');exact(sum(e['event']=='execution_started' for e in events),1,'one start');exact(sum(e['event']=='forward_scoring_completed' for e in events),1,'one completion')
 for key,value in [('new_scores',12),('reused_scores',21),('combined_scores',33),('new_E2_134_self_replay_matches',4),('E2_201_shared_prefix_self_replay_matches',1),('extra_replay_forward_calls',0),('new_notes',0),('training_updates',0),('Test1_opened',False),('retries',0),('historical_selection','E2-134'),('submission_primary','E0'),('other_experiments_started',False)]:exact(completion[key],value,'completion '+key)
 protected=read(RUN/'preservation_before.json');changed=[]
 for path,v in protected.items():
  if sha(path)!=v['sha256'] or safe(path).stat().st_size!=v['bytes']:changed.append(path)
 exact(len(protected),1531,'protection count');exact(changed,[],'protected hashes/sizes');result={'started_at':started,'completed_at':now(),'status':'passed','passed':True,'reviewer':'independent numerical_review agent','method':'Independent CPU FP64 computation from all33 stored raw/native vectors; fixed36 token readouts from12 new vectors; exact hashes/source/context/rank/argmax/lineage/event budget checks. No model or runner import/load/forward.','new_scores_verified':12,'reused_scores_verified':21,'combined_scores_verified':VERIFIED,'new_fixed_token_readout_values_verified':36,'pleasant_minus_new_logit_values_verified':12,'new_E2_134_self_replay_matches':4,'reused_E2_134_self_scores_verified':7,'E2_201_shared_prefix_own_replay_matches':1,'extra_replay_forward_calls':0,'shared_gate_cumulative_counts':cumulative,'actual_new_recomputed':actual,'frozen_plan_sha256':PLAN_SHA,'source_files_hashed':source_files_hashed,'protected_files_hashed':len(protected),'all_protected_unchanged':True,'reused_JSONL_byte_identical':True,'reused_raw_NPZ_byte_identical':True,'old_origin_and_nested_provenance_preserved':True,'reuse_checks':reusechecks,'native_saved_match_counts':native_counts,'native_dtype_counts':dtypecounts,'raw_top_tied_rows':raw_ties,'raw_native_argmax_disagreements':raw_native_disagree,'argsort_native_disagreements':argsort_native_disagree,'max_numerical_errors':MAX_ERRORS,'audit_tolerances':plan['audit_tolerances'],'same_prefix_hashes_all_models':True,'gate_order_verified':True,'audit_script_sha256':sha(__file__),'vector_helper_sha256':sha(RUN/'independent_vector_check.py'),'verification_csv_sha256':sha(csvpath),'fixed_readout_csv_sha256':sha(fixedpath),'limitations':['Native argmax is independently recomputed from saved native-normalized vectors; MLX native reduction arithmetic is not rerun.','Decoded display strings are not retokenized or clinically scored.','ID220 probability is one whitespace token probability, not probability of a demographic phrase.','Sparse forced-prefix probabilities do not identify causal entry or full-cycle exit probability.'],'model_forward_by_reviewer':0,'audit_retries':0,'Test1_access':False}
 dump('independent_numerical_audit.json',result);print(json.dumps({'event':'CPU_audit_passed','new':12,'reused':21,'verified':VERIFIED,'fixed_readouts':36,'protected_files':len(protected),'max_errors':MAX_ERRORS,'actual_new':actual},ensure_ascii=False),flush=True)
if __name__=='__main__':
 try:audit()
 except BaseException as e:
  dump('independent_numerical_audit_failure.json',{'timestamp':now(),'status':'failed','error':repr(e),'traceback':traceback.format_exc(),'verified_rows':VERIFIED,'max_errors':MAX_ERRORS,'model_forward_by_reviewer':0,'no_automatic_retry':True});raise
