"""Independent CPU artifact audit. No runner/model imports; supports protocol hard stop."""
import sys,json,hashlib,math,csv,ast
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parent
import numpy as np
EOS=[151643,151645]
def j(p):return json.loads(Path(p).read_text())
def lines(p):return [json.loads(v) for v in p.read_text().splitlines()] if p.exists() else []
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(n,x):
 with (R/n).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
checks=[]
def check(n,ok):
 checks.append({'check':n,'passed':bool(ok)})
 assert ok,n
def near(n,x,y,eps=1e-6):check(n,math.isfinite(x) and math.isfinite(y) and abs(x-y)<=eps)
def logsum(a):return float(np.logaddexp.reduce(a.astype(np.float64)))
def idsha(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
inp=j(R/'prepared_inputs.json');proto=j(R/'execution_protocol.json');events=lines(R/'events.jsonl')
for f,k in [('run_d4.py','runner_sha256'),('audit_d4.py','cpu_auditor_sha256'),('prepared_inputs.json','prepared_inputs_sha256'),('preservation_before.json','preservation_manifest_sha256')]:check('frozen '+f,sha(R/f)==proto[k])
expected={};sources={s['id']:s for s in inp['sources']};refs={r['id']:r for r in inp['reference']}
for s in inp['sources']:
 for p in s['probes']:
  k=p['k_zero_based'];h=idsha(s['prompt_ids']+s['saved_ids'][:k]);check('context '+s['id']+str(k),h==p['context_ids_sha256_canonical_json'])
  for model in ['Base','E2-201','E3-201']:expected.setdefault((model,h),[]).append((s,k))
check('expected390',len(expected)==390)
rows=lines(R/'endpoint_scores.jsonl');check('unique endpoint keys',len({(r['scorer'],r['context_sha256']) for r in rows})==len(rows))
auditrows=[];max_rawpath=0.;max_native=0.;max_diag=0.;failed_numeric=[]
for i,r in enumerate(rows):
 rawfile=R/r['raw_file'];check('raw hash '+str(i),sha(rawfile)==r['raw_sha256'])
 with np.load(rawfile,allow_pickle=False) as n:
  raw=n['logits_fp32'];native=n['native_logprobs_fp32'];check('shapes '+str(i),raw.ndim==1 and raw.shape==native.shape and str(raw.dtype)==str(native.dtype)=='float32');check('finite '+str(i),np.isfinite(raw).all() and np.isfinite(native).all())
 x=raw.astype(np.float64);z=logsum(x);target=r['target'];eos=z-logsum(x[EOS]);nll=z-x[target]
 near('raw target '+str(i),r['raw_FP64_target_NLL'],float(nll));near('raw EOS '+str(i),r['raw_FP64_joint_EOS_NLL'],eos)
 near('native target '+str(i),r['native_target_NLL'],-float(native[target]));near('native EOS '+str(i),r['native_joint_EOS_NLL'],-logsum(native[EOS]))
 lp=x-z;near('entropy '+str(i),r['raw_FP64_entropy'],float(-np.sum(np.exp(lp)*lp)))
 near('EOS p '+str(i),r['raw_FP64_EOS_probability'],float(np.exp(lp[EOS]).sum()))
 check('native greedy '+str(i),r['native_greedy']==int(np.argmax(native)));check('raw greedy '+str(i),r['raw_greedy']==int(np.argmax(raw)))
 check('target rank '+str(i),r['target_rank']==1+int(np.count_nonzero(raw>raw[target])))
 check('native ties '+str(i),r['native_top_ties']==int(np.count_nonzero(native==native.max())))
 check('raw ties '+str(i),r['raw_top_ties']==int(np.count_nonzero(raw==raw.max())))
 rawerr=max(abs(r['raw_FP64_target_NLL']-nll),abs(r['raw_FP64_joint_EOS_NLL']-eos));nativeerr=max(abs(-float(native[target])-nll),abs(-logsum(native[EOS])-eos));diagerr=max(abs(r['diagnostic_FP32_target_NLL']-nll),abs(r['diagnostic_FP32_joint_EOS_NLL']-eos))
 max_rawpath=max(max_rawpath,float(rawerr));max_native=max(max_native,float(nativeerr));max_diag=max(max_diag,float(diagerr));passed=diagerr<=1e-4 and r['probability_error']<=1e-5 and r['entropy_error']<=1e-4
 check('pass flag '+str(i),passed==r['numerical_pass']);near('maxcross '+str(i),r['max_cross_precision_NLL_error'],max(nativeerr,diagerr))
 near('diag bound scalar '+str(i),r['diagnostic_NLL_error'],float(diagerr))
 near('target p '+str(i),r['raw_FP64_target_probability'],float(np.exp(lp[target])))
 near('probability error '+str(i),r['probability_error'],max(abs(r['diagnostic_target_probability']-float(np.exp(lp[target]))),abs(r['diagnostic_EOS_probability']-float(np.exp(lp[EOS]).sum()))))
 near('entropy error '+str(i),r['entropy_error'],abs(r['diagnostic_entropy']-float(-np.sum(np.exp(lp)*lp))))
 if not passed:failed_numeric.append(i)
 if r['kind']=='saved':
  check('saved key membership '+str(i),(r['scorer'],r['context_sha256']) in expected);s=sources[r['source_id']];check('saved target '+str(i),s['saved_ids'][r['k']]==target)
 else:
  rr=refs[r['source_id']];check('reference context '+str(i),rr['context_sha256']==r['context_sha256'] and rr['EOS_id']==target)
 auditrows.append({'index':i,'kind':r['kind'],'scorer':r['scorer'],'case':r['case'],'source_id':r['source_id'],'k':r['k'],'native_greedy':r['native_greedy'],'target':target,'same_path_error':float(rawerr),'native_vs_raw_NLL_error':float(nativeerr),'diagnostic_FP32_vs_raw_NLL_error':float(diagerr),'within_frozen_cross_precision_bound':passed})
selfs=lines(R/'self_checks.jsonl');views=lines(R/'source_views.jsonl');gate=[i for i,e in enumerate(events) if e['event']=='all_self_replays_passed'];cross=[i for i,e in enumerate(events) if e.get('phase') in ['cross','reference']]
check('no cross before self gate',not cross or (len(gate)==1 and min(cross)>gate[0] and len(selfs)==142 and all(x['passed'] for x in selfs)))
for s in selfs:
 r=next(r for r in rows if r['scorer']==s['scorer'] and r['context_sha256']==s['context_sha256']);check('self record consistency',s['passed']==(r['native_greedy']==s['target']))
complete=(R/'forward_completion.json').exists();failures=sorted(R.glob('failure_*.json'));failures=[p for p in failures if 'preservation' not in p.name]
if complete:
 done=j(R/'forward_completion.json');check('all426',len(rows)==426);check('allself142',len(selfs)==142 and all(s['passed'] for s in selfs));check('zero numerical fail',not failed_numeric);check('all108',done['actual']['trajectories_completed']==108)
else:
 check('recorded hard stop',len(failures)>=1 and any(e['event']=='hard_stop' for e in events));done=j(failures[-1]);check('no run retries',len([e for e in events if e['event']=='model_execution_started'])==1)
 if failed_numeric:
  check('stopped at first numeric failed endpoint',failed_numeric==[len(rows)-1]);check('numeric incident exists',(R/'numerical_stop.json').exists())
if complete:
 savedrows=[r for r in rows if r['kind']=='saved'];refrows=[r for r in rows if r['kind']=='reference']
 check('all expected saved contexts',set((r['scorer'],r['context_sha256']) for r in savedrows)==set(expected))
 check('all expected references',set((r['scorer'],r['context_sha256']) for r in refrows)==set((m,rr['context_sha256']) for m in ['Base','E2-201','E3-201'] for rr in inp['reference']))
 check('426 saved source alias views',len(views)==426 and len({(v['source_id'],v['scorer'],v['k']) for v in views})==426)
 for view in views:
  s=sources[view['source_id']];row=next(r for r in savedrows if r['scorer']==view['scorer'] and r['context_sha256']==view['context_sha256'])
  check('alias context and target',idsha(s['prompt_ids']+s['saved_ids'][:view['k']])==view['context_sha256'] and s['saved_ids'][view['k']]==view['saved_target'])
  check('alias native match',view['native_greedy']==row['native_greedy'] and view['matches_saved']==(row['native_greedy']==view['saved_target']))
 body=lines(R/'reference_body_tokens.jsonl');summaries=lines(R/'reference_summary.jsonl')
 check('body count26289',len(body)==26289 and len({(b['scorer'],b['case'],b['body_index']) for b in body})==26289)
 check('36 ref summaries',len(summaries)==36)
 max_body_error=0.
 for b in body:
  rr=refs['Reference__'+b['case']];check('body target',rr['body_ids'][b['body_index']]==b['target'])
  near('body scalar decomposition',b['raw_FP64_target_NLL'],b['raw_FP64_logsumexp']-b['raw_target_logit'])
  error=abs(b['raw_FP64_target_NLL']-b['diagnostic_FP32_target_NLL']);max_body_error=max(max_body_error,error)
  check('body diagnostic tolerance',error<=1e-4 and b['diagnostic_NLL_error']<=1e-4 and b['probability_error']<=1e-5 and b['entropy_error']<=1e-4 and b['numerical_pass'])
 for sm in summaries:
  bb=[b for b in body if b['case']==sm['case'] and b['scorer']==sm['scorer']];rr=refs['Reference__'+sm['case']]
  check('summary body count',len(bb)==sm['body_tokens']==len(rr['body_ids']))
  near('body sum',sm['body_NLL_sum_FP64'],sum(b['raw_FP64_target_NLL'] for b in bb));near('body mean',sm['body_NLL_mean_FP64'],sum(b['raw_FP64_target_NLL'] for b in bb)/len(bb))
 completed=[e for e in events if e['event']=='trajectory_complete'];check('108 completion events',len(completed)==108)
 check('saved source pairs72',len({(e['scorer'],e['source']) for e in completed if e['kind']=='saved'})==72)
 check('ref source pairs36',len({(e['scorer'],e['source']) for e in completed if e['kind']=='reference'})==36)
 for k,v in inp['expected_actual_budget'].items():check('exact expected '+k,done['actual'][k]==v)
 check('one model attempt',len([e for e in events if e['event']=='model_execution_started'])==1)
else:
 max_body_error=None
actual=done['actual'];check('endpoint counts',actual['saved_endpoint_vectors']+actual['reference_endpoint_vectors']==len(rows))
for key in ['prompt_tokens','forced_tokens','saved_endpoint_vectors','reference_endpoint_vectors','body_token_scores','trajectories_started']:check('budget '+key,actual[key]<=proto['limits'][key])
check('total token bound',actual['prompt_tokens']+actual['forced_tokens']<=298008)
check('no extra raw files',len(list((R/'raw_logits').glob('*.npz')))==len(rows))
# Frozen original files retained; only new-run output writes occurred.
protected=j(R/'preservation_before.json')
for p,v in protected.items():check('preserved '+p,Path(p).stat().st_size==v['bytes'] and sha(p)==v['sha256'])
with (R/'CPU_endpoint_verification.csv').open('x',newline='',encoding='utf-8-sig') as f:
 if auditrows:w=csv.DictWriter(f,fieldnames=list(auditrows[0]));w.writeheader();w.writerows(auditrows)
dump('CPU_audit.json',{'at':datetime.now(ZoneInfo('America/New_York')).isoformat(),'artifact_integrity_audit':'passed','diagnostic_completed':complete,'frozen_numerical_criterion_passed':not failed_numeric,'checks':len(checks),'check_results':checks,'verified_endpoint_vectors':len(rows),'self_checks_recorded':len(selfs),'self_matches':sum(s['passed'] for s in selfs),'cross_or_reference_started':bool(cross),'max_errors':{'same_raw_FP64_path':max_rawpath,'native_vs_raw_FP64_NLL':max_native,'diagnostic_FP32_vs_raw_FP64_NLL':max_diag},'native_NLL_difference_is_not_failure':True,'body_target_NLL_max_FP32_FP64_error':max_body_error,'body_audit_limit':'Body raw full-vocabulary matrices were not retained; target/logsumexp scalar decomposition and all recorded diagnostics checked; endpoints audited against full raw vectors.','failed_numerical_endpoint_indices':failed_numeric,'actual':actual,'protected_sources_unchanged':len(protected),'CPU_forward_calls':0,'new_generation':0,'training':0,'test1':False,'interpretation':'Integrity pass does not override a numerical protocol stop or establish model efficacy.'})
print(json.dumps({'status':'complete' if complete else 'hard_stop_verified','endpoints':len(rows),'checks':len(checks),'max_errors':{'samepath':max_rawpath,'native':max_native,'diagnostic':max_diag}},ensure_ascii=False))
