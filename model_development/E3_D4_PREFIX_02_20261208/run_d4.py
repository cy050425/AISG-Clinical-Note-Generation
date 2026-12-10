"""E3-D4-PREFIX-02. Single bounded teacher-forced run; never sample or train.
--prepare: tokenizer and CPU validation only. --run: one exclusive forward attempt.
"""
import os,sys,json,hashlib,csv,math,time,gc,traceback,argparse,signal,resource,importlib.metadata
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
RUN=Path(__file__).resolve().parent;ROOT=RUN.parent.parent
REVIEW=ROOT/'outputs/e3_independent_review_20261208_01';E3=ROOT/'model_development/E3_LR_20261208';E2=ROOT/'model_development/E2_template_fix_20261115_preflight'
EOS=[151643,151645];LABELS=['E2-201','E3-201','Base']
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(RUN/'runtime_tmp'),XDG_CACHE_HOME=str(RUN/'runtime_cache'),MPLCONFIGDIR=str(RUN/'runtime_cache'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
PROTECTED={};OPENED=set();BLOCKED=[];START=None
COUNT={'model_loads':0,'forward_calls':0,'prompt_tokens':0,'forced_tokens':0,'saved_endpoint_vectors':0,'reference_endpoint_vectors':0,'body_token_scores':0,'trajectories_started':0,'trajectories_completed':0}
LIMIT={'prompt_tokens':230391,'forced_tokens':67617,'total_tokens':298008,'saved_endpoint_vectors':390,'reference_endpoint_vectors':36,'body_token_scores':26325,'trajectories_started':108,'wall_seconds':7200,'disk_bytes':2*1024**3,'peak_RSS_bytes':16*1024**3}
SCORES={};SELF=[];PSEUDO_LOOKUPS=[]
def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ids_sha(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def lines(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def dump(n,d):
 with (RUN/n).open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)
def append(n,d):
 with (RUN/n).open('a',encoding='utf-8') as f:f.write(json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n')
def event(name,**kw):
 d={'time':now(),'event':name,**kw};append('events.jsonl',d);print(json.dumps(d,ensure_ascii=False),flush=True)
def checkpath(p,write=False):
 if not isinstance(p,(str,bytes,os.PathLike)):return
 p=Path(os.fsdecode(p)).resolve();ss=str(p).lower()
 if not write and p.name in ['<unknown>','<string>'] and not p.exists():
  PSEUDO_LOOKUPS.append({'time':now(),'path':str(p),'action':'nonexistent pseudo filename; OS ENOENT, no data read'})
  return None
 if any(t in ss for t in ['test1','test_1','test-1','private_mapping']):raise PermissionError('forbidden input '+str(p))
 if write and not p.is_relative_to(RUN):raise PermissionError('write outside run '+str(p))
 if not write and p.is_relative_to(ROOT) and not p.is_relative_to(RUN) and str(p) not in PROTECTED:raise PermissionError('unlisted project input '+str(p))
 return str(p)
def audit(ev,args):
 try:
  if ev=='open' and args:
   mode=args[1];flags=args[2] if isinstance(args[2],int) else 0
   w=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
   p=checkpath(args[0],w)
   if p:OPENED.add(p)
  elif ev in ['os.mkdir','os.remove','os.rmdir','os.chmod','os.utime','os.truncate'] and args:checkpath(args[0],True)
  elif ev in ['os.rename','os.replace','os.link','os.symlink']:
   checkpath(args[0],True);checkpath(args[1],True)
  elif ev in ['socket.connect','socket.connect_ex','subprocess.Popen','os.system']:raise PermissionError('network/subprocess disabled')
 except PermissionError as exc:
  frame=sys._getframe(1)
  BLOCKED.append({'time':now(),'error':str(exc),'caller_file':frame.f_code.co_filename,'caller_function':frame.f_code.co_name,'caller_line':frame.f_lineno})
  raise

def preserve(n):
 changed=[p for p,v in PROTECTED.items() if not Path(p).is_file() or Path(p).stat().st_size!=v['bytes'] or sha(p)!=v['sha256']]
 dump(n,{'time':now(),'protected_files':len(PROTECTED),'changed':changed,'all_unchanged':not changed,'blocked':BLOCKED,'pseudo_lookups':PSEUDO_LOOKUPS,'external_project_files_opened':sorted(p for p in OPENED if p.startswith(str(ROOT)) and not p.startswith(str(RUN)))})
 assert not changed,changed

def resource_snapshot():
 return {'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'peak_MLX_bytes':mx.get_peak_memory() if 'mx' in globals() else None,'disk_bytes':sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()),'elapsed_seconds':time.monotonic()-START if START else 0}

def limits():
 assert not BLOCKED,('unexpected access denied',BLOCKED)
 if START is not None:assert time.monotonic()-START<LIMIT['wall_seconds'],'wall time cap'
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 assert rss<=LIMIT['peak_RSS_bytes'],f'conservative peak RSS cap {rss}'
 disk=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
 assert disk<=LIMIT['disk_bytes'],f'disk cap {disk}'
 for k in ['prompt_tokens','forced_tokens','saved_endpoint_vectors','reference_endpoint_vectors','body_token_scores','trajectories_started']:assert COUNT[k]<=LIMIT[k],(k,COUNT[k])
 assert COUNT['prompt_tokens']+COUNT['forced_tokens']<=LIMIT['total_tokens']
 return {'peak_RSS_bytes':rss,'disk_bytes':disk,'elapsed_seconds':time.monotonic()-START if START else 0}

def prepare():
 global PROTECTED
 assert not (RUN/'prepared_inputs.json').exists()
 plan=read(REVIEW/'proposed_D4_prefix_manifest.json');env=read(E3/'environment_manifest.json');cfg=read(E3/'effective_config.json')
 # Freeze referenced originals, prior review artifacts, historical model/package protections.
 expected={}
 for x in read(REVIEW/'source_manifest.json')+read(REVIEW/'supplemental_source_manifest.json'):expected[str(Path(x['path']).resolve())]=x['sha256']
 for p,v in read(E3/'preservation_before.json').items():
  pp=str(Path(p).resolve())
  if pp in expected:assert expected[pp]==v['sha256']
  expected[pp]=v['sha256']
 extra=[p for p in REVIEW.iterdir() if p.is_file()]
 prior=ROOT/'model_development/E3_D4_PREFIX_01_20261208'
 extra += [p for p in prior.rglob('*') if p.is_file()]
 extra += [E2/'evaluation/step_0000201/adapters.safetensors',E2/'evaluation/step_0000201/adapter_config.json',E3/'evaluation/selected_adapter/adapters.safetensors',E3/'evaluation/selected_adapter/adapter_config.json',E3/'environment_manifest.json',E3/'plan.json']
 extra += list(Path(cfg['model']).iterdir())
 extra += [ROOT/'model_development/D3C_saved_prefix_trajectory_20261122_043410'/f for f in ['run_d3c.py','audit_d3c_cpu.py']]
 for p in extra:
  pp=str(p.resolve());expected.setdefault(pp,sha(p))
 for pp,expect in expected.items():
  assert not any(t in pp.lower() for t in ['test1','private_mapping'])
  actual=sha(pp);assert actual==expect,('original hash changed',pp)
  PROTECTED[pp]={'sha256':actual,'bytes':Path(pp).stat().st_size}
 dump('preservation_before.json',PROTECTED);sys.addaudithook(audit)
 for p in [RUN/'runtime_tmp',RUN/'runtime_cache']:p.mkdir(exist_ok=True)
 versions={k:importlib.metadata.version(k) for k in env['versions']};assert versions==env['versions']
 assert sys.version==env['python']
 assert sha(Path(cfg['model'])/'model.safetensors')==env['model_sha256']
 template_record=read(E3/'plan.json')['intervention'];template=read(template_record['template_source'])['chat_template'];assert hashlib.sha256(template.encode()).hexdigest()==template_record['template_sha256']
 models=[{'label':'E2-201','adapter_path':str(E2/'evaluation/step_0000201'),'sha256':'7430ffc0596ba6641681921ac8a8ff196199e3352311e7b3d6328804c9d94408'},{'label':'E3-201','adapter_path':str(E3/'evaluation/selected_adapter'),'sha256':'a9c741facfa8638c09eb8fdbd0352d989d86ebd2131802bd0c555359e540e06c'},{'label':'Base','adapter_path':None,'sha256':None}]
 for m in models:
  if m['adapter_path']:assert sha(Path(m['adapter_path'])/'adapters.safetensors')==m['sha256']
 sources=[];contexts={}
 for path in plan['paths']:
  pp=[x for x in plan['probes_with_aliases'] if x['case']==path['case'] and x['source_model']==path['source_model']]
  assert len(pp)==path['probe_positions'];req=read(pp[0]['source_request_path']);stream=lines(pp[0]['source_tokens_path']);ids=[x['id'] for x in stream];prompt=req['case']['input_ids']
  assert sha(pp[0]['source_tokens_path'])==pp[0]['source_tokens_sha256']
  assert req['settings']==read(E3/'plan.json')['generation']['generation_parameters'] and req['adapter_sha256']==next(m['sha256'] for m in models if m['label']==path['source_model'])
  assert req['budget']==4096 and len(prompt)==path['prompt_tokens']
  for p in pp:
   k=p['k_zero_based'];h=ids_sha(prompt+ids[:k]);assert h==p['context_ids_sha256_canonical_json'] and len(prompt)+k==p['context_tokens'] and ids[k]==p['saved_target']
   contexts.setdefault(h,[]).append({'source_model':path['source_model'],'case':path['case'],'k':k,'target':ids[k]})
  sources.append({'id':path['source_model']+'__'+path['case'],'case':path['case'],'split':pp[0]['split'],'source_model':path['source_model'],'prompt_ids':prompt,'saved_ids':ids,'probes':pp,'max_k':max(p['k_zero_based'] for p in pp),'original_prompt':req['case']['prompt']})
 assert len(sources)==24 and len(contexts)==130 and sum(len(s['probes']) for s in sources)==142
 # Tokenizer-only preparation. No model allocation / forward.
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(cfg['model'],local_files_only=True,trust_remote_code=False);tok.chat_template=template
 data={}
 for split in ['train','valid']:
  with Path('data/local/aci-bench/data',split+'.csv').open() as f:data[split]=list(csv.DictReader(f))
 refs=[]
 for r in plan['reference_cases']:
  s=next(s for s in sources if s['case']==r['case']);row=data[r['split']][r['row']];assert row['encounter_id']==r['case'] and s['original_prompt'].endswith(row['dialogue'])
  prefix=tok.apply_chat_template([{'role':'user','content':s['original_prompt']}],add_generation_prompt=True,return_dict=False)
  assert prefix==s['prompt_ids'],'Tokenizer prompt mismatch'
  full=tok.apply_chat_template([{'role':'user','content':s['original_prompt']},{'role':'assistant','content':row['note']}],return_dict=False)
  assert full[:len(prefix)]==prefix and len(full)<=6144
  target=full[len(prefix):];ends=[i for i,x in enumerate(target) if x in EOS];assert len(ends)==1 and ends[0]>0
  end=ends[0];assert target[end+1:]==tok.encode('\n',add_special_tokens=False)
  assert len(target)==r['supervised_tokens_including_EOS']
  refs.append({'id':'Reference__'+r['case'],'case':r['case'],'split':r['split'],'prompt_ids':prefix,'body_ids':target[:end],'EOS_id':target[end],'post_EOS_ids':target[end+1:],'supervised_tokens':len(target),'context_sha256':ids_sha(prefix+target[:end])})
 budget={'prompt_tokens':3*sum(len(s['prompt_ids']) for s in sources)+3*sum(len(r['prompt_ids']) for r in refs),'forced_tokens':3*sum(s['max_k'] for s in sources)+3*sum(len(r['body_ids']) for r in refs),'body_token_scores':3*sum(len(r['body_ids']) for r in refs),'saved_endpoint_vectors':390,'reference_endpoint_vectors':36,'trajectories_started':108}
 for k,v in budget.items():assert v<=LIMIT[k],(k,v)
 assert budget['prompt_tokens']+budget['forced_tokens']<=298008
 prior_inputs=read(ROOT/'model_development/E3_D4_PREFIX_01_20261208/prepared_inputs.json')
 assert sources==prior_inputs['sources'] and refs==prior_inputs['reference'] and contexts==prior_inputs['context_aliases']
 assert budget==prior_inputs['expected_actual_budget']
 dump('prepared_inputs.json',{'prepared_at':now(),'base_model':cfg['model'],'models':models,'versions':versions,'python':sys.version,'template':template,'template_sha256':template_record['template_sha256'],'sources':sources,'reference':refs,'context_aliases':contexts,'expected_actual_budget':budget,'no_model_loaded':True})
 dump('execution_protocol.json',{'frozen_at':now(),'experiment_id':'E3-D4-PREFIX-02','revision_document_sha256':sha(RUN/'Revised_Criteria_KO.txt'),'prior_experiment':'E3-D4-PREFIX-01 remains stopped','same_cases_positions_and_A_B_C_rules':True,'authorization':'User explicitly authorized separate native reproduction vs FP32/FP64 probability criteria and one new-ID bounded diagnostic. Prior run remains stopped and immutable.','source_plan':str(REVIEW/'Next_Action_and_Experiment_Plan_KO.txt'),'source_plan_sha256':sha(REVIEW/'Next_Action_and_Experiment_Plan_KO.txt'),'proposed_manifest_sha256':sha(REVIEW/'proposed_D4_prefix_manifest.json'),'runner_sha256':sha(__file__),'cpu_auditor_sha256':sha(RUN/'audit_d4.py'),'prepared_inputs_sha256':sha(RUN/'prepared_inputs.json'),'preservation_manifest_sha256':sha(RUN/'preservation_before.json'),'limits':LIMIT,'expected_actual_budget':budget,'phase_order':'E2/E3 self142 first; only after all pass cross-model and reference. Exact scorer/context reuse; original sources replay once per scorer.','numerical_policy':{'same_raw_FP64_path_absolute':1e-6,'diagnostic_FP32_vs_FP64_NLL_absolute':1e-4,'diagnostic_probability_absolute':1e-5,'diagnostic_entropy_absolute':1e-4,'native_policy':'Exact native greedy self-replay142/142, finite logits, saved native vectors/argmax/ties. Native BF16 vs FP64 NLL difference is descriptive ONLY, never an equality gate.','comparison':'FP32 log-softmax of the raw logits compared with independent raw-FP64 target/joint-EOS NLL, target/EOS probabilities and entropy. Same-path CPU reconstruction threshold1e-6. Freeze before model load; no relaxation or retries.','native_dtype':'Original model dtype used for native normalization/argmax, as in preserved D3.','reference_body':'FP64 scalar target NLL plus native/FP32 scalar NLL; no full body vocabulary matrix stored.','prefix_processing':'Fresh per-source cache; original prompt prefill512 leaving last1; feed only saved or reference tokens one at a time.'},'resource_policy':'Same new-run upper bounds as D4-01. Prior run spent2196 processed tokens and1endpoint, recorded separately; no claim of pooled298008 cap. Conservative peak RSS<=16GiB per source and checkpoints; SIGALRM120min; disk<=2GiB. Resource snapshot on exceptions. Nonexistent pseudo filename lookup can fail ENOENT; genuine denied access stops. Native writes not completely observable.','model_attempts':1,'retries':0,'training':False,'generation':False,'Test1':False,'historical_selection_unchanged':True})
 preserve('preflight_preservation.json');event('prepared',budget=budget,limits=LIMIT,protected_files=len(PROTECTED),forward_calls=0)

def lse64(a):
 v=float(np.max(a));return v+math.log(float(np.exp(a-v).sum(dtype=np.float64)))
def scalars(v,target):
 native=v-mx.logsumexp(v,keepdims=True);a=v.astype(mx.float32);lp=a-mx.logsumexp(a,keepdims=True)
 mx.eval(native,a,lp)
 raw=np.asarray(a).copy();nat=np.asarray(native.astype(mx.float32)).copy();diag=np.asarray(lp).copy()
 assert np.isfinite(raw).all() and np.isfinite(nat).all() and np.isfinite(diag).all(),'nonfinite score vector'
 x=raw.astype(np.float64);logz=lse64(x);logp=x-logz
 vals={'target':int(target),'native_greedy':int(mx.argmax(native).item()),'raw_greedy':int(np.argmax(raw)),'native_top_ties':int(np.count_nonzero(nat==nat.max())),'raw_top_ties':int(np.count_nonzero(raw==raw.max())),'target_rank':int(np.count_nonzero(raw>raw[target]))+1,'raw_FP64_target_NLL':float(-logp[target]),'native_target_NLL':float(-nat[target]),'diagnostic_FP32_target_NLL':float(-diag[target]),'raw_FP64_joint_EOS_NLL':logz-lse64(x[EOS]),'native_joint_EOS_NLL':-lse64(nat[EOS].astype(np.float64)),'diagnostic_FP32_joint_EOS_NLL':-lse64(diag[EOS].astype(np.float64)),'raw_FP64_EOS_probability':float(np.exp(logp[EOS]).sum()),'raw_FP64_entropy':float(-np.sum(np.exp(logp)*logp)),'EOS_ranks':{str(t):int(np.count_nonzero(raw>raw[t]))+1 for t in EOS},'dtype':str(v.dtype),'vocab_size':int(raw.size)}
 vals['native_greedy_EOS']=vals['native_greedy'] in EOS;vals['matches_target']=vals['native_greedy']==target
 vals['cross_precision_errors']={q+'_'+what:abs(vals[q+'_'+what]-vals['raw_FP64_'+what]) for q in ['native','diagnostic_FP32'] for what in ['target_NLL','joint_EOS_NLL']}
 vals['max_cross_precision_NLL_error']=max(vals['cross_precision_errors'].values())
 vals['diagnostic_NLL_error']=max(vals['cross_precision_errors'][k] for k in ['diagnostic_FP32_target_NLL','diagnostic_FP32_joint_EOS_NLL'])
 diag64=diag.astype(np.float64)
 vals['raw_FP64_target_probability']=float(np.exp(logp[target]))
 vals['diagnostic_target_probability']=float(np.exp(diag64[target]))
 vals['diagnostic_EOS_probability']=float(np.exp(diag64[EOS]).sum())
 vals['diagnostic_entropy']=float(-np.sum(np.exp(diag64)*diag64))
 vals['probability_error']=max(abs(vals['diagnostic_target_probability']-vals['raw_FP64_target_probability']),abs(vals['diagnostic_EOS_probability']-vals['raw_FP64_EOS_probability']))
 vals['entropy_error']=abs(vals['diagnostic_entropy']-vals['raw_FP64_entropy'])
 vals['raw_target_logit']=float(x[target]);vals['raw_FP64_logsumexp']=logz
 vals['native_difference_is_descriptive']=True
 vals['numerical_pass']=vals['diagnostic_NLL_error']<=1e-4 and vals['probability_error']<=1e-5 and vals['entropy_error']<=1e-4
 return vals,raw,nat

def endpoint(v,target,label,context,kind,source,k,phase):
 key=(label,context)
 if key in SCORES:return SCORES[key]
 before=COUNT[kind+'_endpoint_vectors'];assert before<LIMIT[kind+'_endpoint_vectors']
 vals,raw,nat=scalars(v,target)
 filename=f'raw_logits/{kind}_{label}_{context}.npz'
 with (RUN/filename).open('xb') as f:np.savez_compressed(f,logits_fp32=raw,native_logprobs_fp32=nat)
 COUNT[kind+'_endpoint_vectors']+=1
 row={'kind':kind,'scorer':label,'case':source['case'],'split':source['split'],'source_id':source['id'],'k':k,'phase':phase,'context_sha256':context,**vals,'raw_file':filename,'raw_sha256':sha(RUN/filename)}
 append('endpoint_scores.jsonl',row);SCORES[key]=row
 if kind=='saved' and phase=='self':
  ck={'source_id':source['id'],'scorer':label,'case':source['case'],'k':k,'context_sha256':context,'target':target,'native_greedy':vals['native_greedy'],'passed':vals['matches_target']};append('self_checks.jsonl',ck);SELF.append(ck)
 if not vals['numerical_pass']:
  dump('numerical_stop.json',{'time':now(),'reason':'FP32_FP64_diagnostic_criterion_exceeded','score':row,'threshold':1e-4,'counters':COUNT});raise RuntimeError('Frozen FP32/FP64 diagnostic criterion failed; no retry or threshold relaxation')
 if phase=='self' and not vals['matches_target']:
  dump('self_replay_stop.json',row);raise RuntimeError('Native self-replay mismatch')
 limits();return row

def forward(model,cache,ids,which):
 assert ids
 assert not BLOCKED,('denied input access',BLOCKED)
 assert COUNT[which]+len(ids)<=LIMIT[which]
 COUNT[which]+=len(ids);COUNT['forward_calls']+=1
 logits=model(mx.array(ids,mx.int32)[None],cache=cache)
 mx.eval(logits,[c.state for c in cache]);assert bool(mx.all(mx.isfinite(logits)).item()),'nonfinite forward logits'
 return logits[:,-1,:]

def prefill(model,cache,prompt):
 pos=0
 while len(prompt)-pos>1:
  n=min(512,len(prompt)-pos-1);v=forward(model,cache,prompt[pos:pos+n],'prompt_tokens');pos+=n;del v;mx.clear_cache()
 return forward(model,cache,prompt[pos:],'prompt_tokens')

def replay(model,label,s,phase):
 limits();start=time.monotonic();COUNT['trajectories_started']+=1
 event('trajectory_started',kind='saved',scorer=label,source=s['id'],phase=phase,counters=dict(COUNT))
 prompt=s['prompt_ids'];saved=s['saved_ids'];positions={p['k_zero_based']:p for p in s['probes']};cache=make_prompt_cache(model,max_kv_size=None)
 with mx.stream(generation_stream):
  v=prefill(model,cache,prompt)
  for k in range(s['max_k']+1):
   if k in positions:
    p=positions[k];context=ids_sha(prompt+saved[:k]);assert context==p['context_ids_sha256_canonical_json'];old=(label,context) in SCORES
    row=endpoint(v[0],saved[k],label,context,'saved',s,k,phase)
    append('source_views.jsonl',{'source_id':s['id'],'case':s['case'],'split':s['split'],'source_model':s['source_model'],'scorer':label,'k':k,'label':p['label'],'context_sha256':context,'saved_target':saved[k],'native_greedy':row['native_greedy'],'matches_saved':row['native_greedy']==saved[k],'reused_context':old,'phase':phase})
   if k<s['max_k']:v=forward(model,cache,[saved[k]],'forced_tokens')
   if k%128==0:
    mx.clear_cache();limits()
    event('progress',scorer=label,source=s['id'],k=k,phase=phase,counters=dict(COUNT),resources=resource_snapshot())
 del v,cache;mx.clear_cache();COUNT['trajectories_completed']+=1
 event('trajectory_complete',kind='saved',scorer=label,source=s['id'],phase=phase,seconds=time.monotonic()-start,counters=dict(COUNT),resources=limits())

def reference(model,label,r):
 limits();start=time.monotonic();COUNT['trajectories_started']+=1;event('trajectory_started',kind='reference',scorer=label,source=r['id'],phase='reference',counters=dict(COUNT))
 cache=make_prompt_cache(model,max_kv_size=None);body=r['body_ids'];scores=[]
 with mx.stream(generation_stream):
  v=prefill(model,cache,r['prompt_ids'])
  for k,t in enumerate(body):
   vals,_,_=scalars(v[0],t);COUNT['body_token_scores']+=1
   # Preserve scalar NLLs; no extra endpoint or full-vocabulary body storage.
   rec={'scorer':label,'case':r['case'],'split':r['split'],'body_index':k,'target':t,**{q:vals[q] for q in ['raw_FP64_target_NLL','native_target_NLL','diagnostic_FP32_target_NLL','max_cross_precision_NLL_error','diagnostic_NLL_error','probability_error','entropy_error','raw_target_logit','raw_FP64_logsumexp','numerical_pass']}}
   append('reference_body_tokens.jsonl',rec);scores.append(rec)
   if not vals['numerical_pass']:
    dump('numerical_stop.json',{'time':now(),'reason':'reference_body_FP32_FP64_diagnostic_threshold_exceeded','score':rec,'threshold':1e-4,'counters':COUNT});raise RuntimeError('Reference numerical hard stop')
   v=forward(model,cache,[t],'forced_tokens')
   if k%128==0:
    mx.clear_cache();limits()
    event('progress',scorer=label,source=r['id'],k=k,phase='reference',counters=dict(COUNT),resources=resource_snapshot())
  context=ids_sha(r['prompt_ids']+body);assert context==r['context_sha256']
  end=endpoint(v[0],r['EOS_id'],label,context,'reference',r,len(body),'reference')
  append('reference_summary.jsonl',{'scorer':label,'case':r['case'],'split':r['split'],'body_tokens':len(body),'post_EOS_tokens_excluded':len(r['post_EOS_ids']),'body_NLL_sum_FP64':sum(v['raw_FP64_target_NLL'] for v in scores),'body_NLL_mean_FP64':sum(v['raw_FP64_target_NLL'] for v in scores)/len(scores),'terminal_context_sha256':context,'terminal_native_EOS':end['native_greedy_EOS'],'terminal_joint_EOS_NLL_FP64':end['raw_FP64_joint_EOS_NLL']})
 del v,cache;mx.clear_cache();COUNT['trajectories_completed']+=1;event('trajectory_complete',kind='reference',scorer=label,source=r['id'],seconds=time.monotonic()-start,counters=dict(COUNT),resources=limits())

def execute():
 global mx,np,make_prompt_cache,generation_stream,START
 assert not (RUN/'run_attempt.json').exists(),'Only one model attempt, no retries'
 protocol=read(RUN/'execution_protocol.json');inp=read(RUN/'prepared_inputs.json')
 for name,key in [('run_d4.py','runner_sha256'),('audit_d4.py','cpu_auditor_sha256'),('prepared_inputs.json','prepared_inputs_sha256'),('preservation_before.json','preservation_manifest_sha256')]:assert sha(RUN/name)==protocol[key],('frozen input changed',name)
 assert all(importlib.metadata.version(k)==v for k,v in inp['versions'].items()) and sys.version==inp['python']
 preserve('before_forward_preservation.json')
 START=time.monotonic();dump('run_attempt.json',{'started_at':now(),'pid':os.getpid(),'attempt':1,'retries':0,'hard_wall_seconds':7200,'protocol_sha256':sha(RUN/'execution_protocol.json')})
 def timeout(signum,frame):raise TimeoutError('120 minute hard wall')
 signal.signal(signal.SIGALRM,timeout);signal.alarm(7200)
 (RUN/'raw_logits').mkdir()
 import numpy as np
 import mlx.core as mx
 from mlx_lm import load
 from mlx_lm.models.cache import make_prompt_cache
 from mlx_lm.generate import generation_stream
 event('model_execution_started',expected=inp['expected_actual_budget'])
 for phase in ['self','cross']:
  if phase=='cross':
   assert len(SELF)==142 and all(x['passed'] for x in SELF)
   dump('self_replay_validation.json',{'passed':True,'checks':142,'time':now()});event('all_self_replays_passed',checks=142)
  for spec in inp['models']:
   label=spec['label']
   if phase=='self' and label=='Base':continue
   limits();np.random.seed(0);mx.random.seed(0);event('model_loading',phase=phase,scorer=label)
   COUNT['model_loads']+=1
   model,tok=load(inp['base_model'],adapter_path=spec['adapter_path'],tokenizer_config={'local_files_only':True,'trust_remote_code':False});model.eval();tok.chat_template=inp['template'];assert set(tok.eos_token_ids)==set(EOS)
   try:
    for s in inp['sources']:
     if (phase=='self' and s['source_model']==label) or (phase=='cross' and s['source_model']!=label):replay(model,label,s,phase)
    if phase=='cross':
     for r in inp['reference']:reference(model,label,r)
   finally:
    del model,tok;gc.collect();mx.clear_cache()
   event('model_complete',phase=phase,scorer=label,peak_MLX_bytes=mx.get_peak_memory(),resources=limits())
 for k,v in inp['expected_actual_budget'].items():assert COUNT[k]==v,(k,COUNT[k],v)
 assert COUNT['trajectories_completed']==108
 preserve('after_forward_preservation.json');signal.alarm(0)
 dump('forward_completion.json',{'time':now(),'status':'forward_complete_pending_CPU_audit','actual':COUNT,'resources':limits(),'self_replay':142,'model_attempts':1,'retries':0,'optimizer_updates':0,'new_generated_notes':0,'new_generated_tokens':0,'Test1_accessed':False})
 event('forward_complete',actual=COUNT)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args();assert a.prepare!=a.run
 try:
  if a.prepare:prepare()
  else:
   PROTECTED=read(RUN/'preservation_before.json');sys.addaudithook(audit);execute()
 except BaseException as exc:
  signal.alarm(0)
  name='failure_'+datetime.now().strftime('%H%M%S')+'.json'
  dump(name,{'time':now(),'stage':'prepare' if a.prepare else 'model_execution','error':repr(exc),'traceback':traceback.format_exc(),'actual':COUNT,'blocked':BLOCKED,'pseudo_lookups':PSEUDO_LOOKUPS,'resources':resource_snapshot(),'no_retry':True,'optimizer_updates':0,'new_generated_notes':0,'new_generated_tokens':0,'Test1_accessed':False,'elapsed_seconds':time.monotonic()-START if START else 0})
  try:
   if PROTECTED:preserve('failure_preservation_'+datetime.now().strftime('%H%M%S')+'.json')
  except BaseException:pass
  event('hard_stop',error=repr(exc),actual=COUNT,retry=False)
  raise
