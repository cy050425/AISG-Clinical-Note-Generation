"""D3-C: immutable saved-token trajectories; no sampling, training, or old-run imports."""
import os, sys, json, hashlib, math, time, gc, argparse, traceback, importlib.metadata, csv, re
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
ROOT = RUN.parent
D3B = ROOT / 'D3B_generation_stability_20261121_013338'
EOS = [151643,151645]
LABELS = ['Base','E2-134','E2-201']
GROUPS = {'residual_failure':['D2N021','D2N082','D2N086'], 'recovered':['D2N073','D2N075','D2N077','D2N080'], 'control':['D2N004','D2N068']}
CASE_IDS = sum(GROUPS.values(),[])
EXPECTED_VERSIONS = {'mlx':'0.32.4','mlx-lm':'0.32.2','transformers':'5.22.2','tokenizers':'0.23.3','numpy':'2.1.3','safetensors':'0.8.0'}
EXPECTED_ADAPTERS = {'Base':None,'E2-134':'15eeac48b6f922c762e4a7bd3f8e2b31c4377bbae0000940ffff7875642c700c','E2-201':'7430ffc0596ba6641681921ac8a8ff196199e3352311e7b3d6328804c9d94408'}
TEMPLATE_SHA = '64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326'
BASE_MODEL = 'artifacts/models/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(RUN/'runtime_tmp'),XDG_CACHE_HOME=str(RUN/'runtime_cache'),MPLCONFIGDIR=str(RUN/'runtime_cache'))
OPENED=set(); BLOCKED=[]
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

def periodic_suffix(ids):
 # Exact original criterion, independently recomputed from saved IDs.
 n=len(ids)
 for p in range(1,min(1024,n//4)+1):
  s=n-p
  while s>0 and ids[s-1]==ids[s-1+p]:s-=1
  if n-s>=max(256,4*p):return {'period_tokens':p,'start_zero_based':s,'suffix_tokens':n-s,'fraction':(n-s)/n}
 return None

def prepare():
 assert not (RUN/'execution_protocol.json').exists(), 'No re-prepare after freezing'
 versions={k:importlib.metadata.version(k) for k in EXPECTED_VERSIONS}
 assert versions==EXPECTED_VERSIONS, versions
 historical=read(RUN/'historical_hash_check.json');assert historical['pass']
 assert all(sha(p)==v['sha256'] for p,v in PROTECTED.items())
 prior=read(D3B/'inputs_manifest.json');results=read(D3B/'all_model_results.json')
 selection=read(ROOT/'E2_template_fix_20261115_preflight/evaluation/selection.json')
 assert selection['selected']['step']==134 and selection['selected']['adapter_sha256']==EXPECTED_ADAPTERS['E2-134']
 assert prior['base_model']==BASE_MODEL and prior['versions']==versions
 assert hashlib.sha256(prior['template'].encode()).hexdigest()==TEMPLATE_SHA
 models=[]
 for label,arm,step in [('Base','Base',0),('E2-134','E2',134),('E2-201','E2',201)]:
  ss=[x for x in selection['scores'] if x['arm']==arm and x['step']==step];assert len(ss)==1
  a=ss[0]['adapter_path'];assert ss[0]['adapter_sha256']==EXPECTED_ADAPTERS[label]
  if a:assert sha(Path(a)/'adapters.safetensors')==EXPECTED_ADAPTERS[label]
  models.append({'label':label,'adapter_path':a,'adapter_sha256':EXPECTED_ADAPTERS[label]})
 common={x['encounter_id']:x for x in prior['cases'] if x['encounter_id'] in CASE_IDS}; assert len(common)==9
 sources=[];redflags=[]
 for label in LABELS:
  for cid in CASE_IDS:
   rs=[x for x in results if x['model']==label and x['encounter_id']==cid];assert len(rs)==1
   r=rs[0];d=Path(r['source_directory']);assert d.name.endswith('_4096') and r['budget']==4096
   assert d.is_relative_to(D3B/'generation') if label!='E2-134' else d.is_relative_to(ROOT/'E2_template_fix_20261115_preflight/generation')
   files={n:{'path':str(d/n),'sha256':sha(d/n),'bytes':(d/n).stat().st_size} for n in ['request.json','tokens.jsonl','raw_output.txt','result.json']}
   for n,key in [('request.json','request_sha256'),('tokens.jsonl','tokens_sha256'),('raw_output.txt','raw_sha256')]:assert files[n]['sha256']==r[key]
   req=read(d/'request.json');res=read(d/'result.json');c=req['case'];cc=common[cid]
   # Preserve nullable historical metadata. Canonical identity comes from existing D3-B mapping.
   mapped=[x for x in prior['cases'] if x['split']==c['split'] and x['jsonl_row_index_zero_based']==c['jsonl_row_index_zero_based']]
   assert len(mapped)==1 and mapped[0]['encounter_id']==cid
   assert c.get('encounter_id') in (None,cid) and res.get('encounter_id') in (None,cid)
   assert r['split']==c['split']==cc['split']==res['split']
   assert r['jsonl_row_index_zero_based']==c['jsonl_row_index_zero_based']==cc['jsonl_row_index_zero_based']==res['jsonl_row_index_zero_based']
   assert c['input_ids']==cc['input_ids'] and c['prompt']==cc['prompt']
   assert hashlib.sha256(c['prompt'].encode()).hexdigest()==c['prompt_sha256']==cc['prompt_sha256']==r['prompt_sha256']
   prompt=c['input_ids'];assert ids_sha(prompt)==r['input_ids_sha256']==cc['input_ids_sha256']
   assert req['budget']==4096 and req.get('attempt_number',1)==1 and req['settings']==prior['generation_settings']
   assert req['adapter_sha256']==EXPECTED_ADAPTERS[label]
   assert req.get('base_model',BASE_MODEL)==BASE_MODEL
   tokenrows=[json.loads(x) for x in (d/'tokens.jsonl').read_text().splitlines()];saved=[x['id'] for x in tokenrows]
   assert all(isinstance(t,int) and 0<=t<151936 for t in prompt+saved)
   assert len(saved)==r['output_tokens']==res['output_tokens'] and len(saved)<=4096
   assert tokenrows[-1]['finish_reason']==r['finish_reason']==res['finish_reason']
   assert all(x['finish_reason'] is None for x in tokenrows[:-1])
   assert saved[-1]==r['terminal_token_id']==res['terminal_token_id']
   eos=saved[-1] in EOS; assert eos==r['EOS']==res['EOS']
   assert not any(t in EOS for t in saved[:-1])
   L=len(saved)-int(eos); assert L>=4
   period=periodic_suffix(saved[:L]);assert period==r['periodic_suffix'],(label,cid,period,r['periodic_suffix'])
   if eos:
    assert r['finish_reason']=='stop'
    candidates=[(0,'start'),(L//4,'quarter'),(L//2,'half'),(3*L//4,'three_quarters'),(L-2,'penultimate_content'),(L-1,'last_content'),(L,'terminal_EOS')]
   else:
    assert len(saved)==4096 and r['finish_reason']=='length' and period is not None
    s=period['start_zero_based'];p=period['period_tokens']
    candidates=[(s-32,'pre_suffix_minus32'),(s-1,'pre_suffix_minus1'),(s,'suffix_start'),(s+p//4,'cycle_quarter'),(s+p//2,'cycle_half'),(s+3*p//4,'cycle_three_quarters'),(s+p,'next_cycle_start')]
   positions={}
   for k,kind in candidates:
    if 0<=k<len(saved):positions.setdefault(k,[]).append(kind)
   probes=[]
   for k,kinds in sorted(positions.items()):
    ctx=prompt+saved[:k]; assert len(ctx)<=16384
    probes.append({'k':k,'position_types':kinds,'context_length':len(ctx),'context_sha256':ids_sha(ctx),'saved_target_id':saved[k],'cycle_phase':((k-period['start_zero_based'])%period['period_tokens'] if period and k>=period['start_zero_based'] else None),'repeat_candidate_id':saved[k] if period and k>=period['start_zero_based'] else None})
   assert 1<=len(probes)<=7
   raw=(d/'raw_output.txt').read_text();content=saved[:L]
   rep4=1-len(set(tuple(content[i:i+4]) for i in range(L-3)))/(L-3); assert abs(rep4-r['rep4'])<1e-12
   lines=[x.strip() for x in raw.splitlines() if x.strip()]
   redflags.append({'source_model':label,'case_id':cid,'split':c['split'],'finish_reason':r['finish_reason'],'returned_tokens':len(saved),'content_tokens':L,'characters':len(raw),'rep4':rep4,'exact_duplicate_nonempty_lines':len(lines)-len(set(lines)),'unexpected_tags':{t:raw.count(t) for t in ['<think>','</think>','<tool_call>','</tool_call>']},'ends_with_sentence_punctuation':raw.rstrip().endswith(('.', '!', '?')),'tail_excerpt':raw[-200:],'interpretation':'Technical surface flags only; heading/punctuation is not clinical completeness.'})
   sources.append({'source_id':label+'__'+cid,'source_model':label,'case_id':cid,'split':c['split'],'case_group':next(g for g,cs in GROUPS.items() if cid in cs),'source_directory':str(d),'historical_request_case_id':c.get('encounter_id'),'historical_result_case_id':res.get('encounter_id'),'canonical_case_id_source':'preserved D3B split/row mapping, exact prompt bytes and token IDs checked','source_files':files,'source_finish':r['finish_reason'],'prompt_ids':prompt,'prompt_ids_sha256':ids_sha(prompt),'saved_ids':saved,'saved_ids_sha256':ids_sha(saved),'content_tokens':L,'periodic_suffix':period,'probes':probes,'max_k':max(positions),'forced_output_steps_per_model':max(positions),'prompt_tokens_per_model':len(prompt),'prefill_chunk_tokens_per_model':len(prompt)-1})
 assert len(sources)==27
 budget={'source_trajectories':len(sources),'scoring_models':3,'trajectory_model_combinations':len(sources)*3,'unique_source_probes':sum(len(s['probes']) for s in sources),'probe_model_scores':3*sum(len(s['probes']) for s in sources),'self_replay_scores':sum(len(s['probes']) for s in sources),'cross_model_scores':2*sum(len(s['probes']) for s in sources),'forced_output_token_steps':3*sum(s['max_k'] for s in sources),'prompt_tokens':3*sum(len(s['prompt_ids']) for s in sources),'prefill_chunk_tokens':3*sum(len(s['prompt_ids'])-1 for s in sources),'final_prompt_steps':81,'max_context_length':max(p['context_length'] for s in sources for p in s['probes']),'hard_caps':{'source_trajectories':27,'trajectory_model_combinations':81,'probes_per_source':7,'probe_model_scores':567,'forced_output_token_steps':100000,'context_length':16384},'reduction_applied':False,'accounting':'Each source/model walks once to max(k); forced output inputs=max(k), last prompt forward counted separately. Self scores reused, no rescore.'}
 assert budget['forced_output_token_steps']<=100000 and budget['probe_model_scores']<=567 and budget['max_context_length']<=16384
 provenance={'versions':versions,'base_model':BASE_MODEL,'models':models,'template_sha256':TEMPLATE_SHA,'model_and_package_files':{p:v for p,v in PROTECTED.items() if '/.cache/huggingface/' in p or '/site-packages/' in p or ('/evaluation/step_0000' in p and any(m['adapter_path'] and p.startswith(m['adapter_path']+'/') for m in models))},'source_file_count':108,'historical_selection':'E2-134','submission_primary':'E0'}
 inp={'created_at':now(),'models':models,'base_model':BASE_MODEL,'versions':versions,'template':prior['template'],'template_sha256':TEMPLATE_SHA,'EOS_ids':EOS,'source_generation_settings':prior['generation_settings'],'sources':sources,'budget':budget}
 dump('source_probe_manifest.json',inp);dump('source_technical_flags.json',redflags);dump('model_version_manifest.json',provenance)
 dump('execution_protocol.json',{'created_at':now(),'stage':'D3-C only','runner_sha256':sha(__file__),'input_manifest_sha256':sha(RUN/'source_probe_manifest.json'),'model_manifest_sha256':sha(RUN/'model_version_manifest.json'),'protected_manifest_sha256':sha(RUN/'preservation_before.json'),'handoff_sha256':sha(ROOT/'handoff_D3C_20261122/HANDOFF_AND_NEXT_PROMPT_KO.txt'),'budget':budget,'order':'All 27 source=self model replays pass before any cross-model scoring. Reuse their 189 scores. No retries.','numerical_path':'fresh cache; prompt prefill512 leaving final1 on generation_stream; force saved tokens one by one; native normalization argmax reproduction; FP32 diagnostic log-softmax','raw_evidence':'Each probe stores full raw logits and native normalized logprobs converted losslessly to FP32 in NPZ for independent CPU recomputation without model forward.','finite_checks':'All prefill logits, every forced-step logits, every probe native normalized logprob and FP32 probabilities','hard_stop':['self native replay mismatch','hash/version/source/prompt mismatch','nonfinite','context or budget excess','runtime or forbidden access'],'new_generation':False,'training':False,'Test1':False,'retries':0,'automatic_followup':False,'historical_selection':'E2-134','submission_primary':'E0','limitations':['sparse positions do not identify earliest causal divergence or full-cycle escape probability','source success proportional positions and failed suffix phases have distinct meanings','outcome-selected development cases; train and valid kept separate','technical flags are not clinical scores'],'write_policy':'New D3-C only; Python audit hook + offline + pyc disabled; original protected hashes before/after. Native library writes not completely observable by Python audit.'})
 preservation('preflight_preservation.json');event('preflight_passed',budget=budget,protected_files=len(PROTECTED))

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
    assert COUNTERS['probe_scores']<=567
    if phase=='self_replay':
     append('self_replay_checks.jsonl',{'source_id':s['source_id'],'k':k,'saved_id':saved[k],'native_greedy_id':scores['native_greedy_id'],'passed':scores['matches_saved_native'],'context_sha256':p['context_sha256']})
     if not scores['matches_saved_native']:dump('self_replay_mismatch.json',row);raise RuntimeError('Native self replay mismatch; no cross-model interpretation')
   if k<maxk:
    assert COUNTERS['forced_output_token_steps']<FROZEN_BUDGET['forced_output_token_steps']<=100000
    logits=model(mx.array([[saved[k]]],mx.int32),cache=cache)[:,-1,:];mx.eval(logits,[c.state for c in cache]);COUNTERS['forced_output_token_steps']+=1;local_forced+=1
    if k%256==0:mx.clear_cache()
  assert local_forced==maxk
 del logits,cache;mx.clear_cache();COUNTERS['trajectory_model_combinations']+=1
 event('trajectory_completed',phase=phase,scoring_model=label,source_id=s['source_id'],probes=len(probes),forced_output_steps=local_forced,prompt_tokens=len(prompt),seconds=round(time.monotonic()-start,3),cumulative=dict(COUNTERS))

def execute():
 global mx,np,make_prompt_cache,generation_stream,FROZEN_BUDGET
 protocol=read(RUN/'execution_protocol.json');inp=read(RUN/'source_probe_manifest.json')
 assert sha(__file__)==protocol['runner_sha256'] and sha(RUN/'source_probe_manifest.json')==protocol['input_manifest_sha256'] and sha(RUN/'model_version_manifest.json')==protocol['model_manifest_sha256'] and sha(RUN/'preservation_before.json')==protocol['protected_manifest_sha256']
 assert all(importlib.metadata.version(k)==v for k,v in EXPECTED_VERSIONS.items())
 assert all(sha(p)==v['sha256'] for p,v in PROTECTED.items())
 for s in inp['sources']:
  for f in s['source_files'].values():assert sha(f['path'])==f['sha256']
 FROZEN_BUDGET=inp['budget'];assert FROZEN_BUDGET==protocol['budget']
 for n in ['probe_scores.jsonl','self_replay_checks.jsonl']:(RUN/n).touch(exist_ok=False)
 (RUN/'raw_logits').mkdir(exist_ok=False)
 import numpy as np
 import mlx.core as mx
 from mlx_lm import load
 from mlx_lm.models.cache import make_prompt_cache
 from mlx_lm.generate import generation_stream
 event('execution_started',budget=FROZEN_BUDGET)
 for phase in ['self_replay','cross_model']:
  if phase=='cross_model':
   checks=[json.loads(x) for x in (RUN/'self_replay_checks.jsonl').read_text().splitlines()]
   assert len(checks)==FROZEN_BUDGET['self_replay_scores'] and all(x['passed'] for x in checks)
   dump('self_replay_validation.json',{'timestamp':now(),'passed':True,'checks':len(checks),'sources':27,'reused_no_rescoring':True});event('all_self_replays_passed',checks=len(checks))
  for spec in inp['models']:
   label=spec['label'];np.random.seed(0);mx.random.seed(0);event('model_loading',phase=phase,model=label)
   if spec['adapter_path']:assert sha(Path(spec['adapter_path'])/'adapters.safetensors')==spec['adapter_sha256']
   model,tok=load(inp['base_model'],adapter_path=spec['adapter_path'],tokenizer_config={'local_files_only':True,'trust_remote_code':False});tok.chat_template=inp['template'];model.eval()
   assert set(tok.eos_token_ids)==set(EOS) and hashlib.sha256(tok.chat_template.encode()).hexdigest()==TEMPLATE_SHA
   for s in inp['sources']:
    if (s['source_model']==label)==(phase=='self_replay'):replay(model,tok,label,s,phase)
   event('model_completed',phase=phase,model=label,peak_memory_GB=mx.get_peak_memory()/1e9)
   del model,tok;gc.collect();mx.clear_cache()
 for k in COUNTERS:
  expected=FROZEN_BUDGET['probe_model_scores' if k=='probe_scores' else k]
  assert COUNTERS[k]==expected,(k,COUNTERS[k],expected)
 rows=[json.loads(x) for x in (RUN/'probe_scores.jsonl').read_text().splitlines()];assert len({(r['source_id'],r['k'],r['scoring_model']) for r in rows})==567
 preservation('execution_preservation.json')
 dump('completion.json',{'timestamp':now(),'status':'forward_complete_pending_independent_review','actual':COUNTERS,'self_replay_matches':189,'new_notes':0,'training_updates':0,'retries':0,'Test1_opened':False,'additional_experiments_started':False,'historical_E2_selection':'E2-134','submission_primary':'E0'})
 event('forward_scoring_completed',actual=COUNTERS)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args();assert args.prepare != args.run
 PROTECTED=read(RUN/'preservation_before.json');sys.addaudithook(audit)
 try:
  for p in [RUN/'runtime_tmp',RUN/'runtime_cache']:p.mkdir(exist_ok=True)
  if args.prepare:prepare()
  else:execute()
 except BaseException as exc:
  dump('failure_'+datetime.now().strftime('%H%M%S')+'.json',{'timestamp':now(),'error':repr(exc),'traceback':traceback.format_exc(),'actual':COUNTERS,'blocked_accesses':BLOCKED,'no_retry':True})
  try:preservation('failure_preservation_'+datetime.now().strftime('%H%M%S')+'.json')
  except BaseException:pass
  raise
