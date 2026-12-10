from common_e1 import *
import inspect,ast,copy,difflib
import mlx.core as mx
mx.set_default_device(mx.cpu)
from mlx_lm.utils import load_config,load_tokenizer
from mlx_lm.tuner.datasets import CompletionsDataset,CacheDataset
from mlx_lm.tuner.trainer import default_loss,iterate_batches
from corrected_loss import corrected_loss
import numpy as np
c=protocol();old=json.loads((P/'input_manifest.json').read_text());ec=json.loads((E0/'effective_config.json').read_text())
# Record every E0 protocol artifact without entering any Test1 directory. Data/weights/code protected.
protected={}
for p in P.rglob('*'):
 if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
for p,v in old['files'].items():assert sha(p)==v['sha256'];protected[p]=v['sha256']
site=Path(__import__('importlib').util.find_spec('mlx_lm').origin).parent
for rel in ['tuner/trainer.py','tuner/datasets.py','tuner/lora.py','tuner/utils.py','lora.py','utils.py','sample_utils.py']:
 p=site/rel;protected[str(p)]=sha(p)
for p in [H/'corrected_loss.py',H/'common_e1.py']:protected[str(p)]=sha(p)
lg=(H.parent/'Model_Development_Log.jsonl').read_bytes()
dump(H/'input_manifest.json',{'created_at':now(),'protected_files':protected,'versions':old['versions'],'base_revision':c['revision'],'E0_fixed_step':134,'E0_fixed_adapter':str(E0_ADAPTER),'E0_sha256':sha(E0_ADAPTER/'adapters.safetensors'),'old_log_bytes':len(lg),'old_log_sha256':hashlib.sha256(lg).hexdigest(),'test1_accessed':False})
# AST comparison proves the loss body differs by exactly the final comparator only.
a=ast.parse(inspect.getsource(default_loss));b=ast.parse(inspect.getsource(corrected_loss));a.body[0].name=b.body[0].name
changes=0
for node in ast.walk(a):
 if isinstance(node,ast.Compare) and isinstance(node.ops[0],ast.LtE):node.ops[0]=ast.Lt();changes+=1
assert changes==1 and ast.dump(a)==ast.dump(b)
(H/'loss_only.diff').write_text(''.join(difflib.unified_diff(inspect.getsource(default_loss).splitlines(True),inspect.getsource(corrected_loss).splitlines(True),fromfile='installed_default_loss.py',tofile='E1_corrected_loss.py')))
tok=load_tokenizer(Path(c['model_path']),{'local_files_only':True},eos_token_ids=load_config(Path(c['model_path']))['eos_token_id'])
summary=[];probes=[];seqs={};cache_checks=[]
for split,n in [('train',67),('valid',20)]:
 rows=[json.loads(l) for l in (Path(c['data_directory'])/(split+'.jsonl')).read_text().splitlines()]
 with (Path('data/local/aci-bench/data')/(split+'.csv')).open(newline='') as f:source=list(csv.DictReader(f))
 assert len(rows)==len(source)==n
 ds=CompletionsDataset(rows,tok,'prompt','completion',True);cache=CacheDataset(ds);seqs[split]=cache
 candidates=[]
 for i,(r,s) in enumerate(zip(rows,source)):
  assert r['prompt']==c['user_instruction']+s['dialogue'] and r['completion']==s['note']
  ids,offset=cache[i];assert 0<offset<len(ids)<=6144
  prefix=tok.apply_chat_template([{'role':'user','content':r['prompt']}],add_generation_prompt=True,return_dict=False);assert prefix==ids[:offset]
  batch,bounds=next(iterate_batches([(ids,offset)],1,6144,seed=0));L=len(ids);width=batch.shape[1]
  steps=mx.arange(1,width);before=(steps>=offset)&(steps<=L);after=(steps>=offset)&(steps<L);mx.eval(before,after)
  bef=before.tolist();aft=after.tolist();EOS=[j for j in range(offset,L) if ids[j] in tok.eos_token_ids]
  assert all(aft[j-1] for j in range(offset,L)) and all(not aft[j-1] for j in range(1,offset))
  assert all(not aft[j-1] for j in range(L,width)) and all(aft[j-1] for j in EOS) and EOS
  summary.append({'split':split,'encounter_id':s['encounter_id'],'length':L,'prompt_offset':offset,'supervised_before':sum(bef),'supervised_after':sum(aft),'padding_before':sum(bef[L-1:]),'padding_after':sum(aft[L-1:]),'assistant_first_included':aft[offset-1],'EOS_included':True,'prompt_excluded':True,'prefix_equal':True})
  candidates.append({'split':split,'encounter_id':s['encounter_id'],'dataset':s['dataset'],'input_tokens':len(prefix),'prompt':r['prompt'],'input_ids':prefix,'dialogue_sha256':hashlib.sha256(s['dialogue'].encode()).hexdigest(),'reference_included':False})
  cache_checks.append({'split':split,'index':i,'itemlen':cache.itemlen(i),'actual_length':L})
 for group in sorted({x['dataset'] for x in candidates}):probes.append(sorted([x for x in candidates if x['dataset']==group],key=lambda x:(-x['input_tokens'],x['encounter_id']))[0])
assert len(probes)==6
csvout(H/'mask_comparison_all87.csv',summary);dump(H/'stability_inputs.json',probes)
# Same unchanged batching order and RNG consumption; no model work involved.
def schedule():
 np.random.seed(0);orders=[]
 for step,(batch,bounds) in zip(range(1,202),iterate_batches(seqs['train'],1,6144,loop=True)):
  L=int(bounds[0,1].item());token_ids=batch[0,:L].tolist();orders.append(hashlib.sha256(json.dumps(token_ids).encode()).hexdigest())
  if step==1 or step%67==0 or step==201:list(iterate_batches(seqs['valid'],1,6144))
 return orders
s0=schedule();s1=schedule();assert s0==s1 and all(r['itemlen']==2 for r in cache_checks)
dump(H/'batch_order_preservation.json',{'cache_itemlen_unchanged':True,'all87_itemlen_is_2':True,'simulated_order_equal':True,'schedule_sha256':hashlib.sha256(json.dumps(s0).encode()).hexdigest(),'ordered_sample_hashes':s0,'note':'Same installed batching, RNG consumption and seed; no claim of historical per-step order logs, which were not saved.'})
# Installed vs corrected functions, true unequal-length labels. No optimizer/model updates.
batch=mx.array([[1,2,3,4,5,0,0],[1,2,3,4,5,6,7]]);lengths=mx.array([[2,5],[2,7]]);z=mx.zeros((2,6,8))
loss_before,n_before=default_loss(lambda x:z,batch,lengths);loss_after,n_after=corrected_loss(lambda x:z,batch,lengths)
grad=mx.grad(lambda zz:corrected_loss(lambda x:zz,batch,lengths)[0])(z);assert bool(mx.all(grad[0,4]==0).item()) and bool(mx.all(grad[:,0]==0).item())
# Boundary at exact max sequence length; no padding may remain.
short=[([1,2,3,4,5],2),([1,2,3,4,5,6,7],2)]
for bb,ll in iterate_batches(short,2,7,seed=0):
 st=mx.arange(1,bb.shape[1]);mask=(st>=ll[:,0:1])&(st<ll[:,1:]);assert mask.sum().item()==8
config={**ec,'adapter_path':str(H/'adapters'),'config':str(H/'effective_config.json')}
for k in ec:
 if k not in ['adapter_path','config']:assert config[k]==ec[k]
assert config['resume_adapter_file'] is None and config['lora_parameters']=={'rank':8,'dropout':0.0,'scale':20.0}
dump(H/'effective_config.json',config)
plan={'experiment_id':'E1_padding_mask_fix','created_at':now(),'intervention':'steps <= length becomes steps < length only','training_config':config,'loss_source_sha256':sha(H/'corrected_loss.py'),'protocol_sha256':sha(P/'generation_protocol.json'),'chat_template_unchanged':True,'cache_itemlen_unchanged':True,'checkpoints':[67,134,201],'evaluation':{'loss':'corrected_loss for Base, fixed E0-134 and all E1 checkpoints','validation_cases':20,'val_batches':-1,'batch_size':1,'max_seq_length':6144,'selection':'E1 minimum corrected full Validation loss; earliest within0.0001','E0_reselection':False},'stability_selection':'For each split train/valid and each dataset group, greatest prompt token count, ties encounter_id. Fixed before outputs.','stability_cases':[{k:x[k] for k in ['split','encounter_id','dataset','input_tokens']} for x in probes],'stability_arms':['E0_fixed134','E1_selected'],'stability_protocol':'byte-identical v2; if either length, preserve and retry BOTH E0/E1 at8192; halt if still incomplete; record partial outcomes, no configuration changes','base_stability_generation':False,'test1_accessed':False}
dump(H/'experiment_plan.json',plan)
dump(H/'preflight_results.json',{'completed_at':now(),'mask_math_only_one_AST_change':True,'cases':87,'before_padding_error_cases':sum(r['padding_before']>0 for r in summary),'after_padding_error_cases':sum(r['padding_after']>0 for r in summary),'all_prompt_excluded':True,'all_assistant_first_EOS_included':True,'synthetic_before_supervised':n_before.item(),'synthetic_after_supervised':n_after.item(),'corrected_padding_gradient_zero':True,'mixed_length_boundary_passed':True,'fixed_generation_cases':plan['stability_cases'],'training_started':False})
log('E1_preflight_and_plan_frozen',padding_errors_before=87,padding_errors_after=0,loss_sha256=sha(H/'corrected_loss.py'),stability_cases=plan['stability_cases'],E0_fixed134=True,test1_accessed=False)
