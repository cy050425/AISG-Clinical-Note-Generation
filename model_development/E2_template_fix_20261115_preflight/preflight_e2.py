"""Validation only: no Qwen optimizer updates or generated notes."""
from common_e2 import *
import ast,csv,copy,math,gc,inspect,time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.trainer import iterate_batches,default_loss,grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from corrected_loss import corrected_loss
from train_e2 import checked_batches,training_bridge
from evaluate_e2 import choose

def run():
 out=H/'preflight';out.mkdir();sources=verify_sources();event('preflight_started',main_training_authorized=False)
 assert not (H/'adapters').exists()
 # The loss implementation is byte-identical to E1 and one comparator differs from the installed loss.
 aa=ast.parse(inspect.getsource(default_loss));bb=ast.parse(inspect.getsource(corrected_loss));aa.body[0].name=bb.body[0].name;count=0
 for node in ast.walk(aa):
  if isinstance(node,ast.Compare) and isinstance(node.ops[0],ast.LtE):node.ops[0]=ast.Lt();count+=1
 assert count==1 and ast.dump(aa)==ast.dump(bb)
 tok=tokenizer();oldtok=tokenizer(False);sets=datasets(tok);oldsets=datasets(oldtok);rows=[];caches={s:CacheDataset(ds) for s,ds in sets.items()};oldcaches={s:CacheDataset(ds) for s,ds in oldsets.items()}
 for split,n in [('train',67),('valid',20)]:
  with (Path('data/local/aci-bench/data')/(split+'.csv')).open() as f:original=list(csv.DictReader(f))
  assert len(original)==n
  instruction=read(R/'protocol_v2_20261112/generation_protocol.json')['user_instruction']
  for i in range(n):
   d=sets[split][i];assert d['prompt']==instruction+original[i]['dialogue'] and d['completion']==original[i]['note']
   ids,k=caches[split][i];oldids,oldk=oldcaches[split][i];assert 0<k<len(ids)<=6144 and caches[split].itemlen(i)==2
   messages=[{'role':'user','content':d['prompt']}];prefix=tok.apply_chat_template(messages,add_generation_prompt=True,return_dict=False)
   assert prefix==oldtok.apply_chat_template(messages,add_generation_prompt=True,return_dict=False)==ids[:k]
   messages += [{'role':'assistant','content':d['completion']}]
   rawold=oldtok.apply_chat_template(messages,tokenize=False);rawnew=tok.apply_chat_template(messages,tokenize=False)
   assert rawold.replace('<|im_start|>assistant\n<think>\n\n</think>\n\n','<|im_start|>assistant\n',1)==rawnew
   assert len(oldids)-len(ids)==4
   batch,bounds=next(iterate_batches([(ids,k)],1,6144,seed=0));L=len(ids);width=batch.shape[1];positions=np.arange(1,width);mask=(positions>=k)&(positions<L)
   assert not mask[:k-1].any() and mask[k-1:L-1].all() and not mask[L-1:].any()
   eos=[j for j in range(k,L) if ids[j] in tok.eos_token_ids];assert eos and all(mask[j-1] for j in eos)
   rows.append({'split':split,'row':i,'encounter_id':original[i]['encounter_id'],'length':L,'offset':k,'supervised':L-k,'padded_width':width,'padding_supervised':0,'first_assistant_included':bool(mask[k-1]),'EOS_included':True,'prompt_excluded':True,'inference_equal':True})
 with (out/'all87_mask_template.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 assert sum(x['supervised'] for x in rows if x['split']=='valid')==12419
 # Simulate exact installed batch/RNG consumption, including online validation.
 def schedule(cs):
  table={tuple(cs['train'][i][0]):i for i in range(67)};np.random.seed(0);order=[];hashes=[]
  for step,(batch,bounds) in zip(range(1,202),iterate_batches(cs['train'],1,6144,loop=True)):
   ids=batch[0,:int(bounds[0,1].item())].tolist();order.append(table[tuple(ids)]);hashes.append(hashlib.sha256(json.dumps(ids).encode()).hexdigest())
   if step==1 or step%67==0 or step==201:list(iterate_batches(cs['valid'],1,6144))
  return order,hashes
 oldorder,oldhash=schedule(oldcaches);neworder,_=schedule(caches)
 recorded=read(R/'E1_padding_mask_fix_20261112_121033_287574/batch_order_preservation.json')
 assert oldhash==recorded['ordered_sample_hashes'] and oldorder==neworder
 dump(H/'expected_training_order.json',{'row_indices':neworder,'same_as_E1_simulated_order':True,'historical_actual_step_log_available':False})
 # True gradients of the identical loss with synthetic logits; no optimizer.
 synthetic=[]
 for label,lengths,offsets,limit in [('mixed',[5,7],[2,3],6144),('31_32_33',[31,32,33],[4,5,6],6144),('exact_max',[6143,6144],[2,3],6144),('minimal',[2,3],[1,2],6144)]:
  seq=[]
  for length,offset in zip(lengths,offsets):
   ids=[1+(j%12) for j in range(length)];ids[-1]=15;seq.append((ids,offset))
  batch,bounds=next(iterate_batches(seq,len(seq),limit,seed=0));z=mx.zeros((len(seq),batch.shape[1]-1,16));loss,nt=corrected_loss(lambda x:z,batch,bounds)
  grad=mx.grad(lambda logits:corrected_loss(lambda x:logits,batch,bounds)[0])(z);mx.eval(loss,nt,grad)
  mask=(np.arange(1,batch.shape[1])[None,:]>=np.array(bounds[:,0:1])) & (np.arange(1,batch.shape[1])[None,:]<np.array(bounds[:,1:]))
  gn=np.array(mx.sum(mx.abs(grad),axis=-1));assert (gn[~mask]==0).all() and (gn[mask]>0).all()
  expected=sum(L-k for L,k in zip(lengths,offsets));assert nt.item()==expected and math.isclose(loss.item(),math.log(16),rel_tol=1e-5)
  for i in range(len(seq)):
   k,L=[int(x) for x in bounds[i].tolist()];assert gn[i,k-1]>0 and gn[i,L-2]>0
  synthetic.append({'case':label,'supervised_tokens':expected,'prompt_and_pad_gradient_max':float(gn[~mask].max()) if (~mask).any() else 0.,'first_assistant_and_EOS_nonzero':True,'loss':float(loss.item())})
 # Negative control reproduces the old extra-padding-gradient bug.
 batch,bounds=next(iterate_batches([([1,2,3,4,15],2)],1,6144,seed=0));z=mx.zeros((1,batch.shape[1]-1,16))
 g0=mx.grad(lambda zz:default_loss(lambda x:zz,batch,bounds)[0])(z);g1=mx.grad(lambda zz:corrected_loss(lambda x:zz,batch,bounds)[0])(z)
 assert mx.sum(mx.abs(g0[0,4])).item()>0 and mx.sum(mx.abs(g1[0,4])).item()==0
 dump(out/'synthetic_gradients.json',{'cases':synthetic,'old_padding_error_reproduced':True,'corrected_padding_gradient_zero':True})
 # Test the compiled gradient instrumentation on tiny synthetic models only.
 class Toy(nn.Module):
  def __init__(self):super().__init__();self.w=mx.array([1.,2.])
 m0=Toy();m1=Toy();o0=optim.Adam(1e-5);o1=attach_gradient_audit(optim.Adam(1e-5));g={'w':mx.array([.3,-.2])}
 def update0():o0.update(m0,g)
 def update1():o1.update(m1,g)
 f0=mx.compile(update0,inputs=[m0.state,o0.state],outputs=[m0.state,o0.state]);f1=mx.compile(update1,inputs=[m1.state,o1.state],outputs=[m1.state,o1.state])
 for _ in range(2):f0();f1();mx.eval(m0.state,m1.state,o0.state,o1.state);assert bool(mx.all(m0.w==m1.w).item())
 assert int(o1.step.item())==2 and bool(o1.state['e2_gradient_finite'].item()) and math.isclose(o1.state['e2_gradient_norm'].item(),math.sqrt(.13),rel_tol=1e-5)
 dump(out/'optimizer_instrumentation.json',{'synthetic_only':True,'toy_updates_per_arm':2,'parameters_bitwise_equal':True,'gradient_norm':o1.state['e2_gradient_norm'].item(),'real_Qwen_optimizer_updates':0})
 # Verify future checkpoint-selection rules, including tie ordering.
 assert choose([{'arm':'E2','step':s,'loss':l} for s,l in [(67,1.00009),(134,1.),(201,1.1)]])['step']==67
 # Validate every frozen generation case without generating anything.
 oldcase=read(R/'E1_padding_mask_fix_20261112_121033_287574/stability_inputs.json');oldbyid={x['encounter_id']:x for x in oldcase}
 cases=read(H/'case_manifest.json')['cases'];assert len(cases)==23
 for c in cases:
  d=sets[c['split']][c['jsonl_row_index_zero_based']];assert hashlib.sha256(d['prompt'].encode()).hexdigest()==c['prompt_sha256']
  ids=tok.apply_chat_template([{'role':'user','content':d['prompt']}],add_generation_prompt=True,return_dict=False);assert len(ids)+8192<=16384
  if c['E1_anchor_case']:assert ids==oldbyid[c['encounter_id']]['input_ids']
 dump(out/'tokenizer_and_order.json',{'all87_passed':True,'candidate_validation_tokens':12419,'case23_inputs_verified':True,'E1_six_input_token_arrays_identical':True,'order_matches_E1_saved_simulation':True})
 event('synthetic_and_tokenizer_checks_passed',examples=87,synthetic_gradient_cases=4,main_training_updates=0)
 # Adapter reload path uses the same loader as saved evaluation and generation.
 start=time.perf_counter();model,reloaded=load_arm(plan()['baseline']['adapter_path']);assert reloaded.chat_template==tok.chat_template
 weights=dict(tree_flatten(model.parameters()));saved=mx.load(str(Path(plan()['baseline']['adapter_path'])/'adapters.safetensors'))
 assert len(saved)==224 and all(k in weights and bool(mx.all(weights[k]==v).item()) for k,v in saved.items())
 del model,reloaded,weights,saved;gc.collect();mx.clear_cache()
 event('E1_adapter_reload_verified',tensors=224)
 # One actual base-model backward pass; no optimizer construction/update or checkpoint save.
 np.random.seed(0);mx.random.seed(0);model,real_tok=load_arm();assert real_tok.chat_template==tok.chat_template
 mx.random.seed(0);model.freeze();linear_to_lora_layers(model,16,config()['lora_parameters']);model.train();grad_checkpoint(model.layers[0])
 trainable=dict(tree_flatten(model.trainable_parameters()));assert len(trainable)==224
 def fingerprints(params):return {k:hashlib.sha256(np.array(x).tobytes()).hexdigest() for k,x in params.items()}
 initial=fingerprints(trainable)
 realsets=datasets(real_tok);idx=min(range(67),key=lambda i:len(realsets['train'].process(realsets['train'][i])[0]));encoded=realsets['train'].process(realsets['train'][idx])
 batch,bounds=next(iterate_batches([encoded],1,6144,seed=0))
 (loss,nt),grads=nn.value_and_grad(model,corrected_loss)(model,batch,bounds);mx.eval(loss,nt,grads)
 flat=dict(tree_flatten(grads));finite=all(bool(mx.all(mx.isfinite(x)).item()) for x in flat.values());norm=float(mx.sqrt(sum(mx.sum(x.astype(mx.float32)**2) for x in flat.values())).item())
 assert math.isfinite(loss.item()) and finite and norm>0 and nt.item()==len(encoded[0])-encoded[1]
 assert initial==fingerprints(dict(tree_flatten(model.trainable_parameters())))
 actual={'train_row_zero_based':idx,'encounter_id':next(x['encounter_id'] for x in rows if x['split']=='train' and x['row']==idx),'selection':'shortest Train sequence by candidate template, tie by row index','sequence_tokens':len(encoded[0]),'supervised_tokens':nt.item(),'loss':loss.item(),'gradient_norm':norm,'gradient_tensors':len(flat),'all_gradients_finite':finite,'adapter_parameters_unchanged':True,'optimizer_updates':0,'generated_notes':0,'peak_memory_GB':mx.get_peak_memory()/1e9,'load_and_backward_seconds':time.perf_counter()-start}
 dump(out/'real_model_backward.json',actual);del model,real_tok,grads,flat,trainable;gc.collect();mx.clear_cache()
 assert not (H/'adapters').exists();integrity=verify_sources()
 result={'completed_at':now(),'passed':True,'training_updates':0,'generated_notes':0,'synthetic_optimizer_test_updates_per_arm':2,'all87_mask_template_passed':True,'synthetic_gradient_cases':4,'candidate_validation_tokens':12419,'real_model_backward':actual,'E1_adapter_reload_tensors_verified':224,'code_hashes':code_hashes(),'preservation':integrity,'Test1_used':False,'blocked_Test1_accesses':BLOCKED,'actual_main_training_path_not_executed':True,'remaining_runtime_validation':'Full training, checkpoint saving and post-training generation require separate execution after review.'}
 dump(H/'preflight_results.json',result);dump(out/'opened_paths.json',sorted(OPENED));event('preflight_completed',passed=True,training_updates=0)
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':
 try:run()
 except BaseException as exc:
  event('preflight_error',error=repr(exc),training_updates=0)
  raise
