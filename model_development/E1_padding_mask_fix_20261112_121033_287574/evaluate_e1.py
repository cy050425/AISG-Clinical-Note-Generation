from common_e1 import *
import gc, shutil, time
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.datasets import CompletionsDataset
from mlx_lm.tuner.trainer import evaluate
from corrected_loss import corrected_loss

OUT=H/'evaluation'
def choose(rows):
 candidates=[r for r in rows if r['arm']=='E1']
 assert sorted(r['step'] for r in candidates)==[67,134,201]
 minimum=min(r['validation_loss'] for r in candidates)
 return min((r for r in candidates if r['validation_loss']<=minimum+0.0001),key=lambda r:r['step'])

def main():
 verify(); completed=json.loads((H/'training_completed.json').read_text());assert completed['iterations']==201
 OUT.mkdir()
 c=json.loads((H/'effective_config.json').read_text())
 data=[json.loads(l) for l in (Path(c['data'])/'valid.jsonl').read_text().splitlines()]
 assert len(data)==20
 plan={'created_at':now(),'command':[sys.executable,*sys.argv],'script_sha256':sha(__file__),'loss_sha256':sha(H/'corrected_loss.py'),'criterion':'token-weighted cross-entropy with corrected exclusive upper bound','validation_examples':20,'batch_size':1,'num_batches':-1,'max_seq_length':6144,'mask_prompt':True,'seed':0,'E0_checkpoint_fixed':134,'E0_reselection':False,'E1_candidates':[67,134,201],'tie_tolerance':0.0001,'test1_accessed':False}
 dump(OUT/'evaluation_plan.json',plan);log('E1_saved_evaluation_started',plan=plan)
 rows=[];token_count=None
 for arm,step in [('Base',0),('E0',134),('E1',67),('E1',134),('E1',201)]:
  np.random.seed(0);mx.random.seed(0);stage=None;weight_sha=None
  if arm=='E0':stage=E0_ADAPTER;weight_sha=sha(stage/'adapters.safetensors')
  elif arm=='E1':
   stage=OUT/f'step_{step:07d}';stage.mkdir();src=H/'adapters'/f'{step:07d}_adapters.safetensors'
   assert sha(src)==completed['checkpoints'][str(step)]['sha256']
   shutil.copyfile(src,stage/'adapters.safetensors');shutil.copyfile(H/'adapters/adapter_config.json',stage/'adapter_config.json');weight_sha=sha(stage/'adapters.safetensors')
  start=time.perf_counter()
  model,tok=load(c['model'],adapter_path=str(stage) if stage else None,tokenizer_config={'local_files_only':True,'trust_remote_code':False})
  model.eval()
  if stage:
   weights=mx.load(str(stage/'adapters.safetensors'))
   expected={k for k,v in tree_flatten(model.parameters()) if k.rsplit('.',1)[-1] in {'lora_a','lora_b','m'}}
   assert set(weights)==expected and len(weights)==224
   assert all(bool(mx.all(mx.isfinite(w)).item()) for w in weights.values());del weights
  ds=CompletionsDataset(data,tok,'prompt','completion',True)
  encoded=[ds.process(ds[i]) for i in range(len(ds))]
  assert all(0<offset<len(ids)<=6144 for ids,offset in encoded)
  nt=sum(len(ids)-offset for ids,offset in encoded)
  if token_count is None:token_count=nt
  assert token_count==nt
  count=[0]
  def progress():
   count[0]+=1;print(json.dumps({'arm':arm,'step':step,'evaluated':count[0],'total':20}),flush=True)
  loss=float(evaluate(model,encoded,batch_size=1,num_batches=-1,max_seq_length=6144,loss=corrected_loss,progress_callback=progress))
  assert math.isfinite(loss) and count[0]==20
  row={'arm':arm,'step':step,'epoch':step/67,'validation_examples':20,'supervised_tokens':nt,'validation_loss':loss,'loss_definition':'corrected_loss','adapter_sha256':weight_sha,'adapter_path':str(stage) if stage else None,'seconds':time.perf_counter()-start}
  dump(OUT/f'loss_{arm}_{step:07d}.json',row);rows.append(row);log('E1_common_mask_validation_result',**row)
  del model,tok,ds,encoded;gc.collect();mx.clear_cache()
 csvout(OUT/'checkpoint_scores.csv',rows)
 selected=choose(rows);dst=OUT/'selected_adapter';dst.mkdir()
 for name in ['adapters.safetensors','adapter_config.json']:shutil.copyfile(Path(selected['adapter_path'])/name,dst/name)
 assert sha(dst/'adapters.safetensors')==selected['adapter_sha256']
 e0=next(r for r in rows if r['arm']=='E0');base=next(r for r in rows if r['arm']=='Base')
 selection={'completed_at':now(),'selected':selected,'selected_adapter_path':str(dst),'selected_adapter_sha256':sha(dst/'adapters.safetensors'),'rule':'Lowest full corrected validation loss; earliest E1 step within 0.0001 of minimum','E0_fixed134_validation_loss':e0['validation_loss'],'base_validation_loss':base['validation_loss'],'E1_minus_E0_validation_loss':selected['validation_loss']-e0['validation_loss'],'clinical_improvement_established':False,'test1_accessed':False}
 verify();dump(OUT/'selection.json',selection);log('E1_checkpoint_selected',selection=selection)

if __name__=='__main__':
 try:main()
 except BaseException as e:
  OUT.mkdir(exist_ok=True);dump(OUT/'error.json',{'timestamp':now(),'error':repr(e),'traceback':traceback.format_exc()});log('E1_evaluation_error',error=repr(e));raise
