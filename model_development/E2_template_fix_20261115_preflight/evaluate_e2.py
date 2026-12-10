"""Evaluate saved weights on the common candidate-template Validation20 only."""
from common_e2 import *
import argparse,shutil,gc,math
import numpy as np
import mlx.core as mx
from mlx_lm.tuner.trainer import evaluate
from corrected_loss import corrected_loss

def choose(rows):
 candidates=[x for x in rows if x['arm']=='E2'];assert sorted(x['step'] for x in candidates)==[67,134,201]
 minimum=min(x['loss'] for x in candidates)
 return min([x for x in candidates if x['loss']<=minimum+0.0001],key=lambda x:x['step'])
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--evaluate-saved',action='store_true');args=parser.parse_args()
 if not args.evaluate_saved:parser.error('Explicit --evaluate-saved required.')
 require_preflight();done=read(H/'training_completed.json');assert done['updates']==201
 out=H/'evaluation';out.mkdir();rows=[]
 for arm,step in [('Base',0),('E1',134),('E2',67),('E2',134),('E2',201)]:
  stage=None
  if arm=='E1':stage=Path(plan()['baseline']['adapter_path'])
  elif arm=='E2':
   src=Path(done['checkpoints'][str(step)]['path']);assert sha(src)==done['checkpoints'][str(step)]['sha256']
   stage=out/f'step_{step:07d}';stage.mkdir();shutil.copyfile(src,stage/'adapters.safetensors');shutil.copyfile(H/'adapters/adapter_config.json',stage/'adapter_config.json')
  np.random.seed(0);mx.random.seed(0);model,tok=load_arm(stage);model.eval()
  ds=datasets(tok)['valid'];encoded=[ds.process(ds[i]) for i in range(20)]
  assert sum(len(x)-k for x,k in encoded)==12419
  loss=float(evaluate(model,encoded,batch_size=1,num_batches=-1,max_seq_length=6144,loss=corrected_loss));assert math.isfinite(loss)
  row={'arm':arm,'step':step,'loss':loss,'examples':20,'supervised_tokens':12419,'adapter_path':str(stage) if stage else None,'adapter_sha256':sha(stage/'adapters.safetensors') if stage else None}
  rows.append(row);dump(out/f'{arm}_{step}.json',row);event('E2_common_template_evaluation',**row)
  del model,tok,ds,encoded;gc.collect();mx.clear_cache()
 selected=choose(rows);target=out/'selected_adapter';target.mkdir()
 for n in ['adapters.safetensors','adapter_config.json']:shutil.copyfile(Path(selected['adapter_path'])/n,target/n)
 dump(out/'selection.json',{'selected':selected,'selected_adapter_path':str(target),'rule':'minimum full Validation loss; earliest within0.0001','scores':rows});verify_sources()
if __name__=='__main__':main()
