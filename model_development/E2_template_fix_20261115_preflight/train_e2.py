"""No default action: main training requires explicit --start-main-training."""
from common_e2 import *
import argparse,types,importlib,math
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.trainer import train as installed_train,iterate_batches
from corrected_loss import corrected_loss

class Metrics(TrainingCallback):
 def __init__(self):self.optimizer=None;self.model=None;self.initial=None
 def save(self,kind,info):
  with (H/'metrics.jsonl').open('a') as f:f.write(json.dumps({'timestamp':now(),'kind':kind,**info})+'\n')
 def on_val_loss_report(self,info):
  assert math.isfinite(info['val_loss']);self.save('validation_online',info)
 def on_train_loss_report(self,info):
  opt=self.optimizer;assert math.isfinite(info['train_loss'])
  norm=float(opt.state['e2_gradient_norm'].item());finite=bool(opt.state['e2_gradient_finite'].item())
  assert finite and math.isfinite(norm),'Nonfinite gradient: halt before saving checkpoint; no automatic retry.'
  assert int(opt.step.item())==info['iteration']
  info={**info,'gradient_norm':norm,'gradients_finite':finite,'optimizer_updates':int(opt.step.item())}
  if info['iteration'] in [67,134,201]:
   params=dict(tree_flatten(self.model.trainable_parameters()))
   assert all(bool(mx.all(mx.isfinite(x)).item()) for x in params.values())
   info['adapter_delta_from_initial_norm']=float(mx.sqrt(sum(mx.sum((x.astype(mx.float32)-self.initial[k].astype(mx.float32))**2) for k,x in params.items())).item())
  self.save('train',info)

def checked_batches(dataset,batch_size,max_seq_length,loop=False,**kwargs):
 assert batch_size==1 and max_seq_length==6144
 lookup={tuple(dataset[i][0]):i for i in range(len(dataset))}
 for step,(batch,bounds) in enumerate(iterate_batches(dataset,batch_size,max_seq_length,loop=loop,**kwargs),1):
  length=int(bounds[0,1].item());key=tuple(batch[0,:length].tolist());assert key in lookup
  if loop:
   with (H/'actual_training_order.jsonl').open('a') as f:f.write(json.dumps({'update':step,'train_row':lookup[key]})+'\n')
  yield batch,bounds

def training_bridge(callback,**kwargs):
 assert 'loss' not in kwargs
 callback.optimizer=attach_gradient_audit(kwargs['optimizer']);callback.model=kwargs['model']
 callback.initial=dict(tree_flatten(callback.model.trainable_parameters()))
 mx.eval(callback.initial)
 return installed_train(**kwargs,loss=corrected_loss,iterate_batches=checked_batches)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--start-main-training',action='store_true');args=parser.parse_args()
 if not args.start_main_training:parser.error('No training started. Use --start-main-training only after the user reviews preflight results.')
 require_preflight();assert not (H/'adapters').exists() and not (H/'metrics.jsonl').exists()
 c=config();assert c['resume_adapter_file'] is None and c['iters']==201 and mx.distributed.init().size()==1
 tok=tokenizer();sets=datasets(tok);np.random.seed(0);mx.random.seed(0)
 model,reloaded_tok=load_arm();assert reloaded_tok.chat_template==tok.chat_template
 lm=importlib.import_module('mlx_lm.lora');callback=Metrics();original=lm.train
 assert original is installed_train
 lm.train=lambda **kwargs:training_bridge(callback,**kwargs)
 event('E2_main_training_started',config=c,code_hashes=code_hashes(),test1_used=False)
 try:lm.train_model(types.SimpleNamespace(**c),model,sets['train'],sets['valid'],callback)
 finally:lm.train=original
 records=[json.loads(x) for x in (H/'metrics.jsonl').read_text().splitlines()];assert sum(x['kind']=='train' for x in records)==201
 actual=[json.loads(x)['train_row'] for x in (H/'actual_training_order.jsonl').read_text().splitlines()]
 assert actual==read(H/'expected_training_order.json')['row_indices']
 checkpoints={}
 for step in [67,134,201]:
  p=H/'adapters'/f'{step:07d}_adapters.safetensors';w=mx.load(str(p));assert len(w)==224 and all(bool(mx.all(mx.isfinite(x)).item()) for x in w.values())
  checkpoints[str(step)]={'path':str(p),'sha256':sha(p)}
 verify_sources();dump(H/'training_completed.json',{'updates':201,'checkpoints':checkpoints,'test1_used':False});event('E2_main_training_completed',updates=201)
if __name__=='__main__':
 try:main()
 except BaseException as exc:
  if not isinstance(exc,SystemExit):event('E2_training_error',error=repr(exc),automatic_retry=False)
  raise
