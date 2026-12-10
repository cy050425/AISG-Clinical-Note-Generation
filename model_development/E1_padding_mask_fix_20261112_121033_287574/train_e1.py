from common_e1 import *
import types,importlib
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.tuner.datasets import CompletionsDataset
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.trainer import train as installed_train
from corrected_loss import corrected_loss
lora_module=importlib.import_module('mlx_lm.lora')

class Metrics(TrainingCallback):
 def record(self,kind,info):
  value=float(info['train_loss' if kind=='train' else 'val_loss']);assert math.isfinite(value),'Nonfinite loss; halt'
  row={'timestamp':now(),'kind':kind,'completed_updates':info['iteration'],'loss_definition':'E1_corrected_exclusive_upper_bound',**info}
  with (H/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  print(json.dumps(row),flush=True)
 def on_train_loss_report(self,info):self.record('train',info)
 def on_val_loss_report(self,info):self.record('validation_online',info)

def E1_train(*args,**kwargs):
 assert 'loss' not in kwargs
 kwargs['loss']=corrected_loss
 log('E1_corrected_loss_injected',installed_train_unchanged=True,online_validation_receives_same_loss=True)
 return installed_train(*args,**kwargs)

def main():
 verify();pre=json.loads((H/'preflight_results.json').read_text());assert pre['after_padding_error_cases']==0
 assert not (H/'adapters').exists() and not (H/'metrics.jsonl').exists()
 c=json.loads((H/'effective_config.json').read_text());assert c['resume_adapter_file'] is None
 assert mx.distributed.init().size()==1
 from mlx_lm.utils import load_config,load_tokenizer
 tok=load_tokenizer(Path(c['model']),{'local_files_only':True},eos_token_ids=load_config(Path(c['model']))['eos_token_id'])
 sets={}
 for split in ['train','valid']:
  data=[json.loads(l) for l in (Path(c['data'])/(split+'.jsonl')).read_text().splitlines()]
  sets[split]=CompletionsDataset(data,tok,'prompt','completion',True)
 # Only a process-local call binding; no installed source file is edited.
 assert lora_module.train is installed_train;lora_module.train=E1_train
 log('E1_training_started',command=[sys.executable,*sys.argv],training_script_sha256=sha(__file__),loss_sha256=sha(H/'corrected_loss.py'),config=c,test1_accessed=False)
 np.random.seed(0);mx.random.seed(0)
 model,tok=load(c['model'],tokenizer_config={'local_files_only':True,'trust_remote_code':False})
 lora_module.train_model(types.SimpleNamespace(**c),model,sets['train'],sets['valid'],Metrics())
 ms=[json.loads(l) for l in (H/'metrics.jsonl').read_text().splitlines()];train=[r for r in ms if r['kind']=='train']
 assert len(train)==201 and train[-1]['iteration']==201
 checkpoints={}
 for step in [67,134,201]:
  p=H/'adapters'/f'{step:07d}_adapters.safetensors';weights=mx.load(str(p));assert len(weights)==224 and all(bool(mx.all(mx.isfinite(w)).item()) for w in weights.values());checkpoints[str(step)]={'path':str(p),'sha256':sha(p)}
 assert sha(H/'adapters/adapters.safetensors')==checkpoints['201']['sha256']
 verify();dump(H/'training_completed.json',{'completed_at':now(),'iterations':201,'all_losses_finite':True,'checkpoints':checkpoints,'loss_definition':'corrected_loss','test1_accessed':False})
 log('E1_training_completed',iterations=201,checkpoints=checkpoints,all_losses_finite=True)

if __name__=='__main__':
 try:main()
 except BaseException as e:
  dump(H/'training_error.json',{'timestamp':now(),'error':repr(e),'traceback':traceback.format_exc()});log('E1_training_error',error=repr(e),automatic_retraining=False);raise
