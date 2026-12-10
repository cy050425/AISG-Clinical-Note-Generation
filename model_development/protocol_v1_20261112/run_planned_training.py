"""Default: check configuration only. --execute starts the separately authorized main run."""
import argparse, csv, hashlib, importlib.metadata, json, math, os, sys, traceback, types
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import yaml
from mlx_lm.lora import CONFIG_DEFAULTS, build_parser, train_model
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import CompletionsDataset
from mlx_lm.utils import load_config, load_tokenizer
HERE=Path(__file__).resolve().parent

def now(): return datetime.now(ZoneInfo('America/New_York')).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def append_log(event,**kwargs):
    with (HERE.parent/'Model_Development_Log.jsonl').open('a') as f:f.write(json.dumps({'timestamp':now(),'event':event,**kwargs},ensure_ascii=False)+'\n')

def check_configuration():
    c=yaml.safe_load((HERE/'main_training_plan.yaml').read_text())
    manifest=json.loads((HERE/'input_manifest.json').read_text())
    for p,v in manifest['versions'].items():
        assert importlib.metadata.version(p)==v,(p,'version changed')
    assert c['train'] is True and c['test'] is False and c['resume_adapter_file'] is None
    assert c['iters']==201 and c['batch_size']==1 and c['grad_accumulation_steps']==1
    assert c['steps_per_eval']==c['save_every']==67 and c['val_batches']==-1
    assert c['mask_prompt'] and c['max_seq_length']==6144
    # Exercise installed parser/config merge without invoking run() or training.
    parsed=vars(build_parser().parse_args(['--config',str(HERE/'main_training_plan.yaml')]))
    for k,v in c.items():
        if parsed.get(k) is None:parsed[k]=v
    for k,v in CONFIG_DEFAULTS.items():
        if parsed.get(k) is None:parsed[k]=v
    for k,v in c.items():
        if k!='config':assert parsed[k]==v,(k,parsed[k],v)
    config=load_config(Path(c['model']))
    tok=load_tokenizer(Path(c['model']),{'local_files_only':True},eos_token_ids=config['eos_token_id'])
    sets={}
    for split,count in [('train',67),('valid',20)]:
        path=Path(c['data'])/f'{split}.jsonl'
        assert sha(path)==manifest['files'][str(path)]['sha256']
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows)==count
        ds=CompletionsDataset(rows,tok,'prompt','completion',True)
        for row in rows:
            tokens,offset=ds.process(row)
            assert 0<offset<len(tokens)<=6144
        sets[split]=ds
    assert config['num_hidden_layers']>=c['num_layers']
    assert config['quantization']['bits']==4
    return c,sets,manifest

class LocalMetrics(TrainingCallback):
    def __init__(self,run):self.run=run
    def record(self,kind,info):
        if not math.isfinite(float(info['train_loss' if kind=='train' else 'val_loss'])):
            raise FloatingPointError(f'Non-finite {kind} loss: {info}')
        record={'timestamp':now(),'kind':kind,'completed_updates':info['iteration'],**info}
        # Installed validation callback uses it - 1, train callback uses it.
        with (self.run/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        path=self.run/f'{kind}_loss.csv'
        fresh=not path.exists()
        with path.open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(record))
            if fresh:writer.writeheader()
            writer.writerow(record)
    def on_train_loss_report(self,train_info):self.record('train',train_info)
    def on_val_loss_report(self,val_info):self.record('validation_online',val_info)

class Tee:
    def __init__(self,terminal,file):self.terminal,self.file=terminal,file
    def write(self,text):self.file.write(text);self.file.flush();return self.terminal.write(text)
    def flush(self):self.file.flush();self.terminal.flush()
    def isatty(self):return False
    @property
    def encoding(self):return 'utf-8'

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    assert not(args.execute and args.check_only)
    c,sets,manifest=check_configuration()
    if not args.execute:
        print(json.dumps({'status':'configuration_verified_only','training_started':False,'iterations':c['iters'],'train':len(sets['train']),'validation':len(sets['valid']),'expected_checkpoints':[67,134,201],'test1_accessed':False},indent=2))
        sys.exit(0)
    import mlx.core as mx
    from mlx_lm import load
    assert mx.distributed.init().size()==1,'Plan assumes one device/process'
    # Recheck all provenance, including model weights, immediately before training.
    for p,m in manifest['files'].items():assert sha(p)==m['sha256'],f'Changed source: {p}'
    parent=HERE/'main_runs';parent.mkdir(exist_ok=True)
    run=parent/('lora_'+datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir()
    c['adapter_path']=str(run/'adapters')
    c['config']=str(HERE/'main_training_plan.yaml')
    dump(run/'effective_config.json',c)
    dump(run/'provenance.json',{'input_manifest':manifest,'generation_protocol_sha256':sha(HERE/'generation_protocol.json'),'training_script_sha256':sha(__file__),'command':[sys.executable,*sys.argv]})
    append_log('main_training_started',run=str(run),config=c,test1_accessed=False)
    with (run/'training_console.log').open('x') as console:
        oldout,olderr=sys.stdout,sys.stderr
        sys.stdout,sys.stderr=Tee(oldout,console),Tee(olderr,console)
        try:
            np.random.seed(c['seed']);mx.random.seed(c['seed'])
            model,tok=load(c['model'],tokenizer_config={'local_files_only':True,'trust_remote_code':False})
            # lora.run() replaces custom callbacks in 0.32.2; call train_model directly.
            train_model(types.SimpleNamespace(**c),model,sets['train'],sets['valid'],LocalMetrics(run))
            for step in (67,134,201):assert (run/'adapters'/f'{step:07d}_adapters.safetensors').is_file()
            assert sha(run/'adapters/adapters.safetensors')==sha(run/'adapters/0000201_adapters.safetensors')
            dump(run/'training_completed.json',{'timestamp':now(),'completed_updates':201,'test1_accessed':False})
            append_log('main_training_completed',run=str(run),completed_updates=201,checkpoint_selection_pending=True)
        except BaseException as exc:
            dump(run/'training_error.json',{'timestamp':now(),'error':repr(exc),'traceback':traceback.format_exc()})
            append_log('main_training_failed',run=str(run),error=repr(exc))
            raise
        finally:sys.stdout,sys.stderr=oldout,olderr
    print(f'RUN_DIRECTORY={run}')
