"""Evaluate exact saved adapters on VALIDATION only; never uses --test or Test1."""
import argparse, csv, gc, json, math, os, shutil, sys, traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from run_planned_training import HERE, append_log, check_configuration, dump, now, sha
EXPECTED=(67,134,201)
TIE_TOLERANCE=1e-4

def choose(scores):
    candidates=[r for r in scores if r['completed_updates'] in EXPECTED]
    assert sorted(r['completed_updates'] for r in candidates)==list(EXPECTED)
    assert all(math.isfinite(r['validation_loss']) for r in candidates)
    minimum=min(r['validation_loss'] for r in candidates)
    return min((r for r in candidates if r['validation_loss']<=minimum+TIE_TOLERANCE),key=lambda r:r['completed_updates'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    c,sets,manifest=check_configuration()
    if args.check_only:
        assert choose([{'completed_updates':i,'validation_loss':l} for i,l in zip(EXPECTED,[2.0,1.5,1.50005])])['completed_updates']==134
        assert choose([{'completed_updates':i,'validation_loss':l} for i,l in zip(EXPECTED,[1.50005,1.5,1.6])])['completed_updates']==67
        print(json.dumps({'status':'config_and_selection_rule_verified','model_evaluation_executed':False,'test1_accessed':False}))
        sys.exit(0)
    if args.run_dir is None:parser.error('--run-dir is required unless --check-only')
    run=args.run_dir.resolve()
    assert run.is_relative_to(HERE/'main_runs'),'Only new planned main_runs are eligible'
    completed=json.loads((run/'training_completed.json').read_text())
    assert completed['completed_updates']==201
    effective=json.loads((run/'effective_config.json').read_text())
    for key in ('model','data','mask_prompt','max_seq_length','num_layers','lora_parameters','batch_size','iters'):
        assert effective[key]==c[key],key
    provenance=json.loads((run/'provenance.json').read_text())
    assert provenance['generation_protocol_sha256']==sha(HERE/'generation_protocol.json'),'Protocol changed since training'
    for p,m in provenance['input_manifest']['files'].items():assert sha(p)==m['sha256'],f'Changed source: {p}'
    adapters=run/'adapters'
    for step in EXPECTED:assert (adapters/f'{step:07d}_adapters.safetensors').is_file()
    assert sha(adapters/'adapters.safetensors')==sha(adapters/'0000201_adapters.safetensors')
    output=run/('checkpoint_evaluation_'+datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir()
    dump(output/'evaluation_plan.json',{'created_at':now(),'checkpoints':list(EXPECTED),'validation_examples':20,'num_batches':-1,'max_seq_length':6144,'mask_prompt':True,'seed':0,'tie_tolerance':TIE_TOLERANCE,'aggregation':'MLX-LM default_loss; token-weighted cross-entropy over masked targets, no input truncation','baseline_is_candidate':False,'test1_accessed':False,'command':[sys.executable,*sys.argv]})
    append_log('saved_checkpoint_evaluation_started',run=str(run),output=str(output),test1_accessed=False)
    try:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm import load
        from mlx_lm.tuner.trainer import evaluate
        scores=[]
        ds=sets['valid'];encoded=[ds.process(ds[i]) for i in range(len(ds))]
        assert len(encoded)==20 and all(len(t)<=6144 and o<len(t) for t,o in encoded)
        for step in (0,*EXPECTED):
            np.random.seed(0);mx.random.seed(0)
            stage=None;checkpoint_sha=None
            if step:
                stage=output/f'step_{step:07d}';stage.mkdir()
                source=adapters/f'{step:07d}_adapters.safetensors'
                checkpoint_sha=sha(source)
                shutil.copyfile(source,stage/'adapters.safetensors')
                shutil.copyfile(adapters/'adapter_config.json',stage/'adapter_config.json')
                weights=mx.load(str(stage/'adapters.safetensors'))
                assert all(bool(mx.all(mx.isfinite(w)).item()) for w in weights.values())
            model,tok=load(c['model'],adapter_path=str(stage) if stage else None,
                           tokenizer_config={'local_files_only':True,'trust_remote_code':False})
            model.eval()
            if step:
                expected={k for k,v in tree_flatten(model.parameters()) if k.rsplit('.',1)[-1] in {'lora_a','lora_b','m'}}
                assert set(weights)==expected,'Incomplete or unexpected adapter keys'
                del weights
            loss=float(evaluate(model,encoded,batch_size=1,num_batches=-1,max_seq_length=6144))
            assert math.isfinite(loss),'Non-finite validation loss'
            row={'completed_updates':step,'epoch':step/67,'validation_examples':20,'validation_loss':loss,
                 'checkpoint_sha256':checkpoint_sha,'adapter_path':str(stage) if stage else None}
            dump(output/f'loss_step_{step:07d}.json',row)
            scores.append(row)
            append_log('saved_checkpoint_validation_result',run=str(run),**row)
            print(json.dumps(row),flush=True)
            del model,tok;gc.collect();mx.clear_cache()
        with (output/'checkpoint_scores.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(scores[0]));writer.writeheader();writer.writerows(scores)
        selected=choose(scores)
        selected_dir=output/'selected_adapter';selected_dir.mkdir()
        shutil.copyfile(Path(selected['adapter_path'])/'adapters.safetensors',selected_dir/'adapters.safetensors')
        shutil.copyfile(adapters/'adapter_config.json',selected_dir/'adapter_config.json')
        assert sha(selected_dir/'adapters.safetensors')==selected['checkpoint_sha256']
        selection={'timestamp':now(),'selected':selected,'selected_adapter_path':str(selected_dir),
          'rule':'Lowest full-validation loss; choose earliest update among checkpoints within 0.0001 of the minimum',
          'baseline_validation_loss':scores[0]['validation_loss'],
          'improvement_over_base':scores[0]['validation_loss']-selected['validation_loss'],
          'clinical_improvement_established':False,'test1_accessed':False}
        dump(output/'selection.json',selection)
        append_log('checkpoint_selected',run=str(run),**{k:v for k,v in selection.items() if k!='timestamp'})
        print(json.dumps(selection,indent=2))
    except BaseException as exc:
        dump(output/'error.json',{'timestamp':now(),'error':repr(exc),'traceback':traceback.format_exc()})
        append_log('saved_checkpoint_evaluation_failed',output=str(output),error=repr(exc))
        raise
