"""Generate three BASE validation notes only; never reads Test1 or trains."""
import csv
import hashlib
import importlib.metadata
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.datasets import CompletionsDataset

HERE = Path(__file__).resolve().parent
ROOT = Path('data/local/aci-bench')

def stamp():
    return datetime.now(ZoneInfo('America/New_York')).isoformat()

def dump(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def log(event, **values):
    record = {'timestamp':stamp(), 'event':event, **values}
    with (HERE.parent/'Model_Development_Log.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False)+'\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)

def main():
    protocol = json.loads((HERE/'generation_protocol.json').read_text())
    manifest = json.loads((HERE/'input_manifest.json').read_text())
    for package in ('mlx', 'mlx-lm', 'transformers', 'tokenizers'):
        assert importlib.metadata.version(package) == manifest['versions'][package], package
    run = HERE/('pilot_'+datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir()
    dump(run/'effective_protocol.json',protocol)
    log('validation_generation_started', run=str(run), command=[sys.executable,*sys.argv], model_arm='base', test1_accessed=False)
    try:
        # Only explicit Train/Validation paths are permitted here.
        for path in (ROOT/'data/valid.csv',Path(protocol['data_directory'])/'valid.jsonl'):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['files'][str(path)]['sha256']
        with (ROOT/'data/valid.csv').open(encoding='utf-8-sig', newline='') as f:
            valid = list(csv.DictReader(f))
        data = [json.loads(l) for l in (Path(protocol['data_directory'])/'valid.jsonl').read_text().splitlines()]
        assert len(valid)==len(data)==20
        model, tok = load(protocol['model_path'], tokenizer_config={'local_files_only':True,'trust_remote_code':False})
        model.eval()
        assert sorted(tok.eos_token_ids)==protocol['generation']['eos_token_ids']
        dataset = CompletionsDataset(data,tok,'prompt','completion',True)
        candidates=[]
        for i,(row,record) in enumerate(zip(valid,data)):
            prompt=protocol['user_instruction']+row['dialogue']
            assert prompt==record['prompt'] and record['completion']==row['note']
            messages=[{'role':'user','content':prompt}]
            tokens=tok.apply_chat_template(messages,add_generation_prompt=True,return_dict=False)
            full,offset=dataset.process(record)
            assert full[:offset]==tokens
            candidates.append((i,row,messages,tokens))
        selected=[]
        for group in sorted({r['dataset'] for r in valid}):
            selected.append(sorted([x for x in candidates if x[1]['dataset']==group],key=lambda x:(-len(x[3]),x[1]['encounter_id']))[0])
        selected.sort(key=lambda x:x[1]['encounter_id'])
        assert [x[1]['encounter_id'] for x in selected]==protocol['pilot_expected_ids']
        dump(run/'selection.json', {'rule':protocol['pilot_selection'],'cases':[{'csv_row':i+2,'encounter_id':r['encounter_id'],'dataset':r['dataset'],'prompt_tokens':len(t)} for i,r,m,t in selected]})
        outputs=[]
        for i,row,messages,tokens in selected:
            eid=row['encounter_id']; g=protocol['generation']
            assert len(tokens)+g['max_output_tokens']<=protocol['operational_context_budget']
            rendered=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
            assert tok.encode(rendered,add_special_tokens=False)==tokens
            dump(run/f'{eid}_prompt.json',{'messages':messages,'rendered_prompt':rendered,'input_token_ids':tokens,'input_sha256':hashlib.sha256(rendered.encode()).hexdigest(),'reference_included':False})
            mx.random.seed(g['seed_per_encounter'])
            mx.reset_peak_memory()
            started=time.perf_counter();chunks=[];generated_ids=[];final=None
            print(f'START {eid}: {len(tokens)} input tokens',flush=True)
            for response in stream_generate(model,tok,prompt=tokens,max_tokens=g['max_output_tokens'],
                    sampler=make_sampler(temp=g['temperature'],top_p=g['top_p'],top_k=g['top_k'],min_p=g['min_p']),
                    prefill_step_size=g['prefill_step_size'],max_kv_size=None):
                chunks.append(response.text);generated_ids.append(int(response.token));final=response
                if response.generation_tokens%256==0:
                    print(f'PROGRESS {eid}: {response.generation_tokens} generated tokens',flush=True)
            text=''.join(chunks)
            assert final is not None and text.strip()
            result={'encounter_id':eid,'dataset':row['dataset'],'model_arm':'base','split':'validation_protocol_pilot',
                'input_tokens':len(tokens),'reported_input_tokens':final.prompt_tokens,
                'generation_tokens_including_terminal':final.generation_tokens,'finish_reason':final.finish_reason,'terminal_token_id':int(final.token),
                'input_truncated':False,'output_length_limit_hit':final.finish_reason=='length',
                'generation_tps':final.generation_tps,'prompt_tps':final.prompt_tps,'peak_memory_gb':final.peak_memory,
                'elapsed_seconds':time.perf_counter()-started,'seed':g['seed_per_encounter'],'generated_note':text}
            assert final.prompt_tokens==len(tokens)
            dump(run/f'{eid}_generation.json', {**result,'generated_token_ids':generated_ids})
            with (run/f'{eid}_generated_note.txt').open('x') as f:f.write(text)
            # Reference is saved for human exploratory review only AFTER inference.
            with (run/f'{eid}_review_source.json').open('x') as f:
                json.dump({'dialogue':row['dialogue'],'original_reference_note':row['note'],'expert_review_status':'not verified','not_passed_to_model':True},f,ensure_ascii=False,indent=2)
            outputs.append(result)
            log('validation_generation_case_completed', **{k:v for k,v in result.items() if k!='generated_note'},run=str(run))
            if final.finish_reason!='stop' or int(final.token) not in tok.eos_token_ids:
                raise RuntimeError(f'{eid} did not end with EOS. Preserve output and review predeclared overflow policy.')
            mx.clear_cache()
        with (run/'base_validation_generations.csv').open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(outputs[0]));writer.writeheader();writer.writerows(outputs)
        dump(run/'summary.json', {'completed':True,'cases':[{k:v for k,v in r.items() if k!='generated_note'} for r in outputs], 'test1_accessed':False,'main_training_started':False})
        log('validation_generation_completed',run=str(run),cases=len(outputs),all_eos=True,test1_accessed=False,main_training_started=False)
    except BaseException as exc:
        dump(run/'error.json',{'timestamp':stamp(),'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        log('validation_generation_failed',run=str(run),error=repr(exc),test1_accessed=False)
        raise

if __name__=='__main__':
    main()
