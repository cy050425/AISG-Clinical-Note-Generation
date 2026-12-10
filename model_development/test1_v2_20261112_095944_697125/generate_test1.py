"""Generate from dialogue-only files. No source CSV or reference reader is used here."""
import gc,os,random,re,time,traceback
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import mlx.core as mx
from mlx_lm import load,stream_generate
from mlx_lm.sample_utils import make_sampler
from common import *

ARMS=('base','fine_tuned')

def run_arm(arm,selected_ids,limit,attempt_no,c,m,prompts):
    adapter=m['model']['adapter_directory'] if arm=='fine_tuned' else None
    if adapter:assert sha(Path(adapter)/'adapters.safetensors')==EXPECTED_ADAPTER_SHA
    model,tok=load(c['model_path'],adapter_path=adapter,tokenizer_config={'local_files_only':True,'trust_remote_code':False})
    model.eval();assert sorted(tok.eos_token_ids)==c['generation']['eos_token_ids']
    records=[]
    log('test1_generation_arm_started',arm=arm,cases=len(selected_ids),attempt=attempt_no,max_output_tokens=limit,reference_read=False)
    try:
        for p in prompts:
            eid=p['encounter_id']
            if eid not in selected_ids:continue
            assert re.fullmatch(r'[A-Za-z0-9_-]+',eid)
            tokens=tok.apply_chat_template(p['messages'],add_generation_prompt=True,return_dict=False)
            assert tokens==p['input_token_ids'] and len(tokens)==p['input_tokens']
            assert len(tokens)+limit<=c['operational_context_budget'],'Context budget exceeded; input must not be truncated'
            case_dir=HERE/'attempts'/arm/f'{eid}_attempt_{attempt_no:02d}';case_dir.mkdir(parents=True,exist_ok=False)
            g=c['generation'];mx.random.seed(g['seed_per_encounter']);np.random.seed(0);random.seed(0);mx.reset_peak_memory()
            chunks=[];ids=[];last=None;start=time.perf_counter()
            print(f'START {arm} {eid} attempt={attempt_no} input_tokens={len(tokens)}',flush=True)
            try:
                for response in stream_generate(model,tok,prompt=tokens,max_tokens=limit,
                  sampler=make_sampler(temp=g['temperature'],top_p=g['top_p'],top_k=g['top_k'],min_p=g['min_p']),
                  prefill_step_size=g['prefill_step_size'],max_kv_size=None):
                    chunks.append(response.text);ids.append(int(response.token));last=response
                    if response.generation_tokens%512==0:print(f'PROGRESS {arm} {eid} tokens={response.generation_tokens}',flush=True)
                elapsed=time.perf_counter()-start
                text=''.join(chunks)
                assert last is not None
                eos=int(last.token) in tok.eos_token_ids
                result={'encounter_id':eid,'model_arm':arm,'attempt':attempt_no,'dialogue_sha256':p['dialogue_sha256'],
                  'protocol_id':c['protocol_id'],'protocol_sha256':EXPECTED_PROTOCOL_SHA,
                  'user_prompt':p['user_prompt'],'rendered_prompt':p['rendered_prompt'],'prompt_sha256':p['prompt_sha256'],
                  'generated_note':text,'generated_note_sha256':text_sha(text),
                  'input_tokens':len(tokens),'reported_input_tokens':last.prompt_tokens,
                  'output_tokens':len(ids)-int(eos),'generation_tokens_including_terminal':last.generation_tokens,
                  'finish_reason':last.finish_reason,'terminal_token_id':int(last.token),'eos_completed':last.finish_reason=='stop' and eos,
                  'elapsed_seconds':elapsed,'peak_memory_gb':last.peak_memory,'generation_tps':last.generation_tps,
                  'model_id':c['model_id'],'model_revision':c['revision'],'tokenizer_id':c['tokenizer_id'],'tokenizer_revision':c['revision'],
                  'adapter_step':134 if adapter else None,'adapter_sha256':EXPECTED_ADAPTER_SHA if adapter else None,
                  'max_output_tokens':limit,'seed':g['seed_per_encounter'],'input_truncated':False,'output_truncated':last.finish_reason=='length',
                  'generation_parameters_json':json.dumps({**g,'max_output_tokens':limit},sort_keys=True),
                  'raw_result_path':str(case_dir/'result.json'),'generated_at':now()}
                dump(case_dir/'result.json',{**result,'output_token_ids_including_terminal':ids})
                with (case_dir/'generated_note.txt').open('x',encoding='utf-8') as f:f.write(text)
                with (HERE/'all_attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
                assert len(ids)==last.generation_tokens
                assert last.prompt_tokens==len(tokens)
                assert text.strip(),'Empty generated note'
                assert last.finish_reason in ('stop','length')
                records.append(result)
                log('test1_generation_attempt_completed',encounter_id=eid,model_arm=arm,attempt=attempt_no,
                  input_tokens=len(tokens),output_tokens=result['output_tokens'],finish_reason=last.finish_reason,
                  terminal_token_id=int(last.token),elapsed_seconds=elapsed,max_output_tokens=limit,
                  generated_note_sha256=result['generated_note_sha256'],result_path=result['raw_result_path'],reference_read=False)
            except BaseException as exc:
                dump(case_dir/'error.json',{'timestamp':now(),'error':repr(exc),'traceback':traceback.format_exc(),
                  'elapsed_seconds':time.perf_counter()-start,'partial_output_text':''.join(chunks),'partial_output_tokens':ids,
                  'encounter_id':eid,'model_arm':arm,'attempt':attempt_no,'max_output_tokens':limit})
                raise
            mx.clear_cache()
    finally:
        del model,tok;gc.collect();mx.clear_cache()
    return records

def main():
    verify_environment()
    m=json.loads((HERE/'run_manifest.json').read_text());c=json.loads((HERE/'effective_protocol.json').read_text())
    assert sha(HERE/'effective_protocol.json')==EXPECTED_PROTOCOL_SHA
    assert sha(HERE/'inputs_dialogue_only.jsonl')==m['inputs_sha256'] and sha(HERE/'prompts.jsonl')==m['prompts_sha256']
    inputs=read_jsonl(HERE/'inputs_dialogue_only.jsonl');prompts=read_jsonl(HERE/'prompts.jsonl')
    assert len(inputs)==len(prompts)==40
    for i,p in zip(inputs,prompts):
        assert set(i)=={'encounter_id','dialogue','dialogue_sha256'}
        assert i['encounter_id']==p['encounter_id'] and text_sha(i['dialogue'])==p['dialogue_sha256']==i['dialogue_sha256']
        assert p['user_prompt']==c['user_instruction']+i['dialogue']
        assert p['messages']==[{'role':'user','content':p['user_prompt']}]
    ids=[i['encounter_id'] for i in inputs];assert ids==m['encounter_ids'] and len(set(ids))==40
    assert not (HERE/'all_attempts.jsonl').exists(),'Refuse rerun in an existing generation directory'
    log('test1_generation_started',command=[sys.executable,*sys.argv],script_sha256=sha(__file__),reference_read=False,expected_final_results=80)
    attempts=[]
    for arm in ARMS:attempts.extend(run_arm(arm,set(ids),4096,1,c,m,prompts))
    retry_ids={r['encounter_id'] for r in attempts if r['finish_reason']=='length'}
    if retry_ids:
        log('test1_paired_length_retry_started',encounter_ids=sorted(retry_ids),arms=list(ARMS),max_output_tokens=8192,rule='Frozen v2 overflow policy')
        for arm in ARMS:attempts.extend(run_arm(arm,retry_ids,8192,2,c,m,prompts))
    selected=[]
    for eid in ids:
        attempt=2 if eid in retry_ids else 1
        for arm in ARMS:
            row=next(r for r in attempts if (r['encounter_id'],r['model_arm'],r['attempt'])==(eid,arm,attempt))
            assert row['eos_completed'] and not row['output_truncated'],f'Unresolved incomplete result: {eid}/{arm}'
            selected.append(row)
    assert len(selected)==80
    for eid in ids:
        pair=[r for r in selected if r['encounter_id']==eid]
        for field in ('dialogue_sha256','prompt_sha256','input_tokens','max_output_tokens','seed','protocol_sha256'):
            assert pair[0][field]==pair[1][field],(eid,field)
    jsonl(HERE/'final_generations.jsonl',selected)
    for arm in ARMS:csv_write(HERE/f'{arm}_generations.csv',[r for r in selected if r['model_arm']==arm])
    pairs=[]
    for i in inputs:
        b=next(r for r in selected if r['encounter_id']==i['encounter_id'] and r['model_arm']=='base')
        f=next(r for r in selected if r['encounter_id']==i['encounter_id'] and r['model_arm']=='fine_tuned')
        pairs.append({**i,'protocol_id':c['protocol_id'],'protocol_sha256':EXPECTED_PROTOCOL_SHA,'prompt_sha256':b['prompt_sha256'],
          'input_tokens':b['input_tokens'],'max_output_tokens':b['max_output_tokens'],
          'base_generated_note':b['generated_note'],'fine_tuned_generated_note':f['generated_note'],
          'base_note_sha256':b['generated_note_sha256'],'fine_tuned_note_sha256':f['generated_note_sha256'],
          'base_attempt':b['attempt'],'fine_tuned_attempt':f['attempt'],
          'base_output_tokens':b['output_tokens'],'fine_tuned_output_tokens':f['output_tokens'],
          'base_finish_reason':b['finish_reason'],'fine_tuned_finish_reason':f['finish_reason'],
          'base_result_path':b['raw_result_path'],'fine_tuned_result_path':f['raw_result_path']})
    csv_write(HERE/'paired_comparison.csv',pairs)
    for path,digest in m['protected_files'].items():assert sha(path)==digest,path
    assets=[HERE/n for n in ['inputs_dialogue_only.jsonl','prompts.jsonl','effective_protocol.json','run_manifest.json','all_attempts.jsonl',
      'final_generations.jsonl','base_generations.csv','fine_tuned_generations.csv','paired_comparison.csv']]
    assets+=sorted((HERE/'attempts').rglob('*.json'))+sorted((HERE/'attempts').rglob('*.txt'))
    freeze={'frozen_at':now(),'encounters':40,'final_results':80,'base_results':40,'fine_tuned_results':40,
      'all_eos_completed':True,'missing_encounters':[],'final_output_truncations':0,'input_truncations':0,
      'total_attempts':len(attempts),'length_limit_attempts':sum(r['finish_reason']=='length' for r in attempts),
      'paired_retry_encounters':sorted(retry_ids),'reference_read':False,'clinical_scoring_performed':False,
      'files':{str(f.relative_to(HERE)):sha(f) for f in assets}}
    dump(HERE/'generated_results_frozen.json',freeze)
    log('test1_generations_frozen',freeze_path=str(HERE/'generated_results_frozen.json'),freeze_sha256=sha(HERE/'generated_results_frozen.json'),
      final_results=80,total_attempts=len(attempts),all_eos=True,reference_read=False)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        dump(HERE/'generation_error.json',{'timestamp':now(),'error':repr(e),'traceback':traceback.format_exc()})
        log('test1_generation_failed',error=repr(e),reference_read=False);raise
