"""Project only encounter_id/dialogue from Test1; no reference column is materialized."""
import os,shutil,traceback
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import pyarrow as pa
import pyarrow.csv as pacsv
from common import *
from mlx_lm.utils import load_config,load_tokenizer

def main():
    model,source_manifest=verify_environment()
    c=json.loads((PROTOCOL/'generation_protocol.json').read_text())
    assert c['protocol_id']=='aisg-generation-v2' and c['system_prompt'] is None
    assert c['revision']==model['base_model_revision']
    source=Path('data/local/aci-bench/data/test1.csv')
    source_sha=sha(source)
    # CSV must be scanned to find fields, but reference columns are NOT projected,
    # materialized as application values, stored, inspected, or passed to inference.
    table=pacsv.read_csv(source,parse_options=pacsv.ParseOptions(newlines_in_values=True),
      convert_options=pacsv.ConvertOptions(include_columns=['encounter_id','dialogue'],
      column_types={'encounter_id':pa.string(),'dialogue':pa.string()},strings_can_be_null=False))
    assert table.column_names==['encounter_id','dialogue']
    records=table.to_pylist();assert len(records)==40
    ids=[r['encounter_id'] for r in records];assert len(set(ids))==40 and all(ids)
    tok=load_tokenizer(Path(c['model_path']),{'local_files_only':True},eos_token_ids=load_config(Path(c['model_path']))['eos_token_id'])
    assert sorted(tok.eos_token_ids)==c['generation']['eos_token_ids']
    inputs=[];prompts=[]
    for row in records:
        assert isinstance(row['dialogue'],str) and row['dialogue'].strip()
        message=c['user_instruction']+row['dialogue'];messages=[{'role':'user','content':message}]
        tokens=tok.apply_chat_template(messages,add_generation_prompt=True,return_dict=False)
        rendered=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
        assert tok.encode(rendered,add_special_tokens=False)==tokens
        assert len(tokens)+4096<=c['operational_context_budget'],'Input exceeds frozen budget; never truncate'
        inputs.append({**row,'dialogue_sha256':text_sha(row['dialogue'])})
        prompts.append({'encounter_id':row['encounter_id'],'dialogue_sha256':text_sha(row['dialogue']),
          'user_prompt':message,'messages':messages,'rendered_prompt':rendered,'prompt_sha256':text_sha(rendered),
          'input_token_ids':tokens,'input_tokens':len(tokens),'protocol_id':c['protocol_id'],'protocol_sha256':EXPECTED_PROTOCOL_SHA})
    assert sha(source)==source_sha
    jsonl(HERE/'inputs_dialogue_only.jsonl',inputs);jsonl(HERE/'prompts.jsonl',prompts)
    shutil.copyfile(PROTOCOL/'generation_protocol.json',HERE/'effective_protocol.json')
    protected={str(p):sha(p) for p in [PROTOCOL/'generation_protocol.json',PROTOCOL/'main_training_plan.yaml',MODEL_MANIFEST,
      Path(model['adapter_directory'])/'adapters.safetensors',Path(model['adapter_directory'])/'adapter_config.json']}
    old_log=HERE.parent/'Model_Development_Log.jsonl'
    manifest={'created_at':now(),'python':sys.version,'python_executable':sys.executable,'versions':model['versions'],'pyarrow_version':pa.__version__,
      'model':model,'generation_protocol_sha256':EXPECTED_PROTOCOL_SHA,'source_csv':str(source),'source_csv_sha256':source_sha,
      'input_columns_materialized':['encounter_id','dialogue'],'reference_columns_materialized':False,
      'inputs_sha256':sha(HERE/'inputs_dialogue_only.jsonl'),'prompts_sha256':sha(HERE/'prompts.jsonl'),
      'encounters':40,'encounter_ids':ids,'min_input_tokens':min(p['input_tokens'] for p in prompts),'max_input_tokens':max(p['input_tokens'] for p in prompts),
      'input_truncation':False,'protected_files':protected,'source_manifest':source_manifest,
      'prior_development_log_bytes':old_log.stat().st_size,'prior_development_log_sha256':sha(old_log),
      'reference_linking_gate':'All 80 final results must be EOS-complete, paired and hash-frozen before reference projection.',
      'command':[sys.executable,*sys.argv]}
    dump(HERE/'run_manifest.json',manifest)
    log('test1_dialogue_preflight_passed',encounters=40,min_input_tokens=manifest['min_input_tokens'],max_input_tokens=manifest['max_input_tokens'],
      input_columns=manifest['input_columns_materialized'],reference_read=False,adapter_sha256=EXPECTED_ADAPTER_SHA,
      protocol_sha256=EXPECTED_PROTOCOL_SHA,manifest_path=str(HERE/'run_manifest.json'))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        dump(HERE/'preparation_error.json',{'timestamp':now(),'error':repr(e),'traceback':traceback.format_exc()})
        log('test1_preflight_failed',error=repr(e));raise
