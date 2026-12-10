"""Read original Test1 reference notes only after all 80 generations are frozen."""
import traceback
import pyarrow as pa
import pyarrow.csv as pacsv
from common import *

def main():
    freeze_path=HERE/'generated_results_frozen.json'
    freeze=json.loads(freeze_path.read_text())
    assert freeze['final_results']==80 and freeze['all_eos_completed'] and freeze['reference_read'] is False
    assert not (HERE/'generation_error.json').exists()
    for relative,digest in freeze['files'].items():assert sha(HERE/relative)==digest,relative
    manifest=json.loads((HERE/'run_manifest.json').read_text())
    inputs=read_jsonl(HERE/'inputs_dialogue_only.jsonl');final=read_jsonl(HERE/'final_generations.jsonl')
    assert len(final)==80 and len(inputs)==40
    expected={(i['encounter_id'],arm) for i in inputs for arm in ('base','fine_tuned')}
    assert {(r['encounter_id'],r['model_arm']) for r in final}==expected
    assert all(r['eos_completed'] and not r['input_truncated'] and not r['output_truncated'] for r in final)
    source=Path(manifest['source_csv']);assert sha(source)==manifest['source_csv_sha256']
    # This event and all reference reads occur strictly after the generation freeze.
    started=now()
    assert datetime.fromisoformat(started)>datetime.fromisoformat(freeze['frozen_at'])
    log('test1_reference_linking_started',freeze_sha256=sha(freeze_path),generated_results_already_frozen=True,reference_read_begins_now=True)
    table=pacsv.read_csv(source,parse_options=pacsv.ParseOptions(newlines_in_values=True),
      convert_options=pacsv.ConvertOptions(include_columns=['encounter_id','dialogue','note'],
      column_types={'encounter_id':pa.string(),'dialogue':pa.string(),'note':pa.string()},strings_can_be_null=False))
    references=table.to_pylist();assert len(references)==40
    by_id={r['encounter_id']:r for r in references};assert len(by_id)==40 and set(by_id)==set(manifest['encounter_ids'])
    raw_references=[]
    for i in inputs:
        ref=by_id[i['encounter_id']]
        assert ref['dialogue']==i['dialogue'] and text_sha(ref['dialogue'])==i['dialogue_sha256']
        assert ref['note'].strip(),'Empty reference'
        raw_references.append({'encounter_id':i['encounter_id'],'dialogue_sha256':i['dialogue_sha256'],
          'original_reference_note':ref['note'],'reference_note_sha256':text_sha(ref['note']),
          'reference_label':'Original ACI-Bench Human Reference Note','expert_review_status':'not_verified'})
    jsonl(HERE/'original_references.jsonl',raw_references);csv_write(HERE/'original_references.csv',raw_references)
    with (HERE/'paired_comparison.csv').open(encoding='utf-8',newline='') as f:pairs=list(csv.DictReader(f))
    assert len(pairs)==40 and [r['encounter_id'] for r in pairs]==manifest['encounter_ids']
    refs={r['encounter_id']:r for r in raw_references}
    evaluation=[]
    for pair in pairs:
        ref=refs[pair['encounter_id']]
        assert pair['dialogue_sha256']==ref['dialogue_sha256']
        assert text_sha(pair['base_generated_note'])==pair['base_note_sha256']
        assert text_sha(pair['fine_tuned_generated_note'])==pair['fine_tuned_note_sha256']
        evaluation.append({**pair,**{k:v for k,v in ref.items() if k not in ('encounter_id','dialogue_sha256')}})
    csv_write(HERE/'evaluation_with_original_reference.csv',evaluation)
    for relative,digest in freeze['files'].items():assert sha(HERE/relative)==digest,'Generated result changed during reference join: '+relative
    assert sha(source)==manifest['source_csv_sha256']
    for file,digest in manifest['protected_files'].items():assert sha(file)==digest
    # Independently reopen all requested CSVs and verify row identities and exact text.
    checks={}
    final_by_pair={(r['encounter_id'],r['model_arm']):r for r in final}
    for filename in ('base_generations.csv','fine_tuned_generations.csv','paired_comparison.csv','original_references.csv','evaluation_with_original_reference.csv'):
        with (HERE/filename).open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
        assert len(rows)==40 and len({r['encounter_id'] for r in rows})==40
        assert set(r['encounter_id'] for r in rows)==set(manifest['encounter_ids'])
        for row in rows:
            eid=row['encounter_id']
            if 'model_arm' in row:
                r=final_by_pair[(eid,row['model_arm'])];assert row['generated_note']==r['generated_note']
            if 'base_generated_note' in row:
                assert row['base_generated_note']==final_by_pair[(eid,'base')]['generated_note']
                assert row['fine_tuned_generated_note']==final_by_pair[(eid,'fine_tuned')]['generated_note']
            if 'original_reference_note' in row:assert row['original_reference_note']==by_id[eid]['note']
        checks[filename]={'rows':40,'unique_ids':40,'all_ids_match':True,'sha256':sha(HERE/filename)}
    report={'completed_at':now(),'generation_frozen_at':freeze['frozen_at'],'reference_read_started_at':started,
      'reference_read_after_freeze':True,'final_notes':80,'base_success':40,'fine_tuned_success':40,
      'missing_encounters':[],'duplicate_final_keys':0,'input_truncations':0,'final_output_truncations':0,
      'total_generation_attempts':freeze['total_attempts'],'length_limit_attempts':freeze['length_limit_attempts'],
      'paired_retry_encounters':freeze['paired_retry_encounters'],'all_final_results_eos_completed':True,
      'csv_checks':checks,'reference_label':'Original ACI-Bench Human Reference Note','expert_review_status':'not_verified',
      'outputs_edited_to_match_reference':False,'checkpoint_reselected':False,'additional_training':False,
      'clinical_codebook_evaluation_started':False,'errors':[],
      'generation_script_sha256':sha(HERE/'generate_test1.py'),'reference_join_script_sha256':sha(__file__),
      'command':[sys.executable,*sys.argv]}
    dump(HERE/'generation_and_linkage_validation.json',report)
    log('test1_reference_linking_completed',report_path=str(HERE/'generation_and_linkage_validation.json'),
      encounters=40,generated_notes=80,all_ids_match=True,reference_label=report['reference_label'],expert_review_status='not_verified',clinical_scoring_performed=False)
    print(json.dumps({k:v for k,v in report.items() if k!='csv_checks'},ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        dump(HERE/'reference_linking_error.json',{'timestamp':now(),'error':repr(e),'traceback':traceback.format_exc()})
        log('test1_reference_linking_failed',error=repr(e));raise
