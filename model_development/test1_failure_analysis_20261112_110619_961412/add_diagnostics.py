import json,csv,re,hashlib,statistics
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent;SRC=HERE.parent/'test1_v2_20261112_095944_697125'
def out(n,x):
 with (HERE/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def rep(t,n):
 g=[tuple(t[i:i+n]) for i in range(len(t)-n+1)];return 1-len(set(g))/len(g)
rows=[json.loads(l) for l in (SRC/'all_attempts.jsonl').read_text().splitlines()]
initial={(r['encounter_id'],r['model_arm']):r for r in rows if r['attempt']==1}
failed=[r for r in initial.values() if r['model_arm']=='fine_tuned' and r['finish_reason']=='length'];details=[];matched=[]
for r in failed:
 raw=json.loads(Path(r['raw_result_path']).read_text());ids=raw['output_token_ids_including_terminal'];txt=r['generated_note']
 period=None;start=None
 for p in range(1,513):
  if all(ids[i]==ids[i-p] for i in range(len(ids)-2048+p,len(ids))):
   period=p;i=len(ids)-p-1
   while i>=0 and ids[i]==ids[i+p]:i-=1
   start=i+1;break
 b=initial[r['encounter_id'],'base'];bi=json.loads(Path(b['raw_result_path']).read_text())['output_token_ids_including_terminal'][:-1];k=min(512,len(bi),len(ids))
 matched.append({'encounter_id':r['encounter_id'],'matched_prefix_tokens':k,'base_rep4':rep(bi[:k],4),'fine_tuned_rep4':rep(ids[:k],4)})
 details.append({'encounter_id':r['encounter_id'],'exact_tail_period_tokens':period,'periodic_suffix_start_token_1based':start+1 if start is not None else None,'periodic_suffix_tokens':len(ids)-start if start is not None else None,'source_result_path':r['raw_result_path']})
out('exact_tail_periodicity.json',details);out('length_matched_prefix_comparison.json',{'pairs':matched,'base_median':statistics.median(r['base_rep4'] for r in matched),'fine_tuned_median':statistics.median(r['fine_tuned_rep4'] for r in matched)})
a=json.loads((SRC/'attempts/fine_tuned/D2N088_attempt_01/result.json').read_text());b=json.loads((SRC/'attempts/fine_tuned/D2N088_attempt_02/result.json').read_text())
d={'prefix_4096_ids_identical':a['output_token_ids_including_terminal']==b['output_token_ids_including_terminal'][:4096],'unique_ids_4096':len(set(a['output_token_ids_including_terminal'])),'unique_ids_8192':len(set(b['output_token_ids_including_terminal'])),'new_token_types_after4096':sorted(set(b['output_token_ids_including_terminal'][4096:])-set(a['output_token_ids_including_terminal'])),'retry_chars':len(b['generated_note']),'first_repeat_phrase_char_offset':a['generated_note'].find('He is doing well with his depression.'),'retry_eos_count':sum(t in (151643,151645) for t in b['output_token_ids_including_terminal'])}
out('D2N088_extension_checks.json',d)
e=json.loads((SRC/'attempts/fine_tuned/D2N093_attempt_02/error.json').read_text());ids=e['partial_output_tokens'];out('interrupted_attempt_metrics.json',{'encounter_id':'D2N093','attempt':2,'status':'interrupted_by_protocol_halt_not_length_failure_at8192','tokens':len(ids),'chars':len(e['partial_output_text']),'token_rep4':rep(ids,4),'token_rep10':rep(ids,10),'unique_token_ratio':len(set(ids))/len(ids),'first1605_ids_match_initial':ids==json.loads(Path(initial['D2N093','fine_tuned']['raw_result_path']).read_text())['output_token_ids_including_terminal'][:len(ids)]})
# Technical source files and already-recorded preflight only. No dataset files opened.
P=HERE.parent/'protocol_v2_20261112';site=Path(__import__('importlib').util.find_spec('mlx_lm').origin).parent
files=[SRC/'generate_test1.py',P/'prepare_protocol_data.py',P/'run_planned_training.py',P/'main_training_plan.yaml',P/'execution_preflight_20261112_030932_563691/preflight.json',site/'tuner/datasets.py',site/'tuner/trainer.py',site/'tuner/utils.py',site/'utils.py',site/'generate.py',site/'sample_utils.py']
out('technical_source_hashes.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
ser=json.loads((HERE/'serialization_audit.json').read_text());target=ser['assistant_target_ids'];L=len(target)+9;offset=9;padlen=1+32*((L+31)//32);batch=[-1]*offset+target+[0]*(padlen-L)
selected=[{'target_index':s,'token_id':batch[s]} for s in range(1,padlen) if s>=offset and s<=L]
out('mask_boundary_static_probe.json',{'method':'Reproduce the installed default_loss index predicate on synthetic IDs; no MLX model/forward/loss evaluation','sequence_length':L,'offset':offset,'padded_length':padlen,'selected_targets':selected,'eos_supervised':any(t['token_id']==151645 for t in selected),'first_padding_target_included':any(t['target_index']==L and t['token_id']==0 for t in selected),'interpretation':'For padded batches, steps <= length includes the first padding target after the real last token. EOS remains supervised. This static boundary finding does not establish a causal role in repetition.'})
print(json.dumps({'periods':details,'D2N088':d,'matched_prefix_medians':{'base':statistics.median(r['base_rep4'] for r in matched),'ft':statistics.median(r['fine_tuned_rep4'] for r in matched)}},indent=2))
