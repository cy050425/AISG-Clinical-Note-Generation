"""CPU-only descriptive analysis of frozen E3-D4-PREFIX-02 outputs; no model imports."""
import json,csv,math,hashlib,statistics
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
R=Path(__file__).resolve().parent
MODELS=['Base','E2-201','E3-201']; EOS={151643,151645}
NEW={'D2N004','D2N063','D2N071','D2N077','D2N080'}
CYCLE={'cycle_start','cycle_mid','cycle_last','second_cycle_start','second_cycle_last'}
def j(n):return json.loads((R/n).read_text())
def jl(n):return [json.loads(l) for l in (R/n).read_text().splitlines()]
def dump(n,v):
 with (R/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (R/n).open('x',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def mean(x):return statistics.mean(x)
inp=j('prepared_inputs.json');audit=j('CPU_audit.json');done=j('forward_completion.json');proto=j('execution_protocol.json')
assert audit['diagnostic_completed'] and audit['artifact_integrity_audit']=='passed'
rows=jl('endpoint_scores.jsonl');views=jl('source_views.jsonl');sm=jl('reference_summary.jsonl');body=jl('reference_body_tokens.jsonl');ev=jl('events.jsonl')
cases=[r['case'] for r in inp['reference']];sources={s['id']:s for s in inp['sources']};idx={(r['scorer'],r['context_sha256']):r for r in rows};refs={(r['scorer'],r['case']):r for r in rows if r['kind']=='reference'};sidx={(s['scorer'],s['case']):s for s in sm}
reference=[]
for c in cases:
 for m in MODELS:
  s=sidx[m,c];r=refs[m,c]
  reference.append({'case':c,'split':s['split'],'new_failure':c in NEW,'scorer':m,'body_tokens':s['body_tokens'],'body_mean_NLL':s['body_NLL_mean_FP64'],'body_sum_NLL':s['body_NLL_sum_FP64'],'EOS_NLL':r['raw_FP64_joint_EOS_NLL'],'EOS_probability':r['raw_FP64_EOS_probability'],'native_EOS':r['native_greedy_EOS'],'native_greedy':r['native_greedy'],'EOS_151645_strict_rank':r['EOS_ranks']['151645'],'native_top_ties':r['native_top_ties'],'context_sha256':r['context_sha256'],'endpoint_file':r['raw_file'],'endpoint_sha256':r['raw_sha256']})
table('reference_comparison.csv',reference)
prefix=[]
for v in views:
 r=idx[v['scorer'],v['context_sha256']]
 with np.load(R/r['raw_file'],allow_pickle=False) as a:x=a['logits_fp32'].astype(np.float64)
 z=float(np.logaddexp.reduce(x));t=v['saved_target'];nll=float(z-x[t])
 prefix.append({**v,'target_NLL_FP64':nll,'target_probability_FP64':math.exp(-nll),'target_strict_rank':1+int(np.count_nonzero(x>x[t])),'native_EOS':r['native_greedy_EOS'],'EOS_probability_FP64':r['raw_FP64_EOS_probability'],'EOS_NLL_FP64':r['raw_FP64_joint_EOS_NLL'],'native_top_ties':r['native_top_ties'],'raw_file':r['raw_file'],'raw_sha256':r['raw_sha256']})
table('prefix_comparison.csv',prefix)
cycles=[]
for sid,s in sources.items():
 if not any(p['label'] in CYCLE for p in s['probes']):continue
 for m in MODELS:
  pp=[p for p in prefix if p['source_id']==sid and p['scorer']==m and p['label'] in CYCLE];assert len(pp)==5
  cycles.append({'case':s['case'],'split':s['split'],'new_failure':s['case'] in NEW,'source_model':s['source_model'],'scorer':m,'positions':';'.join(str(p['k']) for p in pp),'matches':sum(p['matches_saved'] for p in pp),'denominator':5,'native_EOS_count':sum(p['native_EOS'] for p in pp),'mean_target_NLL':mean(p['target_NLL_FP64'] for p in pp),'mean_EOS_NLL':mean(p['EOS_NLL_FP64'] for p in pp)})
table('cycle_comparison.csv',cycles)
ci={(r['case'],r['source_model'],r['scorer']):r for r in cycles}
wide=[]
for c in cases:
 s=sidx['E3-201',c];w={'case':c,'split':s['split'],'new_failure':c in NEW,'body_tokens':s['body_tokens']}
 for m in MODELS:
  a=sidx[m,c];b=refs[m,c]
  w.update({m+'_ref_EOS':b['native_greedy_EOS'],m+'_ref_EOS_NLL':b['raw_FP64_joint_EOS_NLL'],m+'_body_NLL':a['body_NLL_mean_FP64'],m+'_E3cycle_matches':ci[c,'E3-201',m]['matches'] if (c,'E3-201',m) in ci else ''})
 w['delta_EOS_NLL_E3_minus_E2']=w['E3-201_ref_EOS_NLL']-w['E2-201_ref_EOS_NLL'];w['delta_body_NLL_E3_minus_E2']=w['E3-201_body_NLL']-w['E2-201_body_NLL'];w['reference_context_sha256']=refs['E3-201',c]['context_sha256'];wide.append(w)
table('case_comparison.csv',wide)
first=[]
for c in cases:
 for m in MODELS:
  pp=[p for p in prefix if p['case']==c and p['scorer']==m and p['label']=='first_shared_divergence'];assert len(pp)==2 and len({p['context_sha256'] for p in pp})==1
  by={p['source_model']:p for p in pp};a,b=by['E2-201'],by['E3-201']
  first.append({'case':c,'scorer':m,'k':a['k'],'context_sha256':a['context_sha256'],'E2_target':a['saved_target'],'E3_target':b['saved_target'],'native_greedy':a['native_greedy'],'E2_target_probability':a['target_probability_FP64'],'E3_target_probability':b['target_probability_FP64'],'E2_target_NLL':a['target_NLL_FP64'],'E3_target_NLL':b['target_NLL_FP64'],'native_top_ties':a['native_top_ties'],'raw_file':a['raw_file']})
table('first_shared_divergence.csv',first)
term=[p for p in prefix if p['label']=='actual_terminal_EOS'];table('saved_terminal_comparison.csv',term)
groups={}
for g,cs in [('all12',cases),('train3',[c for c in cases if sidx['E2-201',c]['split']=='train']),('valid9',[c for c in cases if sidx['E2-201',c]['split']=='valid']),('new_failure5',[c for c in cases if c in NEW]),('other7',[c for c in cases if c not in NEW])]:
 groups[g]={'cases':cs,'models':{}}
 for m in MODELS:
  ss=[sidx[m,c] for c in cs];rr=[refs[m,c] for c in cs]
  groups[g]['models'][m]={'reference_EOS_count':sum(r['native_greedy_EOS'] for r in rr),'denominator':len(cs),'EOS_NLL_mean':mean(r['raw_FP64_joint_EOS_NLL'] for r in rr),'body_tokens':sum(s['body_tokens'] for s in ss),'body_NLL_token_weighted':sum(s['body_NLL_sum_FP64'] for s in ss)/sum(s['body_tokens'] for s in ss),'body_NLL_case_mean':mean(s['body_NLL_mean_FP64'] for s in ss)}
 ds=[w['delta_body_NLL_E3_minus_E2'] for w in wide if w['case'] in cs];de=[w['delta_EOS_NLL_E3_minus_E2'] for w in wide if w['case'] in cs]
 groups[g]['paired_E3_minus_E2']={'body_case_mean_delta':mean(ds),'body_case_median_delta':statistics.median(ds),'body_increased_count':sum(d>0 for d in ds),'body_decreased_count':sum(d<0 for d in ds),'EOS_NLL_mean_delta':mean(de),'EOS_NLL_increased_count':sum(d>0 for d in de),'EOS_NLL_decreased_count':sum(d<0 for d in de)}
dump('group_summary.json',groups)
new=[w for w in wide if w['new_failure']];other=[w for w in wide if not w['new_failure']]
a={'E2_reference_EOS_5_of_5':sum(w['E2-201_ref_EOS'] for w in new)==5,'E3_reference_nonEOS_at_least3':sum(not w['E3-201_ref_EOS'] for w in new)>=3,'mean_delta_EOS_NLL_at_least_0_5':mean(w['delta_EOS_NLL_E3_minus_E2'] for w in new)>=.5,'other7_new_EOS_loss_at_most1':sum(w['E2-201_ref_EOS'] and not w['E3-201_ref_EOS'] for w in other)<=1}
b={'E3_reference_EOS_5_of_5':sum(w['E3-201_ref_EOS'] for w in new)==5,'E2_matches_at_least4_of5_in_at_least4_cases':sum(w['E2-201_E3cycle_matches']>=4 for w in new)>=4}
classification='A' if all(a.values()) else 'B' if all(b.values()) else 'C'
assert classification=='C'
decision={'experiment_id':'E3-D4-PREFIX-02','operational_result':'completed_and_audited','scientific_classification':classification,'A_conditions':a,'B_conditions':b,'observations':{'new5_E2_reference_EOS':sum(w['E2-201_ref_EOS'] for w in new),'new5_E3_reference_EOS':sum(w['E3-201_ref_EOS'] for w in new),'new5_mean_delta_EOS_NLL':mean(w['delta_EOS_NLL_E3_minus_E2'] for w in new),'other7_new_EOS_loss':sum(w['E2-201_ref_EOS'] and not w['E3-201_ref_EOS'] for w in other),'new5_E2_on_E3cycle_matches':{w['case']:w['E2-201_E3cycle_matches'] for w in new}},'recommended_next_action':'Close current mechanism investigation and document negative/mixed E3 results; maintain E3 nonadoption and historical checkpoint/PAP choices. No further probes, sweeps, training or generation in this scope.','not_claimed':['EOS supervision is causal','Path hypothesis fully confirmed','Free generation escape proven','Generalization or clinical performance improved'],'new_model_calls_for_analysis':0,'criteria_changed_after_results':False}
dump('decision.json',decision)
errors={'endpoint_NLL_max':max(r['diagnostic_NLL_error'] for r in rows),'endpoint_probability_max':max(r['probability_error'] for r in rows),'endpoint_entropy_max':max(r['entropy_error'] for r in rows),'body_NLL_max':max(r['diagnostic_NLL_error'] for r in body),'body_probability_max':max(r['probability_error'] for r in body),'body_entropy_max':max(r['entropy_error'] for r in body),'endpoint_same_FP64_max':audit['max_errors']['same_raw_FP64_path'],'endpoint_native_NLL_difference_max':audit['max_errors']['native_vs_raw_FP64_NLL'],'body_native_NLL_difference_max':max(abs(r['native_target_NLL']-r['raw_FP64_target_NLL']) for r in body),'endpoint_native_raw_argmax_difference_count':sum(r['native_greedy']!=r['raw_greedy'] for r in rows),'endpoint_native_tie_count':sum(r['native_top_ties']>1 for r in rows)}
resources={'model_seconds':done['resources']['elapsed_seconds'],'peak_RSS_GiB':max(e.get('resources',{}).get('peak_RSS_bytes',0) for e in ev)/2**30,'peak_MLX_GiB':max(max(e.get('peak_MLX_bytes',0),e.get('resources',{}).get('peak_MLX_bytes',0)) for e in ev)/2**30,'forward_disk_MiB':done['resources']['disk_bytes']/2**20,'tokens_new_run':done['actual']['prompt_tokens']+done['actual']['forced_tokens'],'tokens_prior_run':2196,'tokens_both_runs':done['actual']['prompt_tokens']+done['actual']['forced_tokens']+2196,'limits_per_run':proto['limits']}
dump('analysis_summary.json',{'at':datetime.now(ZoneInfo('America/New_York')).isoformat(),'decision':decision,'numerical_errors':errors,'resources':resources,'table_rows':{'reference':len(reference),'prefix_views':len(prefix),'cycle':len(cycles),'cases':len(wide),'first_shared_divergence':len(first),'saved_terminal':len(term)},'groups':groups})
print(json.dumps({'decision':decision,'errors':errors,'resources':resources,'groups':groups},ensure_ascii=False,indent=2))
