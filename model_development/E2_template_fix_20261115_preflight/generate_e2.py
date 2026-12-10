"""Optional later generation stage. Requires completed training and selection."""
from common_e2 import *
import argparse,gc,time,statistics
import numpy as np
import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--generate-validation',action='store_true');args=parser.parse_args()
 if not args.generate_validation:parser.error('Explicit --generate-validation required.')
 require_preflight();selection=read(H/'evaluation/selection.json');out=H/'generation';out.mkdir();g=plan()['generation']['generation_parameters']
 tok=tokenizer();ds=datasets(tok);cases=read(H/'case_manifest.json')['cases'];assert len(cases)==23
 for c in cases:
  prompt=ds[c['split']][c['jsonl_row_index_zero_based']]['prompt'];assert hashlib.sha256(prompt.encode()).hexdigest()==c['prompt_sha256'];c['prompt']=prompt
  c['input_ids']=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,return_dict=False);assert len(c['input_ids'])+8192<=16384
 adapters={'E1_fixed134':Path(plan()['baseline']['adapter_path']),'E2_fixed134':H/'evaluation/step_0000134'}
 if selection['selected']['step']!=134:adapters['E2_selected']=Path(selection['selected_adapter_path'])
 expected=read(H/'training_completed.json')['checkpoints']
 assert sha(adapters['E1_fixed134']/'adapters.safetensors')==plan()['baseline']['adapter_sha256']
 assert sha(adapters['E2_fixed134']/'adapters.safetensors')==expected['134']['sha256']
 if 'E2_selected' in adapters:assert sha(adapters['E2_selected']/'adapters.safetensors')==selection['selected']['adapter_sha256']
 rows=[];initial={}
 def attempt(model,tok,arm,c,budget):
  key=f"{c['split']}_{c['jsonl_row_index_zero_based']:03d}_{arm}_{budget}";folder=out/key;folder.mkdir()
  assert tok.apply_chat_template([{'role':'user','content':c['prompt']}],add_generation_prompt=True,return_dict=False)==c['input_ids']
  np.random.seed(0);mx.random.seed(0);ids=[];parts=[];last=None;start=time.perf_counter()
  dump(folder/'request.json',{'case':c,'arm':arm,'budget':budget,'adapter_sha256':sha(adapters[arm]/'adapters.safetensors'),'settings':g})
  with (folder/'raw_output.txt').open('x') as f,(folder/'tokens.jsonl').open('x') as tf:
   for x in stream_generate(model,tok,prompt=c['input_ids'],max_tokens=budget,sampler=make_sampler(temp=g['temperature'],top_p=g['top_p'],top_k=g['top_k'],min_p=g['min_p']),prefill_step_size=g['prefill_step_size'],max_kv_size=None):
    ids.append(int(x.token));parts.append(x.text);f.write(x.text);f.flush();tf.write(json.dumps({'id':int(x.token),'finish_reason':x.finish_reason})+'\n');tf.flush();last=x
  assert last is not None;raw=''.join(parts);assert len(ids)==last.generation_tokens
  eos=last.finish_reason=='stop' and ids[-1] in {151643,151645};assert eos or (last.finish_reason=='length' and len(ids)==budget)
  content=[x for x in ids if x not in {151643,151645}];grams=[tuple(content[i:i+4]) for i in range(max(0,len(content)-3))]
  row={k:c[k] for k in ['split','jsonl_row_index_zero_based','encounter_id','E1_anchor_case']};row.update({'arm':arm,'budget':budget,'EOS':eos,'empty':not raw.strip(),'short_under4tokens':len(content)<4,'output_tokens':len(ids),'finish_reason':last.finish_reason,'terminal_token_id':ids[-1],'rep4':1-len(set(grams))/len(grams) if grams else 0.,'unique_token_ratio':len(set(content))/len(content) if content else 0.,'unexpected_tags':{tag:raw.count(tag) for tag in plan()['metrics']['unexpected_tags']},'seconds':time.perf_counter()-start,'raw_sha256':sha(folder/'raw_output.txt')})
  dump(folder/'result.json',row);rows.append(row);mx.clear_cache();return row
 for arm,path in adapters.items():
  model,tok=load_arm(path);model.eval()
  for c in cases:initial[(c['split'],c['jsonl_row_index_zero_based'],arm)]=attempt(model,tok,arm,c,4096)
  del model,tok;gc.collect();mx.clear_cache()
 dump(out/'initial_results.json',rows.copy());halted=False
 # For a case, rerun both arms of each affected comparison; reuse E1 retry across pairs.
 for c in cases:
  affected=[arm for arm in adapters if arm!='E1_fixed134' and any(not initial[(c['split'],c['jsonl_row_index_zero_based'],x)]['EOS'] for x in ['E1_fixed134',arm])]
  if not affected:continue
  retry=[]
  for arm in ['E1_fixed134',*affected]:
   model,tok=load_arm(adapters[arm]);model.eval();retry.append(attempt(model,tok,arm,c,8192));del model,tok;gc.collect();mx.clear_cache()
  if not all(x['EOS'] for x in retry):halted=True;break
 dump(out/'all_attempts.json',rows)
 selected_arm='E2_selected' if 'E2_selected' in adapters else 'E2_fixed134';control=[x for x in rows if x['arm']=='E1_fixed134' and x['budget']==4096];selected=[x for x in rows if x['arm']==selected_arm and x['budget']==4096]
 gates={'all23_EOS_nonempty_at4096':all(x['EOS'] and not x['empty'] for x in selected),'zero_unexpected_tags':all(not any(x['unexpected_tags'].values()) for x in selected),'valid20_median_rep4_not_higher':statistics.median(x['rep4'] for x in selected if x['split']=='valid')<=statistics.median(x['rep4'] for x in control if x['split']=='valid')}
 dump(out/'completion_status.json',{'initial_attempts':len(initial),'total_attempts':len(rows),'halted_after_incomplete_retry':halted,'engineering_gates':gates,'Test1_used':False,'clinical_evaluation':False});verify_sources()
if __name__=='__main__':main()
