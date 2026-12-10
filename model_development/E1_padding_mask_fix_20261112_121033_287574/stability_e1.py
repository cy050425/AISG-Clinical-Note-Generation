from common_e1 import *
import gc, time, re
from collections import Counter
import numpy as np
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

OUT=H/'stability'
def repetition(text,tokens,eos):
 ids=[x for x in tokens if x not in eos]
 grams=[tuple(ids[i:i+4]) for i in range(max(0,len(ids)-3))]
 norm=lambda s:re.sub(r'\s+',' ',s).strip().casefold()
 sentences=[norm(s) for s in re.split(r'(?<=[.!?])\s+|\n+',text) if norm(s)]
 paragraphs=[norm(s) for s in re.split(r'\n\s*\n',text) if norm(s)]
 sc,pc=Counter(sentences),Counter(paragraphs)
 return {'rep4':1-len(set(grams))/len(grams) if grams else 0.0,
  'unique_token_ratio':len(set(ids))/len(ids) if ids else 0.0,'content_token_count':len(ids),
  'sentence_count':len(sentences),'duplicate_sentence_ratio':1-len(sc)/len(sentences) if sentences else 0.0,
  'paragraph_count':len(paragraphs),'duplicate_paragraph_ratio':1-len(pc)/len(paragraphs) if paragraphs else 0.0,
  'repeated_sentence_types':sum(v>1 for v in sc.values()),'repeated_paragraph_types':sum(v>1 for v in pc.values()),
  'tool_call_close_count':text.count('</tool_call>'),
  'repeated_sentences':[{'normalized_text':k,'count':v} for k,v in sc.items() if v>1],
  'repeated_paragraphs':[{'normalized_text':k,'count':v} for k,v in pc.items() if v>1]}

def main():
 verify();selection=json.loads((H/'evaluation/selection.json').read_text());p=protocol();g=p['generation']
 cases=json.loads((H/'stability_inputs.json').read_text());assert len(cases)==6
 OUT.mkdir();(OUT/'attempts').mkdir()
 adapters={'E0':E0_ADAPTER,'E1':Path(selection['selected_adapter_path'])}
 assert sha(adapters['E1']/'adapters.safetensors')==selection['selected_adapter_sha256']
 plan={'created_at':now(),'command':[sys.executable,*sys.argv],'script_sha256':sha(__file__),'case_manifest_sha256':sha(H/'stability_inputs.json'),'protocol_sha256':sha(P/'generation_protocol.json'),'protocol':p,'adapters':{k:{'path':str(v),'sha256':sha(v/'adapters.safetensors')} for k,v in adapters.items()},'cases':[{k:v for k,v in c.items() if k not in {'prompt','input_ids'}} for c in cases],'selection_before_any_E1_training':True,'clinical_evaluation':False,'test1_accessed':False,'metrics_definition':{'rep4':'1 - unique contiguous token 4-grams / all contiguous token 4-grams; excludes EOS','unique_token_ratio':'unique token IDs / generated token IDs excluding EOS','sentences':'split after .!? followed by whitespace or at newline; exact normalized duplicate fraction','paragraphs':'blank-line-separated exact normalized duplicate fraction','normalization':'whitespace collapse + casefold; raw generation never edited','limitations':'Lexical repetition is not a clinical error or severity judgment.'}}
 dump(OUT/'execution_manifest.json',plan);log('E1_stability_started',case_manifest_sha256=plan['case_manifest_sha256'],protocol_sha256=plan['protocol_sha256'],cases=plan['cases'])
 rows=[];initial={};latest={}
 def load_arm(arm):
  model,tok=load(p['model_path'],adapter_path=str(adapters[arm]),tokenizer_config={'local_files_only':True,'trust_remote_code':False});model.eval()
  assert set(tok.eos_token_ids)==set(g['eos_token_ids'])
  return model,tok
 def generate_one(model,tok,arm,c,budget):
  # Frozen token IDs were prepared before any model generation.
  ids=c['input_ids'];assert len(ids)==c['input_tokens'] and len(ids)+budget<=p['operational_context_budget']
  messages=[{'role':'user','content':c['prompt']}]
  assert tok.apply_chat_template(messages,add_generation_prompt=True,return_dict=False)==ids
  rendered=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
  key=f"{c['split']}_{c['encounter_id']}_{arm}_{budget}"
  folder=OUT/'attempts'/key;folder.mkdir()
  dump(folder/'request.json',{'split':c['split'],'encounter_id':c['encounter_id'],'arm':arm,'max_output_tokens':budget,'seed':0,'input_tokens':len(ids),'input_ids':ids,'user_prompt':c['prompt'],'rendered_prompt':rendered,'dialogue_sha256':c['dialogue_sha256'],'protocol_sha256':plan['protocol_sha256'],'adapter_sha256':plan['adapters'][arm]['sha256']})
  np.random.seed(0);mx.random.seed(0)
  tokens=[];segments=[];start=time.perf_counter();last=None
  with (folder/'raw_output.txt').open('x',encoding='utf-8') as textfile,(folder/'token_stream.jsonl').open('x') as tokenfile:
   for r in stream_generate(model,tok,prompt=ids,max_tokens=budget,sampler=make_sampler(temp=g['temperature'],top_p=g['top_p'],top_k=g['top_k'],min_p=g['min_p']),prefill_step_size=g['prefill_step_size'],max_kv_size=g['max_kv_size']):
    last=r;tokens.append(int(r.token));segments.append(r.text);textfile.write(r.text);textfile.flush()
    tokenfile.write(json.dumps({'index':len(tokens)-1,'id':int(r.token),'finish_reason':r.finish_reason})+'\n');tokenfile.flush()
  assert last is not None and len(tokens)==last.generation_tokens and last.prompt_tokens==len(ids)
  raw=''.join(segments);assert raw==(folder/'raw_output.txt').read_text()
  eos=last.finish_reason=='stop' and tokens[-1] in tok.eos_token_ids
  assert eos or (last.finish_reason=='length' and len(tokens)==budget)
  m=repetition(raw,tokens,tok.eos_token_ids)
  row={'split':c['split'],'encounter_id':c['encounter_id'],'dataset':c['dataset'],'arm':arm,'budget':budget,'input_tokens':len(ids),'output_tokens':len(tokens),'finish_reason':last.finish_reason,'eos_completed':eos,'final_token_id':tokens[-1],'output_limit_reached':last.finish_reason=='length','seconds':time.perf_counter()-start,'adapter_sha256':plan['adapters'][arm]['sha256'],'raw_output_path':str(folder/'raw_output.txt'),'raw_output_sha256':sha(folder/'raw_output.txt'),**{k:v for k,v in m.items() if not isinstance(v,list)}}
  dump(folder/'result.json',{'summary':row,'tokens':tokens,'raw_output':raw,'repetition_details':m});rows.append(row);latest[(c['encounter_id'],arm)]=row
  log('E1_stability_attempt_completed',**row);mx.clear_cache();return row
 for arm in ['E0','E1']:
  model,tok=load_arm(arm)
  for c in cases:initial[(c['encounter_id'],arm)]=generate_one(model,tok,arm,c,4096)
  del model,tok;gc.collect();mx.clear_cache()
 csvout(OUT/'initial_comparison.csv',rows)
 retry_cases=[c for c in cases if any(not initial[(c['encounter_id'],a)]['eos_completed'] for a in ['E0','E1'])]
 halted=False
 for c in retry_cases:
  pair=[]
  for arm in ['E0','E1']:
   model,tok=load_arm(arm);pair.append(generate_one(model,tok,arm,c,8192));del model,tok;gc.collect();mx.clear_cache()
  if not all(r['eos_completed'] for r in pair):halted=True;break
 csvout(OUT/'all_attempt_metrics.csv',rows)
 csvout(OUT/'latest_comparison.csv',[latest[(c['encounter_id'],a)] for c in cases for a in ['E0','E1']])
 summary={'completed_at':now(),'initial_attempts':12,'total_attempts':len(rows),'retry_encounters_required':[c['encounter_id'] for c in retry_cases],'halted_after_8192_incomplete':halted,'unattempted_retries':[c['encounter_id'] for c in retry_cases if (latest[(c['encounter_id'],'E0')]['budget']!=8192)],'initial_EOS_counts':{a:sum(initial[(c['encounter_id'],a)]['eos_completed'] for c in cases) for a in ['E0','E1']},'case_count_per_arm':6,'protocol_changed':False,'test1_accessed':False,'clinical_evaluation':False}
 verify();dump(OUT/'completion_status.json',summary);log('E1_stability_finished',**summary)

if __name__=='__main__':
 try:main()
 except BaseException as e:
  OUT.mkdir(exist_ok=True);dump(OUT/'error.json',{'timestamp':now(),'error':repr(e),'traceback':traceback.format_exc()});log('E1_stability_error',error=repr(e),automatic_configuration_change=False);raise
