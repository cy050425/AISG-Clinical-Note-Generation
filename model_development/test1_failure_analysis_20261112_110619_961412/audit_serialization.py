import os,json,hashlib,struct
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
from transformers import AutoTokenizer
HERE=Path(__file__).resolve().parent;SRC=HERE.parent/'test1_v2_20261112_095944_697125'
c=json.loads((SRC/'effective_protocol.json').read_text());m=json.loads((SRC/'model_and_execution_manifest.json').read_text())
tok=AutoTokenizer.from_pretrained(c['model_path'],local_files_only=True,trust_remote_code=False)
messages=[{'role':'user','content':'FORMAT_AUDIT_USER'}]
p=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
f=tok.apply_chat_template(messages+[{'role':'assistant','content':'FORMAT_AUDIT_NOTE'}],tokenize=False)
pids=tok.apply_chat_template(messages,add_generation_prompt=True,return_dict=False)
fids=tok.apply_chat_template(messages+[{'role':'assistant','content':'FORMAT_AUDIT_NOTE'}],return_dict=False)
records=[json.loads(s) for s in (SRC/'all_attempts.jsonl').read_text().splitlines()]
checks=[];mismatches=[]
for r in records:
 raw=json.loads(Path(r['raw_result_path']).read_text());ids=raw['output_token_ids_including_terminal'];body=ids[:-1] if ids[-1] in c['generation']['eos_token_ids'] else ids
 decoded=tok.decode(body,skip_special_tokens=False,clean_up_tokenization_spaces=False)
 if decoded!=r['generated_note']:mismatches.append({'encounter_id':r['encounter_id'],'arm':r['model_arm'],'attempt':r['attempt'],'first120_decoded':decoded[:120],'first120_saved':r['generated_note'][:120]})
 checks.append({'encounter_id':r['encounter_id'],'model_arm':r['model_arm'],'attempt':r['attempt'],'prefix_tool_close_count':r['generated_note'][:100].count('</tool_call>'),'think_close_count':r['generated_note'].count('</think>'),'eos_ids_seen':[i for i in ids if i in (151643,151645)],'first12_ids':ids[:12],'first12_decoded':tok.decode(ids[:12],skip_special_tokens=False),'raw_decode_matches':decoded==r['generated_note']})
ad=Path(m['adapter_path'])/'adapters.safetensors'
with ad.open('rb') as fp:
 size=struct.unpack('<Q',fp.read(8))[0];header=json.loads(fp.read(size))
keys=[k for k in header if k!='__metadata__']
shapes={k:header[k]['shape'] for k in keys}
result={'synthetic_probe_only':True,'no_model_loaded_no_forward_no_generation':True,'actual_chat_template_sha256':hashlib.sha256(tok.chat_template.encode()).hexdigest(),'template_file_sha256':hashlib.sha256((Path(c['model_path'])/'chat_template.jinja').read_bytes()).hexdigest(),'tokenizer_eos_token_id':tok.eos_token_id,'synthetic_inference_rendered':p,'synthetic_training_rendered':f,'training_has_inference_prefix':fids[:len(pids)]==pids,'assistant_target_ids':fids[len(pids):],'assistant_target_decoded':tok.decode(fids[len(pids):],skip_special_tokens=False),'special_token_map':{s:tok.convert_tokens_to_ids(s) for s in ['<|im_end|>','<|endoftext|>','<think>','</think>','<tool_call>','</tool_call>']},'decoded_mismatches':mismatches,'output_checks':checks,'adapter_sha256':hashlib.sha256(ad.read_bytes()).hexdigest(),'adapter_tensor_count':len(keys),'adapter_layers':sorted({int(k.split('.')[2]) for k in keys if k.startswith('model.layers.')}),'adapter_key_shape_examples':dict(list(shapes.items())[:6])}
with (HERE/'serialization_audit.json').open('x') as fp:json.dump(result,fp,ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in result.items() if k!='output_checks'},ensure_ascii=False,indent=2))
print('PREFIX_COUNTS', {a:[sum(x['prefix_tool_close_count']>0 for x in checks if x['model_arm']==a and x['attempt']==1),sum(x['raw_decode_matches'] for x in checks if x['model_arm']==a and x['attempt']==1)] for a in ['base','fine_tuned']})
