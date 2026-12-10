from common_e1 import *
import mlx.core as mx
mx.set_default_device(mx.cpu)
from mlx_lm.utils import load_tokenizer,load_config
from mlx_lm.tuner.datasets import CompletionsDataset
from mlx_lm.tuner.trainer import iterate_batches
p=protocol();tok=load_tokenizer(Path(p['model_path']),{'local_files_only':True},eos_token_ids=load_config(Path(p['model_path']))['eos_token_id'])
probes=json.loads((H/'stability_inputs.json').read_text());out=[]
for split in ['train','valid']:
 rows=[json.loads(l) for l in (Path(p['data_directory'])/(split+'.jsonl')).read_text().splitlines()]
 ds=CompletionsDataset(rows,tok,'prompt','completion',True)
 for probe in [x for x in probes if x['split']==split]:
  row=next(r for r in rows if r['prompt']==probe['prompt']);ids,offset=ds.process(row)
  assert tok.apply_chat_template([{'role':'user','content':probe['prompt']}],add_generation_prompt=True,return_dict=False)==probe['input_ids']==ids[:offset]
  batch,_=next(iterate_batches([(ids,offset)],1,6144,seed=0));seq=batch[0].tolist();L=len(ids)
  for j in sorted(set(range(offset-3,offset+6))|set(range(L-5,min(L+4,len(seq))))):
   out.append({'split':split,'encounter_id':probe['encounter_id'],'target_original_index':j,'logits_time_index':j-1,'token_id':seq[j],'token_text':tok.decode([seq[j]]),'region':'prompt' if j<offset else 'padding' if j>=L else 'EOS' if seq[j] in tok.eos_token_ids else 'assistant/template','old_mask':offset<=j<=L,'corrected_mask':offset<=j<L,'full_length':L,'prompt_offset':offset})
csvout(H/'token_boundary_examples.csv',out)
dump(H/'token_boundary_verification.json',{'verified_at':now(),'case_count':6,'rows':len(out),'all_generation_prefixes_equal':True,'padding_token_id_from_batch':0,'padding_token_id_decode':tok.decode([0]),'EOS_ids':sorted(tok.eos_token_ids),'note':'Actual EOS and trailing chat-template newline remain supervised; padding has mask false. Padding token ID 0 is an ordinary vocabulary token, not tokenizer.pad_token_id.'})
log('E1_boundary_examples_verified',case_count=6,rows=len(out),generation_prefix_equal=True,original_sources_modified=False)
