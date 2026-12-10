import json,re,csv,hashlib,statistics
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'test1_v2_20261112_095944_697125'
EOS={151643,151645}
def dump(n,x):
 with (HERE/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def csvout(n,rows):
 with (HERE/n).open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def norm(s):return re.sub(r'\s+',' ',s).strip().casefold()
def words(s):return re.findall(r"\b\w+(?:['’-]\w+)*\b",s.casefold())
def rep(seq,n):
 grams=[tuple(seq[i:i+n]) for i in range(max(0,len(seq)-n+1))]
 return 1-len(set(grams))/len(grams) if grams else None
def units(text):
 # Heuristic sentence-like units: punctuation boundaries or newline; 3+ words, not linguistic parsing.
 return [norm(s) for s in re.split(r'(?<=[.!?])\s+|\n+',text) if len(words(s))>=3]
def headings(text):
 found=[]
 for ln,line in enumerate(text.splitlines(),1):
  s=re.sub(r'^\s*(?:#{1,6}\s*|\*\*|[-*]\s*)','',line).replace('**','').strip()
  m=re.match(r'([A-Z][A-Z /&()\-]{2,55}):?(?:\s|$)',s)
  if m:
   h=m.group(1).strip(' :')
   if len(h.split())<=8 and (s==h or s.startswith(h+':')):found.append((h,ln))
 return found
rows=[json.loads(s) for s in (SRC/'all_attempts.jsonl').read_text().splitlines()]
metrics=[];evidence={}
for row in rows:
 raw=json.loads(Path(row['raw_result_path']).read_text());txt=row['generated_note'];ids=raw['output_token_ids_including_terminal']
 assert hashlib.sha256(txt.encode()).hexdigest()==row['generated_note_sha256']
 assert txt==raw['generated_note']==Path(row['raw_result_path']).with_name('generated_note.txt').read_text()
 tokens=ids[:-1] if ids[-1] in EOS else ids
 assert len(tokens)==row['output_tokens']
 w=words(txt);s=units(txt);paras=[norm(p) for p in re.split(r'\n\s*\n',txt) if len(words(p))>=3]
 sc=Counter(s);pc=Counter(paras);hs=headings(txt);hc=Counter(h for h,_ in hs)
 m={k:row[k] for k in ['encounter_id','model_arm','attempt','input_tokens','output_tokens','finish_reason','elapsed_seconds','max_output_tokens','generated_note_sha256','raw_result_path']}
 m.update(chars=len(txt),word_count=len(w),unique_token_ratio=len(set(tokens))/len(tokens),unique_word_ratio=len(set(w))/len(w),
  token_rep4=rep(tokens,4),token_rep10=rep(tokens,10),word_rep4=rep(w,4),word_rep10=rep(w,10),
  first512_token_rep4=rep(tokens[:512],4),last512_token_rep4=rep(tokens[-512:],4),first512_unique_token_ratio=len(set(tokens[:512]))/len(tokens[:512]),
  sentence_units=len(s),duplicate_sentence_ratio=1-len(sc)/len(s) if s else 0,max_sentence_occurrences=max(sc.values(),default=0),
  paragraph_units=len(paras),duplicate_paragraph_ratio=1-len(pc)/len(paras) if paras else 0,max_paragraph_occurrences=max(pc.values(),default=0),
  section_header_count=len(hs),repeated_header_occurrences=sum(v-1 for v in hc.values()),max_header_occurrences=max(hc.values(),default=0),header_counts_json=json.dumps(hc),
  eos_token_count=sum(t in EOS for t in ids),input_truncated=row['input_truncated'],output_truncated=row['output_truncated'])
 metrics.append(m)
 key=f"{row['encounter_id']}/{row['model_arm']}/attempt_{row['attempt']}"
 evidence[key]={'first_1800_chars':txt[:1800],'last_1800_chars':txt[-1800:],
  'repeated_sentence_units':[{'count':n,'text':s} for s,n in sc.most_common(8) if n>1],
  'repeated_paragraphs':[{'count':n,'text':s} for s,n in pc.most_common(5) if n>1], 'headers':hs,
  'unique_paragraphs_in_order':list(dict.fromkeys(paras))}
csvout('all_completed_attempt_metrics.csv',metrics);dump('text_evidence.json',evidence)
initial=[m for m in metrics if m['attempt']==1];csvout('initial_80_metrics.csv',initial)
failed=[m for m in initial if m['model_arm']=='fine_tuned' and m['finish_reason']=='length'];assert len(failed)==11
pairs=[]
for f in failed:
 b=next(m for m in initial if m['encounter_id']==f['encounter_id'] and m['model_arm']=='base')
 rr=next((m for m in metrics if m['encounter_id']==f['encounter_id'] and m['model_arm']=='fine_tuned' and m['attempt']==2),None)
 er=SRC/'attempts'/'fine_tuned'/f"{f['encounter_id']}_attempt_02"/'error.json'
 p={'encounter_id':f['encounter_id'],'input_tokens':f['input_tokens']}
 for arm,m in [('base',b),('fine_tuned',f)]:
  p.update({arm+'_'+k:m[k] for k in ['output_tokens','finish_reason','chars','word_count','unique_token_ratio','token_rep4','word_rep4','duplicate_sentence_ratio','duplicate_paragraph_ratio','max_sentence_occurrences','max_paragraph_occurrences','header_counts_json','first512_token_rep4','last512_token_rep4']})
 p.update(retry_status=rr['finish_reason'] if rr else ('interrupted' if er.exists() else 'not_attempted'),retry_tokens=rr['output_tokens'] if rr else (len(json.loads(er.read_text())['partial_output_tokens']) if er.exists() else None))
 pairs.append(p)
csvout('failed_encounter_metrics.csv',pairs)
summary={}
for name,group in [('base_all40',[m for m in initial if m['model_arm']=='base']),('ft_eos29',[m for m in initial if m['model_arm']=='fine_tuned' and m['finish_reason']=='stop']),('ft_length11',failed),('base_matched11',[m for m in initial if m['model_arm']=='base' and m['encounter_id'] in {f['encounter_id'] for f in failed}])]:
 summary[name]={'n':len(group),'metrics':{k:{'min':min(m[k] for m in group),'median':statistics.median(m[k] for m in group),'max':max(m[k] for m in group)} for k in ['input_tokens','output_tokens','unique_token_ratio','token_rep4','word_rep4','duplicate_sentence_ratio','duplicate_paragraph_ratio','first512_token_rep4','last512_token_rep4']}}
dump('group_summary.json',summary)
curve=[]
for row in rows:
 if row['encounter_id']=='D2N088' and row['model_arm']=='fine_tuned':
  ids=json.loads(Path(row['raw_result_path']).read_text())['output_token_ids_including_terminal']
  for end in range(512,len(ids)+1,512):
   chunk=ids[end-512:end];prefix=ids[:end]
   curve.append({'attempt':row['attempt'],'ending_token':end,'window_rep4':rep(chunk,4),'window_rep10':rep(chunk,10),'window_unique_token_ratio':len(set(chunk))/512,'cumulative_rep4':rep(prefix,4),'cumulative_unique_token_ratio':len(set(prefix))/end})
csvout('D2N088_repetition_by_512_tokens.csv',curve)
print(json.dumps({'failed_pairs':pairs,'summary':summary},ensure_ascii=False,indent=2))
