"""Pure CPU verification of stored vectors. No model/runner dependencies."""
import math
from pathlib import Path
EOS=[151643,151645]

def exact(a,b,label):
 if a!=b:raise AssertionError((label,a,b))

def verify_vector(row,path,require_fixed,fixed_ids=None,pair=None):
 import numpy as np
 errors={'NLL_absolute':0.0,'probability_relative_nonunderflow':0.0,'probability_absolute':0.0,'entropy_absolute':0.0,'probability_sum_absolute':0.0}
 def near(a,b,label,atol=3e-5,rtol=0.0):
  delta=abs(float(a)-float(b))
  if not math.isfinite(float(a)) or delta>atol+rtol*abs(float(b)):raise AssertionError((label,a,float(b),atol,rtol))
  return delta
 def probability(a,b,label):
  delta=near(a,b,label,atol=1e-44,rtol=5e-5);relative=delta/abs(float(b)) if b>1e-37 else 0.0;errors['probability_absolute']=max(errors['probability_absolute'],delta);errors['probability_relative_nonunderflow']=max(errors['probability_relative_nonunderflow'],relative)
 def nll(a,b,label):
  delta=near(a,b,label);errors['NLL_absolute']=max(errors['NLL_absolute'],delta);return delta
 with np.load(Path(path),allow_pickle=False) as z:
  exact(set(z.files),{'logits_fp32','native_logprobs_fp32'},'raw vector arrays');raw=z['logits_fp32'];native=z['native_logprobs_fp32'];exact(str(raw.dtype),'float32','raw storage dtype');exact(str(native.dtype),'float32','native storage dtype');exact(raw.shape,native.shape,'vector shape');exact(raw.ndim,1,'vector dimension');assert raw.size>max(EOS) and np.isfinite(raw).all() and np.isfinite(native).all()
  if 'bfloat16' in row['logits_dtype']:assert np.all((raw.view(np.uint32)&65535)==0) and np.all((native.view(np.uint32)&65535)==0),'BF16 representability'
  elif 'float16' in row['logits_dtype']:assert np.array_equal(raw,raw.astype(np.float16).astype(np.float32)) and np.array_equal(native,native.astype(np.float16).astype(np.float32))
  a=raw.astype(np.float64);maximum=float(a.max());lse=maximum+math.log(float(np.exp(a-maximum).sum(dtype=np.float64)));lp=a-lse;probs=np.exp(lp);target=row['target_id'];rawid=int(raw.argmax());nativeid=int(native.argmax())
  exact(row['native_greedy_id'],nativeid,'native argmax');exact(row['raw_argmax_id'],rawid,'raw argmax');exact(row['matches_saved_native'],nativeid==target,'saved native match');exact(row['native_greedy_is_EOS'],nativeid in EOS,'native EOS');exact(row['target_rank'],int(np.count_nonzero(a>a[target]))+1,'target strict rank');exact(row['raw_top_tie_count'],int(np.count_nonzero(a==maximum)),'raw ties');exact(row['native_top_tie_count'],int(np.count_nonzero(native==native.max())),'native ties');exact(row['raw_native_argmax_disagree'],rawid!=nativeid,'raw/native difference')
  top=row['top_k'];exact(len(top),8,'top8 count');exact(len({x['id'] for x in top}),8,'top8 unique');topvalues=[float(a[x['id']]) for x in top];exact(topvalues,sorted(np.partition(a,-8)[-8:].tolist(),reverse=True),'top8 values');exact(row['top1'],top[0],'top1 object');exact(row['top2'],top[1],'top2 object');exact(row['raw_argsort_top1_id'],top[0]['id'],'argsort top1')
  def token(t,label):
   ident=t['id'];exact(t['logit'],float(a[ident]),label+' logit');exact(t['rank'],int(np.count_nonzero(a>a[ident]))+1,label+' strict rank');probability(t['probability'],probs[ident],label+' probability')
  for i,t in enumerate(top):token(t,'top'+str(i+1))
  for ident in EOS:exact(row['EOS'+str(ident)]['id'],ident,'EOS ID');token(row['EOS'+str(ident)],'EOS'+str(ident))
  exact(row['top1_minus_top2_logit'],topvalues[0]-topvalues[1],'top logit margin');non=a.copy();non[EOS]=-np.inf;nonid=int(non.argmax());best=max(EOS,key=lambda t:a[t]);exact(row['best_nonEOS_id'],nonid,'best nonEOS ID');exact(row['best_EOS_id'],best,'best EOS ID');exact(row['best_nonEOS_minus_best_EOS_logit'],float(a[nonid]-a[best]),'EOS logit margin')
  probability(row['target_probability'],probs[target],'saved target probability');probability(row['joint_EOS_probability'],float(probs[EOS].sum()),'joint EOS probability');target_nll_error=nll(row['target_NLL_fp32'],-lp[target],'target NLL');emax=float(a[EOS].max());el=emax+math.log(float(np.exp(a[EOS]-emax).sum()));joint_nll_error=nll(row['joint_EOS_NLL'],lse-el,'joint EOS NLL');entropy=float(-np.sum(probs*lp,dtype=np.float64));errors['entropy_absolute']=near(row['entropy_nats'],entropy,'entropy',atol=5e-5);errors['probability_sum_absolute']=near(row['probability_sum'],1.0,'probability sum',atol=1e-4);exact(row['logits_finite'],True,'finite logits');exact(row['probabilities_finite'],True,'finite probabilities')
  fixed_values={}
  if require_fixed:
   fixed_ids=[501,23795,220] if fixed_ids is None else fixed_ids
   fixed=row['fixed_token_readouts'];exact(set(fixed),{str(x) for x in fixed_ids},'fixed readout IDs')
   for ident in fixed_ids:
    t=fixed[str(ident)];exact(t['id'],ident,'fixed token ID');token(t,'fixed'+str(ident));nll(t['NLL_fp32'],-lp[ident],'fixed'+str(ident)+' NLL');exact(t['is_native_greedy'],nativeid==ident,'fixed native flag');fixed_values[str(ident)]={'probability_fp64':float(probs[ident]),'NLL_fp64':-float(lp[ident]),'rank':int(np.count_nonzero(a>a[ident]))+1,'logit':float(a[ident]),'is_native_greedy':nativeid==ident}
   if pair is None:exact(row['pleasant_minus_new_logit'],float(a[23795]-a[501]),'pleasant-minus-new logit')
   else:
    exact(row['fixed_pair_logit_name'],pair['name'],'fixed paired logit name');exact(row['fixed_pair_logit_difference'],float(a[pair['positive_id']]-a[pair['negative_id']]),'fixed paired logit difference')
  return {'errors':errors,'native_greedy_id':nativeid,'raw_argmax_id':rawid,'raw_top_tie_count':row['raw_top_tie_count'],'argsort_native_disagreement':row['raw_argsort_top1_id']!=nativeid,'matches_saved_native':nativeid==target,'target_NLL_abs_error':target_nll_error,'joint_EOS_NLL_abs_error':joint_nll_error,'fixed_values_fp64':fixed_values,'fixed_readout_count':len(fixed_ids) if require_fixed else 0}
