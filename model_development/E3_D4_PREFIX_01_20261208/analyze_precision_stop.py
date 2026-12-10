"""Explain one stopped score from retained arrays only; no model calls."""
import json,math,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
s=json.loads((R/'numerical_stop.json').read_text())['score']
with np.load(R/s['raw_file'],allow_pickle=False) as z:
 raw=z['logits_fp32'].copy();native=z['native_logprobs_fp32'].copy()
a=raw.astype(np.float64);logz=float(np.max(a))+math.log(float(np.exp(a-a.max()).sum()));t=s['target']
def bf16_round(a):
 x=np.asarray(a,dtype=np.float32);u=x.view(np.uint32);rounded=(u+np.uint32(0x7fff)+((u>>16)&1))&np.uint32(0xffff0000);return rounded.view(np.float32)
rounded_lse=float(bf16_round([logz])[0]);emulated=bf16_round(raw-np.float32(rounded_lse));diff=np.abs(emulated.astype(np.float64)-native.astype(np.float64))
result={'scope':'One saved E2-201/D2N004 k46 vector; CPU-only post-stop investigation. No inference about E3 or generation mechanism.','target_id':t,'raw_target_logit':float(raw[t]),'raw_FP64_logsumexp':logz,'rounded_BF16_logsumexp':rounded_lse,'raw_FP64_target_NLL':logz-float(raw[t]),'native_target_NLL':-float(native[t]),'BF16_emulated_target_NLL':-float(emulated[t]),'raw_logits_all_BF16_representable':bool(np.all((raw.view(np.uint32)&65535)==0)),'native_vector_all_BF16_representable':bool(np.all((native.view(np.uint32)&65535)==0)),'BF16_rounding_emulation_matching_elements':int(np.count_nonzero(emulated==native)),'vocabulary_size':int(raw.size),'BF16_rounding_emulation_max_abs_difference':float(diff.max()),'native_argmax':int(np.argmax(native)),'raw_argmax':int(np.argmax(raw)),'stored_target':t,'logit_dtype_from_execution':s['dtype'],'fixed_NLL_tolerance':0.0001,'native_error_over_tolerance':s['max_cross_precision_NLL_error']/0.0001,'diagnostic_FP32_vs_FP64_NLL_error':s['cross_precision_errors']['diagnostic_FP32_target_NLL'],'interpretation':'Casting native BF16-normalized values to FP32 does not recover discarded precision. Exact emulation match, if observed, supports ordinary BF16 rounding as this tolerance violation; it does not validate the unfinished 426-point diagnostic.','retries':0,'new_model_calls':0}
with (R/'precision_stop_analysis.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2,ensure_ascii=False)
print(json.dumps(result,indent=2))
