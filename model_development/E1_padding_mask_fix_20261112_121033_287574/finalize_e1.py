from common_e1 import *
import statistics as st
import html
os.environ['MPLCONFIGDIR']=str(H/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 assert not (H/'REPORT_KO.txt').exists(), 'Final report already exists; do not overwrite.'
 manifest=verify()
 initial_log=(H.parent/'Model_Development_Log.jsonl').read_bytes()[:manifest['old_log_bytes']]
 assert hashlib.sha256(initial_log).hexdigest()==manifest['old_log_sha256']
 completed=json.loads((H/'training_completed.json').read_text())
 selected=json.loads((H/'evaluation/selection.json').read_text())
 status=json.loads((H/'stability/completion_status.json').read_text())
 metrics=[json.loads(l) for l in (H/'metrics.jsonl').read_text().splitlines()]
 train=[r for r in metrics if r['kind']=='train'];online=[r for r in metrics if r['kind']=='validation_online']
 assert [r['iteration'] for r in train]==list(range(1,202))
 assert [r['iteration'] for r in online]==[0,66,133,200]
 scores=[json.loads(f.read_text()) for f in sorted((H/'evaluation').glob('loss_*.json'))]
 attempts=[json.loads(f.read_text()) for f in sorted((H/'stability/attempts').glob('*/result.json'))]
 initial=[r['summary'] for r in attempts if r['summary']['budget']==4096]
 assert len(initial)==12 and all(len([r for r in initial if r['arm']==a])==6 for a in ['E0','E1'])
 assert len({(r['encounter_id'],r['arm']) for r in initial})==12
 for r in attempts:
  assert sha(r['summary']['raw_output_path'])==r['summary']['raw_output_sha256']
  assert len(r['tokens'])==r['summary']['output_tokens']
 assert sha(Path(selected['selected_adapter_path'])/'adapters.safetensors')==selected['selected_adapter_sha256']
 error_files=[str(f) for f in [H/'training_error.json',H/'evaluation/error.json',H/'stability/error.json'] if f.exists()]
 assert not error_files
 csvout(H/'training_loss.csv',train);csvout(H/'online_validation_loss.csv',online)
 summaries=[]
 for split in ['train','valid','all']:
  for arm in ['E0','E1']:
   rows=[r for r in initial if r['arm']==arm and (split=='all' or r['split']==split)]
   summaries.append({'split':split,'arm':arm,'cases':len(rows),'EOS_count':sum(r['eos_completed'] for r in rows),'EOS_rate':st.mean(r['eos_completed'] for r in rows),'median_output_tokens':st.median(r['output_tokens'] for r in rows),'median_rep4':st.median(r['rep4'] for r in rows),'median_unique_token_ratio':st.median(r['unique_token_ratio'] for r in rows),'cases_with_repeated_sentences':sum(r['repeated_sentence_types']>0 for r in rows),'cases_with_repeated_paragraphs':sum(r['repeated_paragraph_types']>0 for r in rows),'cases_with_tool_call_close':sum(r['tool_call_close_count']>0 for r in rows),'output_limit_cases':sum(r['output_limit_reached'] for r in rows)})
 csvout(H/'stability_summary.csv',summaries)
 epochs=[];previous=0
 for r in train:
  r['step_supervised_tokens']=r['trained_tokens']-previous;previous=r['trained_tokens']
 for epoch in [1,2,3]:
  rows=train[(epoch-1)*67:epoch*67]
  epochs.append({'epoch':epoch,'steps':67,'mean_step_training_loss':st.mean(r['train_loss'] for r in rows),'token_weighted_online_training_loss':sum(r['train_loss']*r['step_supervised_tokens'] for r in rows)/sum(r['step_supervised_tokens'] for r in rows),'note':'Online per-update losses; weights change throughout the epoch.'})
 csvout(H/'epoch_training_summary.csv',epochs)
 fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 steps=[r['iteration'] for r in train];losses=[r['train_loss'] for r in train]
 axes[0].plot(steps,losses,color='#b3c4de',linewidth=.8,label='Per-update training loss')
 axes[0].plot(steps,[st.mean(losses[max(0,i-9):i+1]) for i in range(len(losses))],color='#214f8e',label='Trailing 10-update mean')
 axes[0].scatter([r['iteration'] for r in online],[r['val_loss'] for r in online],color='#bc591a',marker='s',label='Online full validation')
 axes[0].set(title='E1 training / online validation',xlabel='Completed updates',ylabel='Corrected masked cross-entropy')
 e1=sorted([r for r in scores if r['arm']=='E1'],key=lambda r:r['step'])
 axes[1].plot([r['iteration'] for r in online],[r['val_loss'] for r in online],'s--',color='#bc591a',label='Online: 0, 66, 133, 200')
 axes[1].plot([r['step'] for r in e1],[r['validation_loss'] for r in e1],'o-',color='#214f8e',label='Reloaded E1: 67, 134, 201')
 axes[1].axhline(selected['E0_fixed134_validation_loss'],color='#963c61',linestyle=':',label='Reloaded E0 fixed 134')
 axes[1].set(title='Full validation: common corrected mask',xlabel='Completed updates',ylabel='Token-weighted cross-entropy')
 for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.savefig(H/'loss_curves.png',dpi=180);plt.close(fig)
 integrity={'verified_at':now(),'protected_file_count':len(manifest['protected_files']),'all_protected_hashes_match':True,'existing_development_log_prefix_unchanged':True,'mask_errors_after':0,'training_iterations':201,'all_saved_checkpoint_weights_finite':True,'initial_generation_attempts':12,'all_generation_hashes_match':True,'runtime_error_files':error_files,'E0_checkpoint_reselected':False,'v2_protocol_changed':False,'test1_accessed':False}
 dump(H/'integrity_verification.json',integrity)
 numeric={'completed_at':now(),'experiment_id':'E1_padding_mask_fix','training':{'iterations':201,'first_loss':losses[0],'last_loss':losses[-1],'epoch_summaries':epochs,'peak_memory_GB':max(r['peak_memory'] for r in train),'online_validation':online},'saved_validation':scores,'selection':selected,'stability_initial4096':summaries,'stability_status':status,'integrity':integrity}
 dump(H/'results_summary.json',numeric)
 e0=selected['E0_fixed134_validation_loss'];e1loss=selected['selected']['validation_loss'];same134=next(r['validation_loss'] for r in e1 if r['step']==134)
 manual=(H/'qualitative_generation_review.txt').read_text() if (H/'qualitative_generation_review.txt').exists() else '텍스트 대조 검토 파일 미작성. 정량 지표만으로 임상적 오류를 판정하지 않음.'
 text=f'''AISG E1_padding_mask_fix 결과 보고서
작성: {now()}
실험 폴더: {H}

관찰 결과: padding 오류는 87/87에서 0/87로 제거되었다. E1은 201회 학습을 완료하고134-step이 선정됐다. 동일 수정 평가 loss는 E0보다 약0.0735% 낮아 차이가 작았다. 사전 고정 최초4096 시험의 EOS 종료는 E0 3/6에서 E1 6/6으로 증가했고 rep4 중앙값은69.55%에서18.39%로 낮아졌다. 그러나 E1에도 중복 표현과 </tool_call> 태그가 남았다. 작은 장문 목적 표본/단일 seed 결과이며 반복의 유일한 원인 규명이나 임상 안전성 개선의 증거로 해석하지 않는다.

1. 개입 및 경계 검증
MLX-LM 0.32.2 tuner/trainer.py:95의 steps <= length를 E1 별도 corrected_loss.py에서 steps < length로만 변경했다. 설치 패키지를 수정하지 않고 학습 프로세스의 train 함수 인자에 loss를 주입했다. 온라인 Validation에도 같은 함수가 전달된다.
공식 v0.32.2 tag에서도 동일한 기존 경계 조건을 확인했다: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py . 실제 실험은 설치된 소스와 87건 토큰 검증을 기준으로 수행했다.
Shifted target의 원래 위치 j와 logits 위치 j-1을 정렬하고 offset <= j < L만 학습한다. Prompt 제외, completion 첫 토큰부터 실제 EOS 및 기존 template의 후행 newline까지 포함, j>=L padding 제외.
전체 Train 67 + Validation 20건: 기존 padding 오류 87/87, E1 0/87. 길이가 다른 synthetic batch 및 최대 길이 경계, padding gradient=0 검증 통과. token_boundary_examples.csv에 6건 104개 경계 토큰 기록.
Batch size 1에서도 32 단위 길이 padding 때문에 오류가 발생했다. padding 값 0은 토크나이저에서 '!'이다. 이는 EOS 누락 오류와 구별된다. EOS는 기존에도 loss 대상이었다.

2. 보존한 조건
Base {protocol()['model_id']}, revision {protocol()['revision']}.
Python {sys.version.split()[0]}, packages {manifest['versions']}.
67/20건 기존 v2 데이터와 local Chat Template 그대로. rank8, scale20, dropout0, 마지막16 layers, Adam1e-5, batch1, accumulation1, maxseq6144, grad checkpointing, seed0, 201 iterations, save/eval67, full validation20. Base에서 새 학습, E0 재개 아님.
CacheDataset.itemlen()==2 오류를 그대로 유지했다. 길이 정렬을 바꾸면 학습 순서까지 바뀌므로 E1에서 고치지 않았다. 동일 설치 batching과 seed/RNG 소비의 순서 모의 검증 통과. E0의 과거 per-step 순서가 기록된 것은 아니므로 역사적 bitwise 재현까지 입증하지 않는다.

3. 학습 결과
201/201 완료. 최초 step loss {losses[0]:.9f}, 최종 step loss {losses[-1]:.9f}. 각 step은 다른 예제이므로 처음/마지막 값만으로 성능을 판단하지 않는다.
Epoch별 online mean: {', '.join(str(r['epoch'])+': '+format(r['mean_step_training_loss'],'.9f') for r in epochs)}.
Peak MLX memory {max(r['peak_memory'] for r in train):.3f} GB. 모든 기록 loss와 67/134/201 저장 가중치 finite. Gradient norm은 별도 기록하지 않았으므로 gradient 폭증 여부를 직접 입증하지 않는다.
온라인 Validation은 업데이트 전 실행돼 completed_updates=0,66,133,200이다. 실제 saved checkpoint=67,134,201 재평가와 혼동하지 않는다.
온라인 Validation: {', '.join(str(r['iteration'])+': '+format(r['val_loss'],'.9f') for r in online)}.

4. 동일 수정 기준 전체 Validation 비교
모든 모델을 저장 가중치에서 다시 로드하고 Validation20 전체, batch1, mask prompt, maxseq6144, corrected_loss로 계산했다. 전체 supervised token에 가중한 cross-entropy이다. E0의 이전 잘못된 mask loss와 E1 값을 직접 비교하지 않는다.
'''
 for r in sorted(scores,key=lambda r:({'Base':0,'E0':1,'E1':2}[r['arm']],r['step'])):text+=f"{r['arm']:5s} step {r['step']:3d}: {r['validation_loss']:.9f} (20건, {r['supervised_tokens']} supervised tokens)\n"
 text+=f'''
선정: E1 step {selected['selected']['step']}. 최소 loss와 0.0001 이내의 후보 중 가장 이른 step 규칙.
E1 selected - E0 fixed134: {e1loss-e0:+.9f}; E0 대비 상대 감소 {(e0-e1loss)/e0*100:.4f}% (음수면 악화).
동일 step134 비교 E1 - E0: {same134-e0:+.9f}.
이 작은 차이의 통계적 유의성을 검정하지 않았다. 0.0001 동률 규칙은 E1 Checkpoint 선정 규칙이며 E0/E1 효과의 유의성 기준이 아니다.
Base 대비 선택 E1 차이: {e1loss-selected['base_validation_loss']:+.9f}.
최종 Adapter: {selected['selected_adapter_path']}
SHA-256: {selected['selected_adapter_sha256']}

5. 사전 고정 생성 안정성 시험
Train D2N063/D2N004/D2N021, Validation D2N087/D2N070/D2N074. 각 split·대화유형에서 최장 입력, ID로 동률 처리. 출력 보기 전 확정. 긴 입력에 치우친 목적 표본이며 전체 데이터 실패율 추정용 무작위 표본이 아니다.
v2 prompt/template/greedy/seed/EOS 그대로, E0 fixed134와 E1 selected 비교. 주요 비교는 최초4096 시도이며 재시도는 별도 보존한다. 출력 token 수에는 stop EOS가 포함되고 반복/TTR 지표에서는 제외한다.
'''
 for r in summaries:text+=f"{r['split']:5s} {r['arm']} n={r['cases']}: EOS {r['EOS_count']}/{r['cases']}, tokens median {r['median_output_tokens']}, rep4 median {r['median_rep4']:.2%}, TTR median {r['median_unique_token_ratio']:.2%}, 반복문장 사례 {r['cases_with_repeated_sentences']}, 반복문단 사례 {r['cases_with_repeated_paragraphs']}, </tool_call> 사례 {r['cases_with_tool_call_close']}\n"
 text+=f'''
4096 제한 발생 시 두 모델 모두 동일8192 재시도. 상태: {json.dumps(status,ensure_ascii=False)}
4-token 반복률=1-고유4gram수/전체4gram수, TTR=고유token ID수/전체token수. 문장/문단은 공백 정규화·casefold 후 정확한 중복 휴리스틱이다. 숫자·약어의 문장분리 한계 및 정상 반복 표현 때문에 임상 오류 판정에 사용하지 않는다.
중복 문장/문단 집계에는 반복 태그와 섹션 헤더도 포함된다. 특히 모든 최초 출력에 </tool_call>이 두 번 있으므로 중복 문단 사례 수만으로 반복 루프의 심각도를 비교하면 안 된다. 아래 텍스트 검토에서는 태그·헤더와 본문 반복을 구별한다.

텍스트 대조 검토:
{manual}

6. 해석 및 인과관계 한계
Padding 수정의 정합성은 87건 및 경계/gradient 검사로 확인했다. Validation loss와 생성 안정성은 별개의 결과이며 개선 방향이 같다고 가정하지 않는다. Train 결과는 학습 예제 재현이고 Validation은 모델 선택에 사용했으므로 독립 최종 평가가 아니다.
한 seed, 작은 Train/Validation 데이터, 6개 사전 선정 장문 사례만 비교했다. E1 선정 step이 E0의134와 다르면 학습량 차이도 생성 비교 해석에 포함해야 한다. E1에서 반복이 줄어도 padding 오류가 유일한 원인이라는 결론은 낼 수 없다. 임상 정확성/안전성 및 Omission/Fabrication/Contradiction/Severity를 평가하지 않았다.
이번 실제 선정 결과는 E0/E1 모두134-step이므로 학습 횟수는 동일하다. Epoch3에서 평균 Training loss는 더 낮아졌지만 full Validation loss는134-step보다 높아져 후반 과적합 가능성과 일치한다. 이 관찰만으로 과적합의 특정 원인을 확정하지 않는다.

7. 다음 조치
E1 원본과 E0/v2를 보존한다. 공식 template과 local template의 차이는 E1에서 해결하지 않았으므로 E2 Chat Template 독립 실험은 별도 실험 ID로 검토할 가치가 있다. 효과를 분리하려면 E2를 E0 대비 template만 바꾸는 arm으로 정의하고 E0/E1/E2 모두 동일 corrected 평가 loss로 비교한다. Padding+template 결합 실험은 별도 arm으로 명명한다.
Train/Validation에서 사례·설정·선정 규칙을 사전 고정하고 가능하면 여러 training seed 및 같은 step 비교를 계획한다. CacheDataset.itemlen 수정도 별도의 실험으로 분리한다. 이번 작업에서 E2/E3를 시작하지 않았으며 Test1/Reference를 열거나 튜닝에 사용하지 않았다.

8. 오류와 보존 검증
학습·재평가·생성 과정에서 실행 오류 파일은 0개이며 NaN/OOM은 발생하지 않았다. 생성 length 종료는 별도 안정성 outcome이며 NaN/OOM과 구별한다. D2N063 E0가8192에서도 미종료하여 v2 규칙에 따라 나머지 두 사례의8192 재시도는 중단했다. 최초4096 비교는6쌍 모두 완료됐다. 실행 전 안정성 스크립트 검토에서 user prompt와 rendered prompt 구분 assertion을 정정했으며 실제 생성 조건 변경이나 오류 후 재실행은 없었다.
보호 대상 {len(manifest['protected_files'])}개 파일 SHA 일치, 기존 개발 로그 prefix SHA 일치. 개발 로그는 append만 수행했다.

9. 재현 명령어와 산출물
기존 실행 폴더에서 재실행하면 덮어쓰기 방지 검사로 중단된다. 재현은 새 고유 실험 폴더/ID를 정한 후 수행해야 하며 E1 결과를 덮어쓰지 않는다.
실행한 명령어:
{sys.executable} {H/'preflight_e1.py'}
{sys.executable} -u {H/'train_e1.py'} > {H/'training_console.log'} 2>&1
{sys.executable} -u {H/'evaluate_e1.py'} > {H/'evaluation_console.log'} 2>&1
{sys.executable} -u {H/'stability_e1.py'} > {H/'stability_console.log'} 2>&1
핵심 파일: effective_config.json, experiment_plan.json, input_manifest.json, loss_only.diff, corrected_loss.py, mask_comparison_all87.csv, token_boundary_examples.csv, metrics.jsonl, training_loss.csv, online_validation_loss.csv, epoch_training_summary.csv, loss_curves.png, evaluation/checkpoint_scores.csv, evaluation/selection.json, stability/initial_comparison.csv, stability/all_attempt_metrics.csv, stability/attempts/*, stability_summary.csv, results_summary.json, integrity_verification.json.
누적 개발 로그: {H.parent/'Model_Development_Log.jsonl'}
실험 내 로그: {H/'events.jsonl'}
'''
 (H/'REPORT_KO.txt').write_text(text,encoding='utf-8')
 (H/'REPORT_KO.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>AISG E1 결과</title><style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#152333}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.7 system-ui,sans-serif}img{max-width:100%}</style><h1>E1 Padding Mask Fix</h1><img src="loss_curves.png" alt="Training and validation loss curves"><pre>'+html.escape(text)+'</pre></html>',encoding='utf-8')
 log('E1_experiment_completed',iterations=201,selected_step=selected['selected']['step'],selected_adapter_path=selected['selected_adapter_path'],selected_adapter_sha256=selected['selected_adapter_sha256'],E0_validation_loss=e0,E1_validation_loss=e1loss,stability_initial4096=summaries,report_path=str(H/'REPORT_KO.html'),test1_accessed=False,E2_E3_started=False)
 artifacts={str(f.relative_to(H)):{'bytes':f.stat().st_size,'sha256':sha(f)} for f in H.rglob('*') if f.is_file() and '__pycache__' not in f.parts and 'plot_cache' not in f.parts and f.name!='artifact_manifest.json'}
 dump(H/'artifact_manifest.json',{'created_at':now(),'files':artifacts})

if __name__=='__main__':main()
