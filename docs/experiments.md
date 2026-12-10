# Experimental history, failures and interpretation

## Shared design

All main runs use the pinned instruction-tuned 4-bit model, fresh LoRA rank 8/scale 20/dropout 0 on the last 16 layers, seed 0, batch/accumulation 1/1, Adam, sequence cap 6144, prompt masking and gradient checkpointing. E0/E1/E2 use learning rate 1e-5; E3 uses 5e-6. All have 201 updates and checkpoints 67/134/201. Full Validation includes 20 examples. Selection chooses the earliest checkpoint within 0.0001 of the minimum full saved-checkpoint loss; the tolerance is not a statistical significance threshold.

## Before E0

The preserved smoke-run record distinguishes an earlier 2048-token/10-iteration attempt with reported NaN and 224 nonfinite tensors from a 6144-token/3-iteration smoke attempt with no nonfinite tensors. Original stdout loss evidence was unavailable for the earlier reported loss. A prompt exceeding the old length limit is a possible contributor, not a proven unique cause. See [historical smoke record](../results/summaries/historical_smoke_runs_recorded.json).

## E0 → E1: one confirmed boundary bug

For shifted target position j, prompt offset O and real sequence length L, the correct supervision range is O ≤ j < L. The old `<= L` condition included the first padding target, even with batch size one because batches pad to a multiple of 32. The actual padding value was 0 (`!`), distinct from tokenizer pad ID 151643. EOS was already supervised; changing pad token alone would not repair the boundary.

The original [loss diff](../model_development/E1_padding_mask_fix_20261112_121033_287574/loss_only.diff), [87-row audit](../model_development/E1_padding_mask_fix_20261112_121033_287574/mask_comparison_all87.csv) and [preflight results](../model_development/E1_padding_mask_fix_20261112_121033_287574/preflight_results.json) are retained. E1 passes the corrected loss explicitly to the training function; the globally installed trainer was not edited. CacheDataset length sorting and template issues were separate; E1 intentionally did not change their behavior. E0's exact per-step order was not fully saved, so bitwise historical equivalence is not claimed.

The six-case initial panel (3 longest-style Train + 3 Validation) changed EOS from 3/6 to 6/6 and median rep4 from 69.5535% to 18.3872%. This is a selected development panel, not an independent clinical evaluation. Both arms still contained closing tool tags. An E0 8192-token retry failed and the protocol halted: only 14 completed attempts, not all planned retries.

## E0 Test1 failure history

Initial generation had Base EOS 40/40 and E0 EOS 29/40; 11/40 E0 attempts reached 4096 tokens. Base retries for those 11 terminated. E0's first 8192 retry failed; a subsequent attempt was interrupted after 1,605 partial tokens (exit 130), not a completed 8192 failure. There are 92 completed attempts, one interrupted attempt and nine E0 retries unperformed. Reference joining/final freeze was not completed. The 29 successful pairs cannot represent all 40 cases. [Completion status](../model_development/test1_v2_20261112_095944_697125/completion_status.json) and [repetition groups](../model_development/test1_failure_analysis_20261112_110619_961412/group_summary.json) retain this evidence.

## E2: serialization correction after E1

E2 retains corrected loss and removes the empty think block from the training template. Four supervised tokens per example disappear, changing the validation denominator from 12,499 to 12,419. Inference prompt token IDs were recorded as unchanged. The actual experiment is `E2_incremental_template_fix_after_E1`; early planning language calling it template-only versus E0 is superseded. Tool tags disappeared, while repetition remained. E2-134 remains the historical selected checkpoint, regardless of later E2-201 stability.

E2/E1 initial generation covered 23×2=46 attempts. One paired 8192 retry was performed, then halted; seven paired retries remained. D3B subsequently added Base/E2-67/E2-201 generation and reused the original E1/E2-134 outputs. E2-67's instability does not support “earlier stopping always fixes repetition.”

## D3 conditional diagnostics

D3A scored 23 references across 5 models (115) and 24 prefixes across 5 models (120). D3C's first run stopped before forward; the later run scored 9 cases × 3 models × 21 contexts = 567, with 189/189 self-replays. Follow-up totals 21, 33 and 42 include reused scores; do not add them as independent new evidence. Included original scripts and group CSVs preserve next-token probabilities, rank, entropy and margin calculations. Full saved token streams and raw logits are excluded.

A preference for EOS after a reference ending or a recovery prefix is conditional on that prefix. It is not a probability of escaping repetition in free generation and does not identify a unique causal failure mechanism.

## E3 and D4, 8 December update

E3 tested halving the learning rate with E2 template/loss/order policy fixed. At fixed step 134, Validation EOS fell from E2's 15/20 to 10/20. E3 selected step 201 had Validation EOS 15/20 but Train EOS 0/3; all-three training cases hit the length cap. The mixed/negative result failed the all-23 technical gate and did not justify adoption. E2 initialization tensor/RNG fingerprints were not saved; E3's own fingerprints do not retroactively establish exact historical initialization equivalence.

D4-01 halted when a native BF16 versus raw-FP64 NLL discrepancy exceeded 1e-4. D4-02 is a separately recorded revision: exact native greedy self-replay is distinct from FP32/FP64 probability consistency. The old stop was not erased. D4-02 classified the result as C (mixed), and did not confirm a single EOS-supervision or trajectory explanation. See the preserved [analysis](../model_development/E3_D4_PREFIX_02_20261208/analysis_summary.json).
