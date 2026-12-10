# Implementation and research status — 10 December 2026

| Area | Actual state | Evidence / remaining work |
|---|---|---|
| Dataset selection and split | Completed for existing 67/20/40 partitions | EDA aggregates and recorded source hashes; no new random split |
| Preprocessing | Implemented and used | Original and V2 scripts; text/data excluded from release |
| EDA | Completed | Output-cleared notebook and saved tables/plots |
| Base evaluation | Completed technically | Separate mask/template loss definitions and generation panels |
| E0 / E1 / E2 / E3 training | Each 201/201 updates | 201 distinct training log iterations per experiment |
| Padding audit and correction | Implemented; saved audit passes | 87 before / 0 after, prompt/EOS boundary columns |
| Checkpoint evaluation | Completed technically | E0/E1/E2 selected 134; E3 selected 201 |
| E0 Test1 generation | Incomplete protocol halt | Initial 80 attempts complete, retries partially complete; reference join not completed |
| E1 six-case generation | Initial 12 attempts complete; retry protocol incomplete | 14 total completed attempts; remaining retries not performed |
| E2 generation | Initial 46 attempts complete; retry protocol halted | 48 total completed attempts; 7 paired retries not performed |
| D3B stability | Completed technical panel | 69 new + 46 reused generations = 115 model-case rows |
| D3A token preferences | Completed conditional diagnostics | 115 reference and 120 prefix scores |
| D3C | First run stopped before forward; later run completed | 567 scores, 189/189 self-replay; follow-up reused observations are nonadditive |
| E3 generation | Completed prescribed new attempts | 46 new and 23 reused E2 attempts; no retry sweep |
| D4-01 | Stopped on numerical criterion | Native BF16 vs FP64 discrepancy; original stop retained |
| D4-02 | Separate revised diagnostic completed | Native replay and probability-precision checks separated; mixed classification C |
| Human evaluation | Framework and forms prepared; limited earlier user review | Latest form audit says judgments unfilled; no completed clinician evaluation |
| Independent final evaluation | Not completed | Requires genuinely unused data and prospectively fixed procedure |
| ROUGE/BLEU/METEOR/BERTScore/MedCon | No implementation/results found in inspected research sources | Do not report as performed |
| Clinical fact scoring, agreement, clinician severity | Proposed/prepared, no completed final results | Do not infer scores from technical diagnostics |
| Multi-seed, external validation, 2×2 prompt/SFT | Not performed in inspected record | Future work |

The 7 December handoff is historical: its “E3 planned” status was superseded by saved completion files dated 8 December. Filenames containing `preflight` or `NOT_EXECUTED` do not by themselves determine the latest execution state.
