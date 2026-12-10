# Clinical evaluation framework and exposure history

## What has and has not been evaluated

Saved numerical outcomes concern masked reference-token cross entropy, generation termination, length, repeated n-grams, output tags and conditional token preferences. They are not measurements of clinical accuracy, clinical harm or clinician workload.

The earlier unblinded Train pilot comprises 3 anchors × Base/E0/Reference = 9 notes and 60 AI-assisted candidate rows. The latest recorded user review confirms 14 candidate rows, leaving 46 pending. Expert severity has 59 unassessed/pending and one not applicable. A candidate row is not a clinician-rated note or a confirmed clinical error. [Aggregate status](../results/summaries/clinical_review_status_aggregate.json).

The 8 December package prepares 8 Validation encounters: 4 calibration and 4 locked application. Each evaluator application workbook contains 12 notes and 72 criterion rows (4 encounters × 3 note sources × 6 categories). Categories are HALL, OMIS, CONT, NEGA, REPT and INCO: hallucination, omission, contradiction, negation, repetition and incompleteness. The saved final audit states `unfilled_human_judgments=true`. Publication checks compare the actual workbook hashes against that audit, without publishing workbook text or private model mappings. This is a non-clinician **source-fidelity** exercise; the prepared forms do not establish completed judgments.

Non-clinician reviewers can identify source spans and apparent textual discrepancies. Medical appropriateness, clinical severity, clinical safety, and “no critical error” judgments require qualified clinical reviewers. There is no completed specialist review or independent final clinical comparison in the inspected record.

## Planned workflow

1. Freeze the endpoint, model/checkpoint, prompt, decoding, failure handling, denominators and exposure history before evaluation.
2. Construct a dialogue-grounded fact inventory; distinguish facts in the reference but unsupported by the dialogue. Reference notes are targets, not guaranteed clinical truth.
3. Calibrate the codebook on separate examples, then collect independent application ratings before discussion. Preserve source evidence and uncertainty.
4. Deduplicate repeated mentions of the same issue. Do not assign an error to every domain merely because an output is truncated.
5. Report pre-consensus category-wise agreement and Cohen's kappa where appropriate; consensus does not replace the original ratings. No computed agreement result is claimed here.
6. Have clinicians assess severity and adjudicate clinical disagreements. Report incomplete generations and missing labels with explicit denominators.

The original preanalysis plan's six-domain 0–6 clinical primary score and critical-free-plus-EOS usability endpoint are different from six error-category pilot flags. The later fact-level precision/recall framework is proposed; no completed general-purpose clinical scorer or endpoint amendment was found. Do not silently replace the primary E0 comparison with a later preferred model.

## Test1 exposure ledger

| Stage | Evidence of exposure | Consequence |
|---|---|---|
| EDA | Dialogue/reference lengths, sections and metadata for all 127 records | Test1 was explored during development |
| Preanalysis preparation | Recorded reference structure review for 40 and earlier five-case AI pilot | Full IDs for that earlier five-case pilot were not recovered |
| E0 generation | Dialogue-only input projection, no reference in that generation request | Run-level protection only |
| Failure investigation | E0 Test1 repetition and nontermination informed E1/E2 development | Adaptation/selection exposure remains |
| E1/E2/D3/E3 | Run-specific Test1 access prohibitions | Do not restore untouched status |

Exact dialogue/ID overlap checks found no split intersection in the saved audit. That differs from research-development exposure, near duplication, or pretraining contamination. The remaining ACI-Bench partitions must not be assumed independent merely because they were not in these runs; verify their complete exposure and access history before any final study.

## Independent final evaluation

Not completed. Requires an unused evaluation source, appropriate access terms, fixed protocol and clinical reviewers. The present repository makes no specialist-evaluation, clinical-benefit, statistical-significance, privacy-benefit or cost-saving claim.
