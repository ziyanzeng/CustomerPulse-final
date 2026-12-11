# Evaluation and reproduction

Active corpus: `customerpulse-carbon-business-1800`, version `5.0.0`. Earlier-domain scores are not reused.

## Dataset and reference protocol

1,800 fictional messages cover carbon and graphite customers in brake pads, recarburizers, metal smelting, specialty materials, drilling and foundries. Every industry contributes 300 emails. There are 900 English and 900 Chinese messages.

| Split | Emails | English | Chinese | Customer groups |
|---|---:|---:|---:|---:|
| Train | 1,080 | 540 | 540 | 108 |
| Validation | 540 | 270 | 270 | 54 |
| Test | 180 | 90 | 90 | 18 |

The corpus contains 500 preserved legacy messages, 100 authored training-only boundary contrasts, and 1,200 frozen language variations of prescribed business scenarios. All previously inspected legacy examples remain confined to training. Customer groups and paired English/Chinese variants stay together. An exact-text duplicate was grouped into training before final fitting; the audit reports zero cross-split exact-current-text duplicates. Broad scenario types and language style still recur across splits. This is not topic-disjoint or real-enterprise evaluation.

Intents are prescribed before drafting; exact evidence spans are attached to those semantic blocks. Some blocks contain multiple actions and use semicolons so the supporting span includes all those actions. Structural validation and sampled training-draft review are complete; independent semantic adjudication remains pending. Complete annotation status means usable scenario references, not independent human verification. The blank offline editor supports later review.

Gemini supplied the language variations and is also an evaluated method. Shared provider/style effects and controlled scenario construction can inflate performance. TF-IDF also benefits from those regularities. The results must not be presented as accuracy on real customer mail. New samples, existing-sample follow-ups, price negotiations, revised quotes, indicative quantities and explicit conditional purchase plans have distinct reference policies.

## Training and validation selection

The selected search evaluated 98 model configurations and 113,179 threshold candidates in 123.9 seconds in the recorded local environment. Selection uses validation macro-F1, then micro-F1, retaining the incumbent on ties. Brier scores are diagnostic and do not replace an F1-optimal incumbent. Development regressions informed the architecture and training contrasts; they are not test evidence. Earlier development experiments are not counted as unseen evaluations.

Vocabulary/IDF are fit on the 1,080 original training emails. The intent head additionally uses 1,344 training-derived single-clause and leave-one-intent-out views. The evidence head learns from training spans. Neither validation nor test text is used to fit feature weights. The selected single fit took 1.143 seconds; this is environment-specific.

Selected parameters:

```json
{
  "C": 3.0,
  "word_max_ngram": 1,
  "char_min_ngram": 2,
  "char_max_ngram": 4,
  "min_df": 1,
  "word_max_features": 20000,
  "char_max_features": 30000,
  "class_weight": "balanced",
  "char_weight": 1.0
}
```

Selected thresholds:

```json
{
  "product_interest": 0.35,
  "purchase_plan": 0.2,
  "follow_up": 0.35,
  "quote_request": 0.25,
  "order_placement": 0.2,
  "complaint": 0.5,
  "pricing_discussion": 0.45,
  "sample_request": 0.45,
  "regular": 0.2,
  "junk": 0.2
}
```

Validation Micro-F1 and Macro-F1 both reach 100% for the selected classifier. The separate development probes below show why this does not establish broad generalization. All retained model candidates and validation metrics are in `artifacts/tuning/search-report.json`. Rules, prompt, model, thresholds and inputs are recorded in `artifacts/workbench/freeze.json`; no new held-out metric was used to tune them.

## Frozen held-out results

Source experiment: `20261211T021022-a7bf7db7`. All three methods completed the same 180 test emails. Cached provider responses are identified in the run metadata; remote responses are not guaranteed bit-for-bit reproducible.

| Method | Precision | Recall | Micro-F1 | Macro-F1 | Exact match |
|---|---:|---:|---:|---:|---:|
| rules | 89.7% | 87.7% | 88.7% | 89.9% | 76.7% |
| tfidf | 98.5% | 100.0% | 99.3% | 99.3% | 97.8% |
| gemini | 98.9% | 97.8% | 98.3% | 97.9% | 96.1% |

| Language | Method | Precision | Recall | Micro-F1 | Macro-F1 |
|---|---|---:|---:|---:|---:|
| en | rules | 91.9% | 85.1% | 88.4% | 90.6% |
| en | tfidf | 98.5% | 100.0% | 99.3% | 99.0% |
| en | gemini | 99.2% | 97.0% | 98.1% | 97.8% |
| zh | rules | 87.7% | 90.3% | 89.0% | 89.2% |
| zh | tfidf | 98.5% | 100.0% | 99.3% | 99.5% |
| zh | gemini | 98.5% | 98.5% | 98.5% | 98.1% |

Source evidence integrity is checked independently of classification. It confirms that returned text equals the original body slice; it does not establish that the label is semantically correct. Reference span agreement is also separate:

| Method | Source integrity | Reference-span precision | Reference-span recall |
|---|---|---:|---:|
| rules | Passed | 89.7% | 87.7% |
| tfidf | Passed | 98.5% | 100.0% |
| gemini | Passed | 96.7% | 97.8% |

Per-category metrics, errors with original text, and span review records are in `artifacts/evaluation/`. The `support_review` fields remain null pending independent adjudication. Disagreements reflect this reference interpretation; ambiguous real business exchanges may require a different operational policy.

## Development regressions

The 23 development probes include the two reported Live Run failures and separate short boundary examples. Exact label-set matches: Rules 23/23, TF-IDF 20/23, Gemini 23/23. Both reported email types pass all three methods. These are development checks, not another held-out accuracy estimate.

The classifier still adds quote_request to one short sample request and one short price-negotiation request, and adds follow_up to one short revised-quote request. These failures remain in `artifacts/live-regressions.json`; the selected model is not claimed to solve every new wording. The browser verification also used the exact current user-entered message, including its spelling and spacing differences.

## Reproduce

```sh
python tools/prepare_dataset.py
python tools/build_annotator.py
python tools/audit_corpus.py
customerpulse validate-annotations --dataset data/research \
  --annotations data/annotations/annotations.json --require-complete
python tools/search_classifier.py --output outputs/reproduced-search
customerpulse benchmark --workspace . --split validation
customerpulse benchmark --workspace . --split all
python tools/export_evaluation.py \
  --run outputs/workbench/runs/NEW_RUN.json \
  --output-dir outputs/reproduced-evaluation
```

The first three commands rebuild from committed sources without a provider. Search does not silently replace active settings; use `--apply` only to activate a new validation-selected configuration. Training also supports the CLI `train` command with explicit paths. Use a new output directory for exports. For fresh Gemini evaluation, supply `GEMINI_API_KEY` and add `--fresh-gemini` to benchmark. Never select parameters against the test results.

`run-manifest.json` records input/output checksums, environment versions, model metadata, configuration and reproduction commands. The model requires the recorded scikit-learn version. A different timestamp, platform or provider execution may change binary checksums; compare the declared inputs, configuration and predictions as well.
