# Evaluation and reproduction

## Corpus and reference protocol

The single active corpus is version `3.0.0`, `customerpulse-eight-category-600`. It has 600 distinct synthetic message bodies, 300 English and 300 Chinese, across 60 customer/scenario groups. Every group has five emails per language.

| Split | Emails | English | Chinese | Groups |
|---|---:|---:|---:|---:|
| Train | 360 | 180 | 180 | 36 |
| Validation | 180 | 90 | 90 | 18 |
| Test | 60 | 30 | 30 | 6 |

The first 300 messages retain their original source text. They are repartitioned 180/90/30, with the added 300 split the same way. Customer IDs, scenario families and bilingual variants stay within one split. The new phrase banks use separate rows across splits. Similar task structure and product names still occur throughout; this is not domain-independent data.

The original reference spans were migrated to the eight-category definitions: quote-only requests were separated from general follow-up, and prior explicit no-demand records became regular with source evidence. Added synthetic scenarios have reference categories and evidence assigned alongside their explicit sentences. They include quotes, orders, complaints, spam, routine notices and combined business intents. No evaluated model supplies the reference labels. This is one reference set, without independent adjudication or a claim of independent human verification. Potentially ambiguous distinctions, such as internal future purchase authorization versus a firm order, follow the definitions in the interface reference.

The original 300 messages were examined in earlier development. Repartitioning them does not make them newly unseen. Consequently, the 60-email test split is described as a **development holdout**. Scores do not establish real enterprise email performance. External datasets and earlier three-category metrics are excluded from this release.

## Selection and freeze

TF-IDF vocabulary and IDF values use training sentences only. Logistic weights use those sentences and their evidence labels. Validation is used for regularization/threshold selection, rule edits and prompt edits. No test metrics were consulted during those selections. The settings in `artifacts/workbench/frozen-settings.json` were saved before the full-corpus run, which then scored train, validation and test separately.

The sweep compared `C` in 0.1, 1, 10 and 100 with shared thresholds 0.20, 0.35, 0.50 and 0.65. Selection used validation macro-F1 and then micro-F1. The selected `C=1` model retained word 1–2 and character 2–4 features, balanced class weights and `min_df=1`. A fixed-probability coordinate search then selected the category thresholds below without training again.

| Category | Threshold |
|---|---:|
| product_interest | 0.60 |
| purchase_plan | 0.45 |
| follow_up | 0.40 |
| quote_request | 0.35 |
| order_placement | 0.25 |
| complaint | 0.15 |
| regular | 0.20 |
| junk | 0.15 |

On the development machine, the selected fit took about 0.10 seconds for 360 emails / 1,482 sentences / 12,079 features. Category-threshold search took about 0.68 seconds. These measurements exclude application startup and are not performance guarantees. Full API runtime is separate from the number of emails displayed by a dashboard filter.

## Validation comparisons

| Configuration | Precision (micro) | Recall (micro) | Macro-F1 |
|---|---:|---:|---:|
| Initial rules | 0.615 | 0.500 | 0.435 |
| Expanded rules | 0.898 | 0.806 | 0.887 |
| TF-IDF C=1, threshold=0.50 | 0.897 | 0.552 | 0.494 |
| TF-IDF C=1, threshold=0.35 | 0.703 | 0.722 | 0.626 |
| TF-IDF category thresholds | 0.849 | 0.782 | 0.752 |
| Initial Gemini instructions | 0.964 | 0.948 | 0.954 |
| Refined Gemini instructions | 0.992 | 0.976 | 0.987 |

This is a comparison of tried configurations, not proof of a global optimum. Lowering thresholds improves some missed-label cases while adding false positives. Rule revisions add intent variations and exclusions. Prompt revisions clarify regular/negated mail, quote-only follow-up and future approval versus immediate order placement. The same reference set is used throughout. Validation tuning on a small templated corpus can overfit that corpus.

Early API trials had incomplete batches and remain local diagnostic records; they are not treated as successful negative predictions. The reported final runs have full coverage. Successful cached responses may be reused when their complete input/configuration identity matches; cache counts are included in each run.

## Frozen development holdout

All three methods completed the same 60 test emails with the frozen configuration.

| Method | Precision (micro) | Recall (micro) | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|
| Rules | 0.763 | 0.690 | 0.725 | 0.673 |
| TF-IDF classifier | 0.872 | 0.810 | 0.840 | 0.743 |
| Gemini | 1.000 | 1.000 | 1.000 | 1.000 |

The perfect Gemini email-label result is specific to this small synthetic reference set. It does not measure robustness to real correspondence, prompt injection, new products, new domains or alternative reference interpretations. Per-language and per-category results, including counts and error cases, are available in the artifacts; no parameters were revised in response to this test table.

## Metrics and evidence

Email-level predictions are the union of emitted sentence labels after the shared disposition policy. Precision is TP/(TP+FP); recall is TP/(TP+FN); F1 is their harmonic mean. Macro-F1 averages all eight categories, including zero-support categories scored as zero; micro-F1 pools label decisions. Exact match requires the whole email label set to match.

Evidence has two separate checks: exact source integrity verifies `body[start:end] == evidence`; category/span agreement compares predictions with selected reference sentences. Exact quotation is not proof that the category is justified. Evidence review entries retain reference/predicted flags with `support_review: null`; they are not independently adjudicated semantic judgments.

## Artifact map

| Path | Contents |
|---|---|
| `data/annotations/annotations.json` | Complete versioned reference set and exact email text |
| `artifacts/model/model.joblib` | Frozen trusted classifier with selected thresholds/rules |
| `artifacts/model/model.metadata.json` | Training IDs, features, versions, digest and fit timing |
| `artifacts/evaluation/metrics.json` | Test category metrics and English/Chinese results |
| `artifacts/evaluation/errors.json` | Reference-versus-predicted error cases |
| `artifacts/evaluation/evidence-review.json` | Span/category comparison, with review state explicit |
| `artifacts/evaluation/run-manifest.json` | Configuration, versions, checksums and reproduction commands |
| `artifacts/workbench/runs/` | Portable before/after validation trials and the full 600-email run |
| `artifacts/workbench/models/` | Trusted historical models needed to restore saved trials |

Bundled historical model paths are relocated for portability; each relocated run retains its original configuration digest and an explicit relocation note. Predictions and model bytes are retained. Local experiments and caches use `outputs/workbench/` and are not part of the committed runtime state.

## Reproduce

Install the pinned environment in `requirements-lock.txt`, then validate the data:

```sh
customerpulse validate-annotations --dataset data/research \
  --annotations data/annotations/annotations.json --require-complete
```

To reproduce the validation classifier search and score the selected settings:

```sh
python tools/tune_classifier.py
customerpulse benchmark --workspace . --split all
```

The sweep fits only train, selects on validation, and updates the current workspace configuration. Saved rules and Gemini instructions already contain the selected strategy. Gemini requires the configured credential for uncached requests; live service results may vary even at temperature zero. Use `--fresh-gemini` when a new provider call is required.

To run the already-frozen model without changing settings:

```sh
customerpulse evaluate --dataset data/research \
  --annotations data/annotations/annotations.json \
  --model artifacts/model/model.joblib --output-dir outputs/reproduced-local-test
customerpulse benchmark --workspace . --split test
```

To export a completed all-split run into separate metrics/error/evidence files, choose a new output directory:

```sh
python tools/export_evaluation.py \
  --run outputs/workbench/runs/NEW_RUN.json \
  --output-dir outputs/reproduced-three-method-test
```

Rebuilding the corpus with `python tools/prepare_dataset.py` uses the preserved original 300-message source and deterministic added scenarios. It also rebuilds the explicit author references, so do not run it over manual annotation edits without a backup. `python tools/build_annotator.py` regenerates the offline editor from the active corpus with blank annotations.
