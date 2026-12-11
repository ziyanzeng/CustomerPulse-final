# Evaluation and reproduction

Active corpus: `customerpulse-carbon-materials-600`, version `4.0.1`. Previous software-domain data and scores are excluded from the current release.

## Dataset and reference protocol

600 fictional emails cover brake pads, recarburizer blending, metal smelting, specialty materials, drilling and foundries. Each industry has 100 emails across ten customer/scenario groups. Every group has five English and five Chinese emails. Materials include flake and synthetic graphite, graphite powder, graphitized and calcined petroleum coke, and carbon additives. Specifications, volumes, companies and transactions are synthetic customer scenarios, not material recommendations.

| Split | Emails | English | Chinese | Groups |
|---|---:|---:|---:|---:|
| Train | 360 | 180 | 180 | 36 |
| Validation | 180 | 90 | 90 | 18 |
| Test | 60 | 30 | 30 | 6 |

Each industry contributes 6/3/1 groups. Customer/scenario groups and paired wording variants stay in one split. Wording banks are separated before experimentation. Every category has positive examples in both languages in every split, with equal per-category language support. Automated checks enforce these constraints. Similar task structures and material terms still occur throughout.

Exact reference labels and spans are assigned alongside scenarios, independently of evaluated predictions. Independent adjudication and semantic support review remain pending. Complete interchange records mean usable scenario references, not independent human verification. The blank offline editor is available for review. Initial supply inquiries may include indicative tonnage and courtesy closings without acquiring purchase, quote or follow-up labels.

General industry terminology was checked against [Asbury materials](https://www.asbury.com/materials/graphite/), [friction applications](https://www.asbury.com/applications/friction-products/) and [drilling applications](https://www.asbury.com/applications/drilling/). Corpus sentences are fictional, not copied vendor messages.

## Validation-only selection

The expanded TF-IDF search evaluated **870 model configurations** and **935,838 threshold combinations** in 165.1 seconds on the recorded local environment. Vocabulary, IDF and logistic weights use training sentences only. Selection maximizes validation email macro-F1, then micro-F1, after the shared disposition policy. No test metrics participate.

| TF-IDF configuration | Precision | Recall | Micro F1 | Macro F1 |
|---|---:|---:|---:|---:|
| Default parameters, threshold 0.5 | 98.2% | 49.5% | 65.8% | 60.3% |
| Selected search result | 91.7% | 92.6% | 92.2% | 92.2% |

Selected training parameters:

```json
{
  "C": 30.0,
  "word_max_ngram": 3,
  "char_min_ngram": 1,
  "char_max_ngram": 3,
  "min_df": 4,
  "word_max_features": 500,
  "char_max_features": 1500,
  "class_weight": "balanced",
  "char_weight": 2.0
}
```

Selected category thresholds:

```json
{
  "product_interest": 0.15,
  "purchase_plan": 0.2,
  "follow_up": 0.1,
  "quote_request": 0.12,
  "order_placement": 0.6,
  "complaint": 0.55,
  "regular": 0.19,
  "junk": 0.2
}
```

All candidates and validation metrics are retained in `artifacts/tuning/search-report.json`. The default-parameter model and a reproducible validation run are retained separately. Searching many configurations on a small synthetic validation set can overfit that set; the winner is the best tried configuration, not a global optimum.

Rules, prompt, aliases, selected model and thresholds were frozen before the final all-split comparison. `artifacts/workbench/freeze.json` records the freeze. The final comparison reuses Gemini responses only for identical inputs and configuration; remote inference is not guaranteed bit-for-bit reproducible.

## Frozen held-out comparison

Source experiment: `20261211T005404-e2db20ea`. All three methods completed the same 60 test emails. These are synthetic held-out scenarios, not real enterprise messages.

| Method | Precision | Recall | Micro F1 | Macro F1 | Exact match |
|---|---:|---:|---:|---:|---:|
| rules | 71.4% | 62.5% | 66.7% | 71.1% | 60.0% |
| tfidf | 84.7% | 84.7% | 84.7% | 80.9% | 70.0% |
| gemini | 100.0% | 98.6% | 99.3% | 98.9% | 98.3% |

| Language | Method | Precision | Recall | Micro F1 | Macro F1 |
|---|---|---:|---:|---:|---:|
| en | rules | 65.6% | 58.3% | 61.8% | 65.0% |
| en | tfidf | 80.0% | 77.8% | 78.9% | 73.9% |
| en | gemini | 100.0% | 97.2% | 98.6% | 97.5% |
| zh | rules | 77.4% | 66.7% | 71.6% | 75.8% |
| zh | tfidf | 89.2% | 91.7% | 90.4% | 87.0% |
| zh | gemini | 100.0% | 100.0% | 100.0% | 100.0% |

Per-category precision/recall/F1, confusion counts, errors and language results are in `artifacts/evaluation/metrics.json` and `errors.json`. Exact evidence-text integrity is checked separately from category-and-span agreement. `evidence-review.json` leaves semantic support review unset; exact quotations do not by themselves prove the interpretation is correct.

Live regression fixtures include the reported initial mineral inquiry and alternative English/Chinese material inquiries. They are development checks outside the 600-email corpus, not another held-out performance score. Classifiers can still miss unfamiliar wording or add a weakly supported label. Further improvement requires more varied reviewed examples rather than assuming synthetic scores guarantee generalization.

## Reproduce

Use `requirements-lock.txt` for the recorded Python environment. Set `GEMINI_API_KEY` only for fresh remote requests. Never put credentials in settings or artifacts.

```sh
customerpulse validate-data --input data/research/emails.jsonl
customerpulse validate-annotations --dataset data/research \
  --annotations data/annotations/annotations.json --require-complete
# Re-evaluate the delivered frozen model locally:
customerpulse evaluate --dataset data/research \
  --annotations data/annotations/annotations.json \
  --model artifacts/model/model.joblib --output-dir outputs/reproduced-local
# Re-run all frozen methods, then export the new run:
customerpulse benchmark --workspace . --split all
python tools/export_evaluation.py --run outputs/workbench/runs/NEW_RUN.json \
  --output-dir outputs/reproduced-comparison
# Start a new validation-only search; does not change active settings:
python tools/search_classifier.py --output outputs/new-search
# To explicitly activate a new winner and rescore TF-IDF validation:
python tools/search_classifier.py --output outputs/new-applied-search --apply
```

Use new output paths. Starting a new tuning cycle after seeing test results requires a new unseen holdout before making a fresh performance claim. JSON results retain dataset/reference fingerprints, parameters, source evidence, coverage and timings; the run manifest includes input/output checksums and reproduction commands.

`python tools/prepare_dataset.py` deterministically rebuilds the corpus and scenario references and replaces their files. Back up manual review edits before running it. `python tools/build_annotator.py` rebuilds the offline editor with blank labels and a versioned browser storage key. The old-domain annotation identity is rejected.
