# Implementation handbook

## Boundaries

`Analyzer(AnalysisConfig(...))` is the integration boundary. It validates incoming emails, applies optional customer/date filters, invokes the selected engine, and returns emails, findings and customer summaries. The engine performs no writes to external business systems. Default rules are package resources, so the SDK works after wheel installation outside this repository.

`Workspace(root)` supplies the demonstration and experiment layer. It explicitly loads a dataset, reference annotations and saved settings from that root. `app.py` and the `benchmark` CLI use this same layer. Streamlit is not imported by the analysis engine.

| Module | Responsibility |
|---|---|
| `schemas`, `data_io` | Stable IDs, strict email contracts, date/UTF-8 validation |
| `preprocessing` | Exact sentence spans, English/Chinese punctuation and Unicode offsets |
| `extraction` | Rule matching, exclusions, common explicit-field extraction and disposition policy |
| `classifier` | Training-only TF-IDF fitting, eight logistic classifiers, persistence and threshold inference |
| `llm` | Gemini or compatible provider, LangGraph prepare/extract/validate workflow |
| `annotations` | Dataset identity, completion and exact reference evidence validation |
| `workbench` | Shared saved configurations, experiments, caches, threshold selection and history |
| `evaluation`, `experiments` | Classification metrics, separate evidence agreement, frozen evaluation |
| `retrieval`, `insights` | BM25 retrieval, customer ranking, trends and pending-request utilities |

## Bilingual evidence

Sentence segmentation recognizes English and Chinese terminators and newlines, while keeping decimal numbers such as `2.5` intact without normalizing the source body. Emoji count as one Python character. Repeated sentences have distinct offsets. A finding's evidence is always sliced from its own source body; models never manufacture quotes or offsets.

Products require an explicit configured alias match. Decimal tonne/ton/MT/kg and Chinese 吨/公吨/公斤 quantities, plus explicit timing, are extracted from the same sentence using shared patterns. Unknown product names and unstated dates are left absent. This is explicit field extraction, not a general product catalog or temporal normalization service.

## Rules

Each category defines case-insensitive Python regular expressions plus sentence-level negations. All eight categories and product aliases are validated before use. The UI saves one edited category at a time and rejects invalid expressions.

The baseline packaged rules remain available. `config/tuned_rules.json` records the expanded strategy selected using development and validation examples. It adds raw-material supply and specification vocabulary, separates initial sourcing from procurement commitment, and distinguishes new quotes from chasing an existing quotation. Sentence-level exclusions can miss mixed clauses; such errors remain inspectable.

A shared disposition policy gives `junk` priority, then active business categories, then `regular`. Rules use `regular` as a fallback if no intent matches. The fallback source sentence is not itself proof of semantic correctness. Classifier and language-model uncertainty may instead produce an empty label set. An API failure never becomes a regular prediction.

## TF-IDF and supervised training

Every training sentence becomes a feature row and an eight-bit target vector based on selected reference evidence. Greetings and other unselected sentences have zero targets. TF-IDF learns a vocabulary and inverse-document-frequency statistics from training sentences only. A feature union combines word n-grams with character n-grams, which provide useful features for Chinese without a word tokenizer.

Eight one-vs-rest logistic regressions learn coefficients and intercepts that associate those features with the reference categories. This is supervised classification, not clustering. Each category needs positive and negative training examples.

| Parameter | What changes | Retraining |
|---|---|---|
| `C` | Inverse regularization strength of logistic weights | Yes |
| Word/character n-gram ranges | Text units in the vocabulary | Yes |
| `min_df`, maximum features | Vocabulary inclusion and capacity | Yes |
| `char_weight` | Relative character-feature contribution | Yes |
| `class_weight` | Relative training penalty for label imbalance | Yes |
| Per-category thresholds | Score needed to emit a finding | No |

Scores are not calibrated probability guarantees. Lower thresholds can increase recall and false positives; the exclusive junk policy also creates interactions between categories. Threshold selection evaluates the complete normalized email label set.

The workbench fits a single explicit parameter configuration. `tools/search_classifier.py` explores word and character n-gram ranges, document frequency, class weighting and regularization, then character-feature weights and vocabulary capacity. Each model receives a multi-start per-category threshold search; the winner gets 0.01 refinement. It writes candidates and a winner without silently replacing active settings. `tools/tune_classifier.py` retains the smaller interactive C/threshold sweep. Selection uses validation macro-F1, then micro-F1. The test split never participates. Local timing is recorded in each artifact; it depends on hardware, library versions and cache state.

## Language-model workflow

The LangGraph has three nodes:

1. **prepare:** number exact body sentences and include email ID and subject as context; no annotations are included.
2. **extract:** call Gemini or an OpenAI-compatible endpoint with editable classification instructions and a fixed JSON/evidence protocol.
3. **validate:** reject malformed JSON, unknown/missing/duplicate IDs, invalid categories or sentence indices. Build source findings locally and apply the same exclusive disposition policy.

Gemini receives the response schema. The compatible backend can target a local Qwen deployment through explicit configuration. Model names, temperature, batch size and prompt are configurable; this is inference configuration rather than model-weight training.

Credentials come from named environment variables. Error messages omit credentials and email bodies. Tracing is disabled for these requests. Transient provider failures have bounded retries, with request spacing to reduce bursts. A failed batch remains a visible failure; completed coverage and failed IDs are recorded.

## Saved settings, caches and experiments

`config/workbench.json` is the current shared configuration. Settings replacements are atomic and prior configurations are archived locally. Training produces a new model path, preserving earlier models. Edited training parameters cannot be used with stale weights; dataset, split, reference and parameter fingerprints are checked.

Local results and caches live in `outputs/workbench/`. TF-IDF caches contain a fixed sentence score matrix keyed by model checksum and exact input. A threshold edit reuses it without refitting. Gemini caches require matching prompt/configuration, sentence input and product aliases; fresh-request mode bypasses them. Cache counts are visible. Live Run requests fresh provider inference.

Every experiment stores its configuration, dataset/reference identity, predicted evidence, failures, coverage, measured elapsed time and split/language metrics. Historical results are not relabeled as current after settings change. Independent method buttons invoke only the selected engine. Dashboard comparisons retain each method's source run and signature; Live Run merges only exact unchanged input and marks stale configurations. Runs are ordered by creation timestamp, including multiple runs within one second. Validation leaderboards exclude incomplete coverage and different dataset/reference identities. Bundled reproducible experiments are read from `artifacts/workbench/runs/`.

## Existing retrieval and insight utilities

BM25 tokenization supports English terms, Chinese tokens and product alias expansion. It can rank emails or aggregate customer relevance; related-email lookup excludes the source email. These utilities are retained through SDK/CLI and tested independently of the two-page demo.

Customer insights group findings by customer, derive time buckets, recurring product interest and pending follow-up requests. They summarize extraction results rather than establishing a new reference truth. No downstream CRM action is automatic.

## Operational limits

Caches and exports contain source text and should use the host system's storage policy. Gemini transmits selected text to the configured provider; synthetic demonstration inputs are provided here. Joblib models are executable pickle artifacts and must come from a trusted source. The current UI is a local single-user demonstration, with no HTTP integration service or multi-user access control.
