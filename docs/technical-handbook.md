# CustomerPulse Technical Handbook

## Architecture and integration boundary

`JSONL / SDK → validation → customer/date filtering → analysis backend → evidence findings → customer summaries → JSON / GUI`.

The `Analyzer` owns explicit configuration and loads resources once. Rules ship inside the Python package, resolved through `importlib.resources`; importing or using rules does not depend on the working directory or Streamlit. `run_pipeline` preserves its positional arguments and original `rules`/`tfidf` behavior; optional LLM execution uses an explicit engine. The CLI, GUI and SDK share the same analysis and summary implementation.

The three backends share `Finding`. Rules match sentence patterns with category-specific exclusions. TF-IDF uses word 1–2-grams plus character 2–4-grams and multilabel logistic regression. The LLM backend uses LangGraph nodes `prepare → extract → validate`: prepare numbers source sentences, extract asks Gemini or a compatible endpoint for sentence IDs and categories, and validate derives source text and offsets locally. Missing emails, duplicate IDs, unknown categories, invalid indices and malformed responses reject the entire batch. No fallback silently substitutes another method.

This applies course concepts in a reusable email-analysis pipeline: text preprocessing, vector-space features, supervised classification, precision/recall evaluation, and the graph/provider separation used for the earlier video workflow. The current product does not require a retrieval-augmented question-answering layer. Explorer search is a case-insensitive substring filter; it is not BM25 retrieval.

There is no HTTP service or automatic CRM update. An EIS/CIM adapter should map its record IDs into `email_id` and `customer_id`, preserve the exact analyzed body, invoke `Analyzer`, and persist the resulting versioned records through the host system's own transaction and authorization mechanisms. Decide upstream whether to remove quoted threads/signatures; changing the body after analysis invalidates evidence positions.

```python
from customerpulse import Analyzer, AnalysisConfig, export_result

engine = Analyzer(AnalysisConfig(method="tfidf", model_path="/models/customerpulse/model.joblib"))
# rows contains dictionaries with the five required Email fields.
result = engine.analyze(rows, customer_ids=["customer-123"],
                        start_date="2026-12-01", end_date="2026-12-31")
payload = export_result(result)
# The caller explicitly maps/persists payload in its own system.
```

## Installation and dependency boundaries

Python >=3.11 is declared; Python 3.12/macOS arm64 is the verified environment. `pip install customerpulse-1.0.0-py3-none-any.whl` installs a dependency-free rules engine and the `customerpulse` command. Install wheel extras `[ml]`, `[ui]` or `[llm]` when needed. `requirements-lock.txt` records the complete verified development/demo environment; `requirements.txt` includes it. The repository supplies `app.py`, datasets and the frozen model. Wheel installation does not copy these large research assets into site-packages.

`Start-CustomerPulse.command` uses the repository `.venv`. `python tools/launch_demo.py` binds the demo to loopback and disables usage telemetry. Set `GEMINI_API_KEY`, or set `CUSTOMERPULSE_API_KEY_FILE` to a credential file for the launcher. No key is bundled. A clean installation of the core can run rules while optional libraries are absent.

## Data contracts

Each UTF-8 JSONL line is an object with five required nonempty strings: `email_id`, `customer_id`, `date`, `subject`, `body`. Dates must be valid `YYYY-MM-DD`. Duplicate email IDs reject the input; unknown extra fields are ignored for backward compatibility. UTF-8 BOM is accepted. IDs are retained exactly. The SDK also accepts `Email` instances and dictionary iterables, including an empty batch. File-based inputs reject an empty file.

Results contain `emails`, `findings` and `summaries`. A finding contains original IDs/date, one category (`product_interest`, `purchase_plan`, `follow_up`), `evidence`, `start`, `end`, a list of canonical product names, and optional quantity/timing strings. `body[start:end] == evidence` always holds. Offsets count Unicode code points, not UTF-8 bytes or JavaScript UTF-16 units. Customer summaries group findings without generating unsupported facts.

Segmentation recognizes `. ! ? 。 ！ ？` and line breaks, preserves original characters and trims sentence-edge whitespace while retaining their original positions. Repeated sentences remain separate. Abbreviations, quoted threads and complex clauses are known limitations. Quantities require explicit digits and recognized units; timing extraction recognizes a limited set of literal expressions and does not turn relative dates into inferred calendar dates. Product aliases are configured explicitly and do not appear merely because a model guessed them.

## Configuration and CLI

An exported configuration has `schema_version: 1`, `method`, optional `rules`, `product_aliases`, `threshold`, and `llm`. Rule specifications contain all three categories, each with regex `patterns` and `negations`, and a product-to-alias map. `product_aliases` replaces that map. The GUI's additional-phrase controls escape literal text before appending patterns. Configured aliases apply to explicit-field extraction for every backend; rule phrases affect rules only. The classifier threshold affects inference without modifying the saved model or published benchmark.

LLM configuration specifies `provider` (`gemini` or `openai-compatible`), explicit `model`, `api_key_env`, `batch_size` and `timeout_seconds`. Compatible providers also require `base_url`. HTTPS is required except for loopback HTTP, with no embedded credentials or query strings. Gemini uses the official SDK endpoint. The Qwen example targets a locally operated OpenAI-compatible server; deploy and validate that server separately.

| Command | Contract |
|---|---|
| `analyze --input PATH --output PATH` | Defaults to rules; accepts `--method`, `--config`, `--model`, `--rules`, `--products`, `--threshold`, repeated `--customer`, `--start-date`, `--end-date` and LLM provider overrides |
| `validate-data --input PATH` | Validates text, IDs and dates; reports counts |
| `validate-annotations --dataset DIR --annotations PATH [--require-complete]` | Validates corpus identity, all original text, status and source evidence |
| `train --dataset DIR --annotations PATH --output-dir DIR [--rules PATH]` | Uses train/validation only; writes model and metadata |
| `evaluate --dataset DIR --annotations PATH --model PATH --output-dir DIR` | Frozen rules/TF-IDF comparison on test |
| `evaluate --dataset DIR --annotations PATH --config PATH --output-dir DIR [--split validation]` | LLM evaluation with configuration/prompt frozen before calls; defaults to test |

Explicit flags override imported configuration. Existing outputs are rejected; select a new output path. Writes use a temporary file, fsync and atomic publication. Multi-file runs may leave a completed earlier artifact if a later write/call fails; no incomplete metrics are presented as successful. LLM evaluation writes its frozen configuration before any remote request, so retry into a new directory after failure.

Exit codes are 0 success, 2 invalid input/configuration, 3 unavailable model/provider/dependencies, 4 filesystem failure. Runtime diagnostics exclude email bodies; model API exception text is not echoed. LLM requests retry transient status codes at most three times with bounded backoff. LangGraph tracing is explicitly disabled for these calls. API responses may still be semantically wrong; sentence validation guarantees source identity, not that a sentence entails a category.

## Annotation and dataset lifecycle

The bilingual corpus has 30 customer/scenario groups, ten emails per group and five emails per language per group. Splits contain 180/60/60 emails (90/30/30 in each language). Customers, scenario families and paired language variants never cross splits. The original 30-email demo is separate. The earlier 300-email English corpus is preserved under `data/legacy/english-v1`.

The standalone HTML starts without answers or predictions. All 300 release records were selected through its sentence-evidence interface and exported to `data/annotations/annotations.json`, with notes on ambiguous distinctions. Structural validation checks identity, exact text and offsets. This is a single reference annotation set with no independent adjudication or inter-rater reliability estimate. A complete negative explicitly sets `no_need`; unannotated and review records cannot enter evaluation as negatives.

`tools/prepare_dataset.py` and `tools/build_annotator.py` reproduce data and the offline artifact. Changing text requires a new dataset version and fresh labels; never regenerate a modified corpus underneath existing annotations. Browser storage keys include dataset identity. The legacy generator writes only its legacy directory.

## Model lifecycle and frozen results

Vocabulary, IDF and logistic-regression weights are fitted on training sentences only. Validation searches C ∈ {0.1, 1, 10} and a shared threshold ∈ {0.35, 0.5, 0.65}; selection maximizes validation email macro-F1 with deterministic tie breaks. Selected C=10 and threshold=0.35. Seed=410. Metadata includes input digests, split identity, training/validation IDs, features, dependency versions and selection results. The saved rules are frozen alongside the classifier. Evaluation rejects changed training/validation labels or split identity.

Gemini uses model `gemini-3.5-flash-lite`, temperature 0, five-email batches and the release prompt. Validation was inspected before the unchanged prompt/configuration was used on the test set. One interrupted API attempt produced no report; a retry with transient-error handling completed. Remote service/model behavior can change despite a fixed name and temperature. Saved predictions permit rescoring the recorded run without another API call.

| Method | Overall macro-F1 | Micro-F1 | English macro-F1 | Chinese macro-F1 |
|---|---:|---:|---:|---:|
| Rules | 0.8121 | 0.8120 | 0.5308 | 0.9867 |
| TF-IDF | 0.9744 | 0.9750 | 0.9867 | 0.9630 |
| Gemini | 0.9506 | 0.9506 | 0.9630 | 0.9383 |

Per-category precision, recall, F1 and counts are in `artifacts/evaluation/metrics.json` and `artifacts/gemini-test/metrics.json`. Error cases, sentence evidence and run manifests are adjacent. Rules missed held-out English paraphrases; TF-IDF and Gemini sometimes treated follow-up requests as additional product interest. These observations describe frozen results; the release was not tuned on those errors.

Evidence is evaluated separately. All three methods have 100% exact-source integrity. Sentence/category macro-F1 is 0.8091 (rules), 0.9630 (TF-IDF), and 0.9101 (Gemini). Reference-supported predicted spans are respectively 57/58, 84/90, and 83/99. This is reference-span agreement, not independent factuality verification. `support_review` is unfilled for separate semantic adjudication rather than fabricated reviewer judgments.

The corpus is small and templated, with repeated structural patterns and a small product vocabulary. Group isolation reduces direct leakage but does not remove template similarity. Scores should not be used as enterprise readiness claims. Repeated test-driven optimization would invalidate the reported holdout interpretation.

## External data and transfer diagnostics

The [Kaggle dataset](https://www.kaggle.com/datasets/fenilsonani/email-data-for-email-classification) is itself synthetic: random content snippets and broad address/topic categories. Version 1 contains 20,000 rows and declares Apache-2.0. A seed-410 sample of 100 rows is preserved with original row indices and checksums. Source categories are not mapped to the three demand labels. Rules emitted no positives; TF-IDF emitted product interest for 26, purchase plans for 4 and follow-ups for 28 emails. Gemini emitted no positives on the same 100 rows (20-email batches reduced request count after a transient rate limit). These are descriptive output counts, not accuracy or a measured false-positive rate.

The [Library of Congress item](https://www.loc.gov/item/2018487913/) catalogs the [CMU Enron corpus](https://www.cs.cmu.edu/~enron/). Rather than bundling its full archive, this release uses the smaller [intent subset linked by CMU](https://github.com/Charlie9/enron_intent_dataset_verified), pinned at commit `766ea1bdd9d54875eff4b3ed229fc39ae4dc3c39`. Its MIT notice and source criteria are preserved. It contains action/response labels rather than our three categories. We filter for short business-related excerpts without direct contact details or selected sensitive terms, then select 30 lines from each class using seed 410. Source lines/checksums are recorded. Local IDs, subject and the placeholder date `2000-01-01` are assigned; this is not a chronological or representative full-mail evaluation. The subset is upstream-described as Enron-derived; its provenance is not independently authenticated.

| Predicted follow-up versus upstream action-intent proxy | Precision | Recall | F1 |
|---|---:|---:|---:|
| Rules | 0.000 | 0.000 | 0.000 |
| TF-IDF | 0.611 | 0.367 | 0.458 |
| Gemini | 0.857 | 0.600 | 0.706 |

The upstream definition includes future meeting suggestions that our stricter explicit-request policy may omit. Product interest and purchase plans are unannotated. This diagnostic demonstrates transfer limitations and cannot replace a target-task labeled real-email test. No external samples were used for training or prompt/rule tuning. External artifacts remain separate from the 60-email synthetic benchmark.

```sh
python tools/prepare_external.py kaggle --output outputs/new-kaggle
python tools/prepare_external.py enron --output outputs/new-enron
python tools/evaluate_external.py --dataset data/external/enron \
  --model artifacts/model/model.joblib --llm-config config/gemini.json --output outputs/new-enron-results.json
```

Dataset copies retain provenance and required notices. Do not treat a catalog's availability as a blanket license for all underlying mail. Use host-system access controls and a separately reviewed business corpus before operational deployment.

## Reproduction and acceptance

Run the commands in README in a clean Python 3.12 environment. `artifacts/*/run-manifest.json` records configuration, checksums and commands; `requirements-lock.txt` pins the verified environment. Reproduction writes new directories. Model serialization requires matching scikit-learn versions and trusted joblib input. The SDK retains raw identifiers but does not implement host-system transactions, access control, retention rules or customer-field mapping.

See `docs/verification.md` for software and browser acceptance. Future acceptance should use independently reviewed EIS/CIM examples, domain aliases, quoted-thread handling and business-specific error tolerances. This release establishes reusable interfaces and reproducible prototype evidence, not completed live-system integration.

References: [Python packaging](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/), [scikit-learn text features](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction), [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api), [Gemini structured output](https://aistudio.google.com/docs/structured-output), [Qwen vLLM deployment](https://qwen.readthedocs.io/en/latest/deployment/vllm.html).
