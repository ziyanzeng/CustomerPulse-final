# CustomerPulse

CustomerPulse accepts English or Chinese carbon-material and graphite customer emails and returns ten intent categories with exact source evidence. Use the installable Python SDK or CLI in another system, or demonstrate the same engine in the Streamlit workbench.

- **Run on existing dataset:** compare Rules, TF-IDF and Gemini against reference annotations; inspect errors; tune each method; retain reproducible experiment history.
- **Live Run:** enter an unseen email and run one method or all three methods with the saved configuration. Results show labels, evidence, explicit products, material/sample quantities, product codes, literal prices, trade terms and timing.
- **Dataset:** browse all reference-annotated emails, 20 per page. Each row starts collapsed; expand it to read the full email, labels, evidence spans and annotation notes. Use Previous, Next or the page number to navigate.

The categories are `product_interest`, `purchase_plan`, `follow_up`, `quote_request`, `order_placement`, `complaint`, `pricing_discussion`, `sample_request`, `regular` and `junk`. Business intents may coexist; `regular` and `junk` are exclusive dispositions. Customer and email IDs pass through unchanged. There are no automatic updates to business systems.

## Install and launch

Python 3.12 is the tested environment; the package supports Python 3.11+.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python tools/launch_demo.py
```

Open [the local workbench](http://127.0.0.1:8501). On macOS, `Start-CustomerPulse.command` also launches it after installation. To enable fresh Gemini requests, set `GEMINI_API_KEY` in the process environment before launch. The launcher also accepts an explicit `CUSTOMERPULSE_API_KEY_FILE` environment variable. Credentials are not included in the repository or exported settings.

A minimal rules-only installation is `pip install .`. Optional extras are `[ml]`, `[llm]`, `[ui]` and `[dev]`. Install all runtime extras with `pip install '.[ml,llm,ui]'`.

## Demonstrate the workflow

1. Open **Run on existing dataset**. The bundled experiments are available immediately. Choose **Entire dataset** and **Run all three methods** to rerun all 1,800 emails. The separate **Run Rules**, **Run TF-IDF classifier** and **Run Gemini** buttons execute just that method; the other result cards retain their saved outputs with configuration provenance. Saved matching Gemini responses may be reused; check **Make fresh Gemini API requests** to call the provider again.
2. Compare precision, recall, micro/macro-F1, exact match and evidence agreement. Switch between English and Chinese, and inspect individual mistakes against the reference sentences.
3. Open **Rules tuning** to edit intent/negation regular expressions and product aliases.
4. Open **TF-IDF tuning** to change regularization or text features and retrain. Changing only thresholds reuses model scores. Inspect learned feature weights, or select category-specific thresholds on validation.
5. Open **Gemini tuning** to edit classification instructions, model name, temperature or batch size.
6. Use **Experiment history** to compare validation trials or apply the best recorded validation configuration for each method.
7. Switch to **Live Run**, enter an email and press **Run** for all methods or a method-specific button. Each uses its own saved settings. Independent results accumulate for identical input; editing the email clears the previous comparison when rerun. There is no accuracy score for unlabeled live input.

## CLI

```sh
customerpulse validate-data --input data/research/emails.jsonl
customerpulse validate-annotations --dataset data/research \
  --annotations data/annotations/annotations.json --require-complete
customerpulse analyze --input data/research/emails.jsonl \
  --rules config/tuned_rules.json --output outputs/rules.json
customerpulse analyze --input data/research/emails.jsonl \
  --config config/selected-analysis.json --model artifacts/model/model.joblib \
  --output outputs/classifier.json
customerpulse analyze --input data/research/emails.jsonl \
  --config config/gemini.json --output outputs/gemini.json
customerpulse benchmark --workspace . --split validation
customerpulse benchmark --workspace . --split all --fresh-gemini
```

Use a new output path for each CLI export. Benchmark runs automatically receive unique IDs. To reproduce local classifier selection, run `python tools/search_classifier.py --output outputs/new-search`; it searches training features, regularization, class weights and validation thresholds without changing active settings. Every trial is retained. Add `--apply` to explicitly activate the winner and rescore TF-IDF validation. See [evaluation and reproduction](docs/evaluation.md) for the frozen comparison.

## SDK

```python
from customerpulse import Analyzer, AnalysisConfig, Email, export_result

engine = Analyzer(AnalysisConfig(method="rules"))
result = engine.analyze([
    Email("EIS-104", "CUSTOMER-42", "2026-12-10", "Pricing",
          "我们正在评估鳞片石墨。请提供20吨鳞片石墨的报价。")
])
structured_output = export_result(result)
```

Every finding identifies its source email/customer and stores `body[start:end] == evidence`. Offsets count Unicode code points; `end` is exclusive. SDK use does not require Streamlit or a repository working directory. [API, data contracts and integration examples](docs/reference.md).

## Data and scope

The active corpus is **carbon-business v5.0.0**: **1,800 synthetic emails, 900 English and 900 Chinese**, split into **1,080 train / 540 validation / 180 test**. Each of six industries has 300 emails. Customer groups and paired English/Chinese variants stay within one split. Previously inspected examples are confined to training; 100 legacy training slots were replaced with explicit intent-boundary contrasts.

Industries: brake pads, recarburizer blending, metal smelting, specialty materials, drilling and foundries. Materials include flake graphite, synthetic graphite, graphite powder, graphitized petroleum coke, calcined petroleum coke and carbon additives. The active corpus contains no software-procurement messages. Previous-domain models and results are excluded from the current dashboard.

Reference categories and exact evidence spans are assigned alongside the fictional scenarios; independent review is pending. The corpus uses prescribed fictional scenarios and frozen language variations. Broad scenario patterns remain shared, and Gemini supplied language variation as well as being an evaluated method; this can favor its style. Scores are controlled development evidence, not demonstrated performance on real enterprise email. Earlier-domain scores are not comparable. Initial supplier inquiries remain product interest even when they state indicative volume and invite a reply; only explicit price actions, a purchase plan or an existing follow-up creates those additional categories. Asking for a new sample is distinct from chasing an existing sample. Discussing an existing offer differs from requesting a new quotation.

`tools/annotator.html` is a standalone offline editor containing the full corpus with blank labels. It supports exact evidence selection, browser autosave and validated JSON import/export. Historical 30-message mechanics fixtures remain only under `tests/fixtures`; other datasets are absent from the active product.

## Verification and technical handbook

```sh
python -m unittest discover -s tests -v
npm ci --ignore-scripts
npm test
python -m build
```

- [Implementation and architecture](docs/implementation.md)
- [SDK / CLI / annotation contracts](docs/reference.md)
- [Evaluation, limitations and reproduction](docs/evaluation.md)

The SDK retains customer summaries, BM25 email/customer retrieval and trend utilities. The demonstration focuses on the two requested analysis workflows. EIS/CIM field mapping, authorization, storage policies and acceptance against real records remain integration work. No HTTP service is included.
