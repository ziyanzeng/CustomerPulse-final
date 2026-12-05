# CustomerPulse

CustomerPulse reads English or Chinese emails and returns customer needs with exact source evidence. Use the installed CLI, embed the Python `Analyzer` in another system, or demonstrate the same engine in Streamlit.

Three interchangeable methods are included: configurable rules, a trained word/character TF-IDF classifier, and a LangGraph extraction workflow backed by Gemini or a Qwen-compatible endpoint. Findings retain email/customer IDs, dates, categories, original text and Unicode offsets. Product, quantity and timing fields come from explicit text.

## Install and run

Python 3.12 is the verified environment. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
customerpulse analyze --input data/sample/emails.jsonl --output outputs/rules.json
customerpulse analyze --input data/research/emails.jsonl --method tfidf \
  --model artifacts/model/model.joblib --output outputs/classifier.json
python tools/launch_demo.py
```

Open http://127.0.0.1:8501. On macOS, `Start-CustomerPulse.command` starts an installed environment. The GUI supports four sample datasets, JSONL uploads, customer/date filters, method selection, product aliases, additional rule phrases, classifier thresholds, configuration import/export, evidence inspection and JSON downloads. Language-model calls require an explicit **Run** click.

For a minimal rules-only installation, install the wheel without extras. Optional dependencies are `[ml]`, `[ui]`, `[llm]` and `[dev]`. The wheel works outside this checkout; demonstration data and `app.py` are repository assets.

## Gemini and Qwen

Set `GEMINI_API_KEY` in your environment, then:

```sh
customerpulse analyze --input data/sample/emails.jsonl --config config/gemini.json --output outputs/gemini.json
```

For the demo launcher, `CUSTOMERPULSE_API_KEY_FILE` can point to your own credential file instead. Credentials are never stored in configuration exports or release artifacts. Gemini sends the selected email text to Google's API. Rules and TF-IDF remain local.

`config/qwen.example.json` selects an OpenAI-compatible endpoint and model name. Point it to your own Qwen server, then pass it with `--config`. The adapter has automated contract tests; a live Qwen deployment is not included or claimed as verified.

## Python integration

```python
from customerpulse import Analyzer, AnalysisConfig, Email, export_result

engine = Analyzer(AnalysisConfig(product_aliases={"InventoryPro": ["InventoryPro", "库存通"]}))
result = engine.analyze([
    Email("EIS-mail-42", "CIM-customer-7", "2026-12-05", "Order planning",
          "我们计划下个月购买12套库存通。请发送报价。")
])
records = export_result(result)
```

The package performs no writes to EIS/CIM. The caller maps fields, chooses a method and decides how to store results. See the [Technical Handbook](docs/technical-handbook.md) for contracts, configuration, failure handling and an integration example.

## Data, annotation and reproduction

- `data/sample`: original 30-email demonstration set.
- `data/research`: 300 synthetic emails, 150 English / 150 Chinese; fixed 180/60/60 split by customer/scenario group.
- `data/annotations/annotations.json`: completed reference labels and sentence evidence, exported from the offline tool.
- `data/legacy/english-v1`: preserved earlier English corpus.
- `data/external`: separately sampled Kaggle synthetic prose and Enron-derived intent excerpts, with provenance and licenses.
- `tools/annotator.html`: standalone English annotation UI; no installation or network needed. [Annotation guide](docs/annotation-guide.md).

```sh
customerpulse validate-data --input data/research/emails.jsonl
customerpulse validate-annotations --dataset data/research --annotations data/annotations/annotations.json --require-complete
customerpulse train --dataset data/research --annotations data/annotations/annotations.json --output-dir outputs/new-model
customerpulse evaluate --dataset data/research --annotations data/annotations/annotations.json \
  --model outputs/new-model/model.joblib --output-dir outputs/new-evaluation
customerpulse evaluate --dataset data/research --annotations data/annotations/annotations.json \
  --config config/gemini.json --output-dir outputs/new-gemini-evaluation
```

Existing outputs are protected. Reference annotations are never passed to inference. Parameters were selected on training/validation data before test evaluation; do not tune against the released test errors.

| Frozen 60-email synthetic test | Macro-F1 | Micro-F1 |
|---|---:|---:|
| Rules | 0.812 | 0.812 |
| TF-IDF | 0.974 | 0.975 |
| Gemini 3.5 Flash Lite | 0.951 | 0.951 |

These are results on a small, templated synthetic corpus with one reference annotation set and no independent adjudication. They do not establish production accuracy. External transfer diagnostics and evidence agreement are reported separately in the [handbook](docs/technical-handbook.md). The package is an integration foundation; actual EIS/CIM mapping and acceptance on business mail remain necessary.

## Verification and packaging

```sh
python -m unittest discover -s tests -v
npm ci --ignore-scripts
npm test
python -m build
```

See [verification](docs/verification.md) for observed checks and browser limitations. Release artifacts include the trained model, metadata, metrics, errors, evidence review, configurations and run manifests. Load only trusted `joblib` files: that format uses executable pickle serialization.
