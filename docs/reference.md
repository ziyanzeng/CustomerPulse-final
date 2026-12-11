# Interface and annotation reference

## Email input

UTF-8 JSONL: one object per line with the required fields below. Identifiers must be nonempty and unique within a batch; dates use `YYYY-MM-DD`.

```json
{"email_id":"EIS-104","customer_id":"CUSTOMER-42","date":"2026-12-10","subject":"Pricing","body":"Do you supply flake graphite?"}
```

The SDK accepts `Email` instances or mappings with these fields. It accepts an empty batch; file validation expects valid records. Existing JSONL names and `run_pipeline` arguments remain supported.

## Category meanings

| Identifier | Positive intent |
|---|---|
| `product_interest` | Initial supply, grade/specification, suitability or evaluation inquiry |
| `purchase_plan` | Future purchasing intent or an internally approved future plan |
| `follow_up` | Chasing an existing exchange or promised shipment/document; concrete scheduled call/meeting |
| `quote_request` | Price, quotation, cost estimate or commercial offer request |
| `order_placement` | Firm order actually placed, submitted or released for fulfillment now |
| `complaint` | Current unresolved grievance about product, billing, delivery or service |
| `pricing_discussion` | Discuss, negotiate, clarify or check terms of an existing price/offer |
| `sample_request` | Request a new/additional/replacement material sample for testing |
| `regular` | Routine information, or only negated/cancelled/historical needs |
| `junk` | Unsolicited spam, fraudulent prizes or credential-stealing messages |

Indicative consumption, tonnage, destination and polite first-contact requests for a reply do not establish purchase plans, quotes or follow-ups. A pure pricing or sample request does not additionally imply product interest. Chasing an already requested sample is follow-up. An explicit tentative buying plan conditional on successful tests is a purchase plan; vague future possibilities are not.

Business categories may coexist. Quote requests do not also imply follow-up merely because a written quote or deadline is requested. Internal approval to buy in a future period remains a purchase plan unless the email places a binding order now. These boundaries can be ambiguous in real correspondence; the benchmark is a single reference interpretation.

`regular` and `junk` are each exclusive with all other categories. Empty predictions mean no category passed the model decision policy; they are distinct from regular, incomplete analysis, and unannotated reference data.

## Findings and SDK

A finding contains `email_id`, `customer_id`, `date`, `category`, `evidence`, `start`, `end`, `products`, `quantity` and `timing`. Evidence offsets count Python Unicode code points, with exclusive end. In JavaScript use `Array.from(body).slice(start,end).join('')`, not UTF-16 indexing.

```python
from customerpulse import Analyzer, AnalysisConfig, Email, export_result

config = AnalysisConfig(
    method="tfidf",
    model_path="/absolute/path/to/trusted/model.joblib",
    # Omit threshold to use the frozen per-category values stored in the model.
    product_aliases={"Graphite grade X": ["GX-99", "石墨GX99"]},
)
engine = Analyzer(config)
result = engine.analyze(
    [Email("CIM-88", "ACCT-7", "2026-12-10", "Inquiry", "请提供25吨GX-99的报价。")],
    customer_ids=["ACCT-7"], start_date="2026-12-01", end_date="2026-12-31",
)
record = export_result(result)
# The host application maps record["findings"] to its own EIS/CIM fields.
# No writes to the host system occur here.
```

Methods are `rules`, `tfidf` and `llm`. `AnalysisConfig` accepts explicit rules, aliases, model path, scalar or category-specific thresholds, and provider configuration. `to_dict` / `from_dict` use configuration schema 1; the executable model path is supplied separately. Missing or incompatible models raise `ModelError` and do not silently switch methods.

For Qwen, use `AnalysisConfig(method="llm", llm={"provider":"openai-compatible", "model":"your-model", "base_url":"http://127.0.0.1:8000/v1", "api_key_env":"QWEN_API_KEY"})`. Compatible endpoints must use HTTPS or loopback HTTP; redirects and URLs containing credentials are rejected.

## CLI contracts

`customerpulse --help` lists `analyze`, `validate-data`, `validate-annotations`, `train`, `evaluate`, `benchmark` and `search`.

- `analyze`: explicit input/output paths; optional customer/date filters, saved configuration, model, rule and alias overrides; optional retained insight utilities.
- `validate-data`: strict email/date/encoding/ID checks.
- `validate-annotations`: dataset identity, completion, source and span checks; `--require-complete` gates experiments.
- `train`: explicit dataset/annotation/output directory; optional `--training-config` for one configuration, otherwise a validation grid search.
- `evaluate`: frozen rules/classifier comparison or an explicitly configured language model, with metrics/errors/evidence review and checksums.
- `benchmark`: three-method workspace experiment, selected split, optional method subset and `--fresh-gemini`.
- `search`: BM25 query or related-email lookup, optionally ranked by customer.

Exit codes are 0 success, 2 invalid data/configuration or protected existing output, 3 unavailable model/provider or partial benchmark coverage, and 4 filesystem errors. CLI outputs do not silently replace existing files. Experiment IDs generate distinct outputs automatically. Rules-only commands do not require optional ML or UI packages.

## Offline annotation editor

Open `tools/annotator.html` directly in Chrome. It contains the 1,800 emails with no predicted or prefilled labels. Select categories, then click every supporting sentence for each category. One sentence can support several business labels. Select regular or junk explicitly with evidence when appropriate. Mark uncertainty for review with notes.

Edits autosave in that browser. Export JSON as a portable backup and import it to continue. Import rejects stale dataset identity, duplicate IDs, changed original text and invalid offsets; malformed input leaves current progress unchanged. Browser storage failure remains visible and does not prevent export.

Annotation schema 2 includes dataset ID/version/fingerprint, exact emails and one record per email:

```json
{
  "email_id":"CP001",
  "status":"complete",
  "labels":["product_interest"],
  "evidence":[{"category":"product_interest","text":"Do you supply flake graphite?","start":0,"end":28}],
  "notes":"",
  "no_need":false
}
```

The span above illustrates the structure; actual spans must match an exact segmented sentence in the embedded email. Status is `unannotated`, `draft`, `review` or `complete`. Every completed label requires evidence. Review requires notes. `no_need` is retained for legacy interchange; the ten-category editor uses explicit regular instead. Unfinished rows never become negative training examples. Changed data requires a new identity and browser storage key. The carbon-material corpus has a new ID, version and fingerprint, so software-domain annotations cannot be imported silently.

## Additional source fields

Findings retain the existing `quantity`, `timing` and product fields. Optional `quantity_mentions`, `product_codes`, `price_mentions` and `trade_terms` contain exact `text`, `start` and `end` source spans. Quantity mentions also carry literal `value`, `unit` and `role` (`sample` or `material`). A sample finding's legacy `quantity` selects sample mass, while purchase/quote/order findings select material quantity. Prices remain literal statements, including historical offers; their presence is not a new quote, accepted price or currency guarantee. Empty fields mean no explicit supported extraction.

Browser autosave keeps dataset identity and annotations only to reduce storage use; exported JSON always includes original emails. Import verifies the version, fingerprint, IDs, original text, completion state and evidence offsets. Old dataset annotations are rejected.
