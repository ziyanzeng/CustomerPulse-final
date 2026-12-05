# Software verification record

Release verification date: December 5, 2026. Software checks are distinct from model scores.

- Original 15 Python tests retained; 48 Python tests pass across data contracts, bilingual offsets, strict annotation imports, group isolation, persistence, CLI/SDK/GUI behavior, full training/evaluation and provider contract failures.
- Eight JavaScript tests pass against the generated single-file HTML in jsdom, including a file URL, autosave/refresh, export/import equivalence, multilabel evidence, explicit negatives, review states, bad JSON, duplicate IDs, stale source text and storage failure.
- All 300 annotation records were selected through the Chrome interface, exported, and validated by Python: train 180, validation 60, test 60, all complete. No model predictions were shown by the tool. Refresh recovery was observed during annotation.
- Chrome loopback demo: original and bilingual datasets render; both rules and the delivered classifier execute. Chinese source evidence, exact positions and explicit quantity/timing were inspected. A live Gemini GUI run completed for five selected emails; its downloaded JSON passed exact-source checks. The provider is invoked only through an explicit Run action, covered by an automated GUI test.
- Live Gemini calls completed validation, frozen test and external intent diagnostic runs. Qwen-compatible request/response behavior is tested with a mocked provider; no live Qwen server is claimed.
- Direct-file Chrome navigation could not be tested through the browser tool's allowed protocols. The artifact is designed for double-click use and file-URL DOM tests pass.
- Native Chrome JSON re-import was blocked by the extension's disabled file-URL access. No browser security setting was changed. Export/import equivalence is covered by the JavaScript suite, but that native browser acceptance step remains unverified.

Reproduce with `python -m unittest discover -s tests -v` and `npm ci --ignore-scripts && npm test`.

Build/install checks and release checksums are recorded in `artifacts/release-verification.json`. A clean wheel installation is checked from outside the source tree, without optional dependencies, then with the classification dependencies for saved-model loading. The wheel includes the default rule resource; data and the demo remain repository/sdist assets.

No independent reference-label adjudication or real EIS/CIM deployment has been performed. `support_review` fields in evidence-review artifacts remain available for subsequent semantic review.
