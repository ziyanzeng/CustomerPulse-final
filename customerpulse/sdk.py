"""Small application boundary suitable for embedding in existing systems."""
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Iterable
from copy import deepcopy

from .data_io import validate_emails
from .extraction import load_rules
from .pipeline import run_pipeline
from .schemas import Email


class ModelError(ValueError):
    """The selected classifier is unavailable or incompatible."""


@dataclass(frozen=True)
class AnalysisConfig:
    method: str = "rules"
    rules: Mapping | str | Path | None = None
    product_aliases: Mapping[str, list[str]] | None = None
    model_path: str | Path | None = None
    threshold: float | None = None
    llm: Mapping | None = None

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or value.get('schema_version') != 1:
            raise ValueError('Unsupported analysis configuration schema')
        allowed = {'schema_version', 'method', 'rules', 'product_aliases', 'threshold', 'llm'}
        if set(value) - allowed:
            raise ValueError('Unknown analysis configuration fields')
        return cls(**{k: v for k, v in value.items() if k != 'schema_version'})

    def to_dict(self):
        return dict(schema_version=1, method=self.method, rules=load_rules(self.rules),
                    product_aliases=self.product_aliases, threshold=self.threshold, llm=self.llm)


class Analyzer:
    """Load resources once; analyze validated batches without external side effects.

    Inputs and outputs retain source identifiers. Evidence offsets address the
    original body in Unicode code points, with an exclusive end position.
    """

    def __init__(self, config: AnalysisConfig | None = None):
        self.config = config or AnalysisConfig()
        if self.config.method not in ("rules", "tfidf", "llm"):
            raise ValueError("method must be rules, tfidf or llm")
        if self.config.threshold is not None and (type(self.config.threshold) not in (int, float) or not 0 < self.config.threshold < 1):
            raise ValueError('threshold must be a number strictly between 0 and 1')
        self.model = None
        if self.config.method == "tfidf":
            if self.config.model_path is None:
                raise ModelError("A trained model_path is required for tfidf")
            from .classifier import load_model
            try:
                self.model = load_model(self.config.model_path)
            except (ValueError, ImportError) as exc:
                raise ModelError(str(exc)) from exc
            if self.config.threshold is not None:
                self.model = dict(self.model, threshold=self.config.threshold)
        source = self.config.rules
        if source is None and self.model is not None:
            source = self.model["rules"]
        self.rules = load_rules(source)
        if self.config.product_aliases is not None:
            self.rules["products"] = deepcopy(dict(self.config.product_aliases))
            self.rules = load_rules(self.rules)

        self.llm_engine = None
        if self.config.method == 'llm':
            from .llm import LLMConfig, LLMEngine
            self.llm_engine = LLMEngine(LLMConfig.from_dict(self.config.llm), self.rules)

    def analyze(self, emails: Iterable[Email | Mapping], *, customer_ids=None,
                start_date: str | None = None, end_date: str | None = None):
        records = validate_emails(emails)
        return run_pipeline(records, customer_ids, start_date, end_date,
                            method=self.config.method, model=self.model, rules=self.rules, engine=self.llm_engine)
