"""Public, UI-independent CustomerPulse interface."""
__version__ = "2.1.0"

from .sdk import Analyzer, AnalysisConfig, ModelError
from .schemas import Email, Finding, CustomerSummary, CATEGORIES
from .pipeline import export_result
from .insights import build_insights
from .retrieval import BM25Index, tokenize

__all__ = ["Analyzer", "AnalysisConfig", "ModelError", "Email", "Finding",
           "CustomerSummary", "CATEGORIES", "export_result", "build_insights",
           "BM25Index", "tokenize", "__version__"]
