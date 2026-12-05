"""Public, UI-independent CustomerPulse interface."""
__version__ = "1.0.0"

from .sdk import Analyzer, AnalysisConfig, ModelError
from .schemas import Email, Finding, CustomerSummary, CATEGORIES
from .pipeline import export_result

__all__ = ["Analyzer", "AnalysisConfig", "ModelError", "Email", "Finding",
           "CustomerSummary", "CATEGORIES", "export_result", "__version__"]
