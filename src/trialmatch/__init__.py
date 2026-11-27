"""TrialMatch: hybrid-retrieval + LLM criterion reasoning for clinical trial matching."""
from .matcher import TrialMatcher, load_trials

__all__ = ["TrialMatcher", "load_trials"]
__version__ = "0.1.0"
