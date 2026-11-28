import os
import tempfile
from pathlib import Path

import pytest

os.environ["LLM_OFFLINE"] = "1"
# Index cache for the whole test session lives in a throwaway directory (never ~/.cache).
os.environ.setdefault("TRIALMATCH_CACHE", tempfile.mkdtemp(prefix="trialmatch-test-"))

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def ctgov_matcher():
    from trialmatch import TrialMatcher

    return TrialMatcher(corpus="ctgov")
