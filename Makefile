install: ; pip install -e ".[dev]"
test: ; LLM_OFFLINE=1 pytest -q
lint: ; ruff check src tests
eval: ; trialmatch eval
run: ; uvicorn trialmatch.api:app --reload
.PHONY: install test lint eval run
