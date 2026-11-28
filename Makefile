install: ; pip install -e ".[dev]"
test: ; LLM_OFFLINE=1 pytest -q
lint: ; ruff check src tests
ingest: ; trialmatch ingest --per-condition 60
index: ; trialmatch index
eval: ; trialmatch eval --out data/eval/results.json
run: ; uvicorn trialmatch.api:app --reload
.PHONY: install test lint ingest index eval run
