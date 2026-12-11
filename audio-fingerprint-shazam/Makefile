# Common commands for audio-fingerprint-shazam.
# Windows users: `make` works under Git Bash / WSL; on bare PowerShell run
# the underlying commands manually (each recipe is one or two lines).

.PHONY: help install install-api test test-unit test-integration test-e2e \
        test-api test-perf test-fast coverage lint typecheck check \
        index-sample run-api run-demo examples demo verify clean fixtures

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "} {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Editable install with dev extras
	pip install -e ".[dev]"

test:  ## Run the full structured test suite (unit+integration+e2e+api)
	pytest tests/unit tests/integration tests/e2e -q

test-unit:  ## Unit tests only (fast, isolated)
	pytest tests/unit -v

test-integration:  ## Pipeline integration tests
	pytest tests/integration -v

test-e2e:  ## End-to-end recognition + API tests
	pytest tests/e2e -v

test-api:  ## Only the FastAPI TestClient tests
	pytest tests/e2e/test_api_endpoints.py -v

test-perf:  ## Performance/robustness benchmarks (explicit only)
	pytest tests/performance -v -s -m "performance or slow" -m "not gpu"

test-fast:  ## Quick sanity: unit tests only
	pytest tests/unit -q

coverage:  ## Coverage over src/afshazam with HTML + terminal report
	pytest tests/unit tests/integration tests/e2e \
		--cov=src/afshazam --cov-report=term-missing --cov-report=html
	@echo "HTML report: htmlcov/index.html"

fixtures:  ## Regenerate deterministic WAV fixtures
	python tests/fixtures/generate_fixtures.py

lint:  ## ruff over src and tests
	ruff check src tests

typecheck:  ## mypy
	mypy src

check: lint typecheck test  ## Everything CI runs

index-sample:  ## Generate + index the small sample library
	python examples/make_demo_package.py
	python examples/index_library.py data/demo/library

run-api:  ## Start the FastAPI service on :8000
	uvicorn afshazam.api.main:app --host 0.0.0.0 --port 8000 --reload

run-demo:  ## Start the Streamlit demo
	streamlit run src/afshazam/demo/streamlit_app.py

demo:  ## Full demo: generate data, index, verify all known answers
	python examples/make_demo_package.py
	python examples/run_demo.py

verify:  ## Post-clone verification checklist (see docs/VERIFICATION.md)
	make check
	python examples/run_demo.py

examples:  ## Run the classic example: sample library -> index -> recognize
	python examples/make_sample_library.py
	python examples/index_library.py data/index
	python examples/recognize_query.py data/queries/query_song_a.wav

clean:  ## Remove caches and the local fingerprint database
	python -c "import shutil; shutil.rmtree('data', ignore_errors=True)"
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build *.egg-info
