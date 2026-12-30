.DEFAULT_GOAL := help
VENV   ?= .venv
PY     := $(VENV)/bin/python
START  ?= 2015-01-01
NEWS_START ?= 2025-01-01
LIMIT  ?= 20
LOOK   ?=
WINDOW ?= 60

.PHONY: help install lock key data news score score-gemini news-test baseline evaluate test app lint clean

help:  ## Show available commands
	@grep -E "^[a-z-]+:.*##" $(MAKEFILE_LIST) | awk -F ":.*## " '{printf "  make %-10s %s\n", $$1, $$2}'

$(PY):
	python3 -m venv $(VENV)

install: $(PY)  ## Create .venv and install package + extras
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[market,llm,dev]"
	@test -f .env || cp .env.example .env

lock:  ## Pin exact installed versions to requirements.txt (rerun after upgrades)
	@printf '%s\n' "# Exact versions tested with $$($(PY) -c 'import platform; print("Python", platform.python_version())')." \
		"# Regenerate with: make lock    Install with: pip install -r requirements.txt && pip install -e . --no-deps" \
		> requirements.txt
	$(PY) -m pip freeze --exclude-editable | sort -f >> requirements.txt

key:  ## Save your Gemini API key in .env without showing it
	@./scripts/set_key.sh

data:  ## Download daily prices for the universe into DuckDB
	$(PY) -m regime_net.ingest prices --yfinance --start $(START)

news:  ## Download GDELT headlines since NEWS_START (rerun any time to catch up)
	$(PY) -m regime_net.gdelt --start $(NEWS_START)

score:  ## Score LIMIT waiting headlines with Phi-4 on this computer (default 20)
	$(PY) -m regime_net.llm_scout --limit $(LIMIT)

score-gemini:  ## Score LIMIT headlines from April 2026 with Gemini, for comparison only
	$(PY) -m regime_net.llm_scout --gemini --start 2026-04-01 --limit $(LIMIT)

news-test:  ## Progress of the news test; LOOK=1 or LOOK=2 runs a planned look once it is ready
	$(PY) -m regime_net.narrative $(if $(LOOK),--look $(LOOK))

baseline:  ## Run the pure-math rolling DMD baseline and log a run
	$(PY) -m regime_net.dmd --window $(WINDOW)

evaluate:  ## Walk-forward eval of both targets, with 95% ranges
	$(PY) -m regime_net.evaluate --window $(WINDOW)

test:  ## Run the offline test suite (no keys, no network, no real DB)
	$(PY) -m pytest

app:  ## Launch the Streamlit dashboard
	$(PY) -m streamlit run src/regime_net/app.py

lint:  ## Lint with ruff
	$(PY) -m ruff check src tests

clean:  ## Remove caches (keeps data/ and .venv)
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
