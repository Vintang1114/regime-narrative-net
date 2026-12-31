.DEFAULT_GOAL := help
VENV   ?= .venv
PY     := $(VENV)/bin/python
START  ?= 2015-01-01
NEWS_START ?= 2025-01-01
LIMIT  ?= 20
LOOK   ?=
DRY    ?=
WAIT   ?=
WINDOW ?= 60
PYTHON ?= python3.14
DEST   ?= $(HOME)/Desktop/Regime Dashboard.command

.PHONY: help install lock key data check-data news score score-gemini news-test backup restore-latest baseline evaluate incremental crossasset rankaddon power markets extended boosting spells notify test app launcher mac-app daily-refresh-install daily-refresh-uninstall lint leak-scan audit ci-status hooks clean

help:  ## Show available commands
	@grep -E "^[a-z-]+:.*##" $(MAKEFILE_LIST) | awk -F ":.*## " '{printf "  make %-10s %s\n", $$1, $$2}'

$(PY):
	$(PYTHON) -m venv $(VENV)
	@$(PY) -c 'import sys; sys.exit(sys.version_info < (3, 14))' || { rm -f $(PY); echo "Error: $(VENV) needs Python 3.14+; delete it and rerun with PYTHON=python3.14" >&2; exit 1; }

install: $(PY)  ## Create .venv and install package + extras, and the pre-push hook
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[market,llm,dev]"
	@test -f .env || cp .env.example .env
	@$(MAKE) --no-print-directory hooks

lock:  ## Pin exact installed versions to requirements.txt (rerun after upgrades)
	@printf '%s\n' "# Exact versions tested with $$($(PY) -c 'import platform; print("Python", platform.python_version())')." \
		"# Regenerate with: make lock    Install with: pip install -r requirements.txt && pip install -e . --no-deps" \
		> requirements.txt
	$(PY) -m pip freeze --exclude-editable | sort -f >> requirements.txt

key:  ## Save your Gemini API key in .env without showing it
	@./scripts/set_key.sh

data:  ## Download daily prices for the universe into DuckDB, then check them
	$(PY) -m regime_net.ingest prices --yfinance --start $(START)
	$(PY) -m regime_net.checks

check-data:  ## Check the prices for duplicates, bad values, gaps and stale symbols (read-only)
	$(PY) -m regime_net.checks

backup:  ## Back up the database now (also runs after every price refresh)
	$(PY) -m regime_net.backup

restore-latest:  ## Put the newest full-size backup back (FORCE=1: newest, even smaller; current kept as *.before-restore)
	$(PY) -m regime_net.backup --restore-latest $(if $(FORCE),--force)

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

incremental:  ## Does the DMD score add warning value on top of volatility? Logs a run
	$(PY) -m regime_net.incremental

crossasset:  ## Do cross-asset features add warning value? Logs a run
	$(PY) -m regime_net.crossasset

rankaddon:  ## Post-hoc: fit-free rank average of volatility with DMD or cross-asset. Logs a run
	$(PY) -m regime_net.rankaddon

power:  ## Synthetic only: how large an AUC gain the paired block range could detect (a few minutes)
	$(PY) -m regime_net.power

markets:  ## Warning models on other markets. Logs a run
	$(PY) -m regime_net.markets

extended:  ## Walk-forward from 2005 (needs prices from 2005). Logs a run
	$(PY) -m regime_net.extended

boosting:  ## Gradient boosting warning model (needs the ml extra). Logs a run
	$(PY) -m regime_net.boosting

spells:  ## Alert-spell diagnostic (exploratory). Logs a run
	$(PY) -m regime_net.spells

notify:  ## Mac notification if a warning model newly turned on today (DRY=1 just prints)
	$(PY) -m regime_net.notify $(if $(DRY),--dry-run)

test:  ## Run the offline test suite (no keys, no network, no real DB)
	$(PY) -m pytest

app:  ## Launch the Streamlit dashboard
	$(PY) -m streamlit run src/regime_net/app.py

launcher:  ## Put a double-click 'Regime Dashboard' launcher on your Desktop (Mac; DEST=... to change)
	sed 's|@@REGIME_NET_HOME@@|$(CURDIR)|g' "scripts/Regime Dashboard.command" > "$(DEST)"
	chmod +x "$(DEST)"
	@echo "Installed: $(DEST)"

mac-app:  ## Build a native 'Regime Dashboard.app' with a Dock icon (Mac; DEST=dir, default ~/Applications)
	DEST="$(if $(filter command line environment,$(origin DEST)),$(DEST),$(HOME)/Applications)" \
		VENV="$(abspath $(VENV))" bash scripts/build_mac_app.sh

daily-refresh-install:  ## Opt-in: refresh prices weekdays at 18:30 with a Mac LaunchAgent (not part of mac-app)
	$(PY) -m regime_net.launchagent install --repo "$(CURDIR)" --venv "$(abspath $(VENV))"

daily-refresh-uninstall:  ## Remove the daily price refresh LaunchAgent
	$(PY) -m regime_net.launchagent uninstall

lint:  ## Lint with ruff
	$(PY) -m ruff check src tests

leak-scan:  ## Fail if a tracked file matches scripts/secret_patterns.txt (same check as CI)
	@sh scripts/leak_scan.sh

audit:  ## Check requirements.txt for known vulnerabilities (needs network access)
	@# CVE-2026-137940 ignored: no pillow fix yet and ImageMath is unused here (see tests.yml)
	$(PY) -m pip_audit -r requirements.txt --no-deps --disable-pip --ignore-vuln CVE-2026-137940

ci-status:  ## Fail unless CI on main is green for HEAD (WAIT=1 polls up to 15 min; needs gh)
	@$(PY) scripts/ci_status.py $(if $(WAIT),--wait)

hooks:  ## Install scripts/pre-push as this clone's git pre-push hook (blocks secrets, .env, DuckDB)
	@hooks_dir=$$(git rev-parse --git-path hooks) || exit 1; \
	mkdir -p "$$hooks_dir"; dest="$$hooks_dir/pre-push"; \
	if [ -f "$$dest" ] && ! cmp -s scripts/pre-push "$$dest"; then \
		bak="$$dest.bak.$$(date +%Y%m%d%H%M%S)"; mv "$$dest" "$$bak"; \
		echo "Kept the old pre-push hook as $$bak"; fi; \
	cp scripts/pre-push "$$dest" && chmod +x "$$dest" && echo "Installed pre-push hook: $$dest"

clean:  ## Remove caches (keeps data/ and .venv)
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
