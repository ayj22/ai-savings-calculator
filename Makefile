PY := .venv/bin/python

.PHONY: setup test eval replay security app
setup:            ## create the virtual environment and install everything
	python3 -m venv .venv && $(PY) -m pip install -q --upgrade "pip>=26.2" && $(PY) -m pip install -q -r requirements-dev.txt
test:
	$(PY) -m pytest -q
eval:             ## live evaluation (needs OPENAI_API_KEY, makes about 10 model calls)
	$(PY) -m roi.evaluate
replay:           ## re-score the recorded replies: free and deterministic
	$(PY) -m roi.evaluate --replay --min-accuracy 85
security:         ## known vulnerabilities in dependencies, and risky code patterns
	$(PY) -m pip_audit
	.venv/bin/bandit -q -r roi
app:
	.venv/bin/streamlit run roi/app.py
