PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: setup ingest api ui eval test

setup:
	uv venv --python 3.13 $(VENV)
	uv pip install -r requirements-hr.txt --python $(BIN)/python

ingest:
	$(BIN)/python scripts/ingest.py

api:
	$(BIN)/uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload

ui:
	$(BIN)/streamlit run app/ui.py --server.port 8501

eval:
	$(BIN)/python scripts/eval.py

test:
	$(BIN)/pytest -q
