# HR Policy RAG

A laptop-friendly **HR handbook assistant** that answers employee questions only when it can cite the policy text. If the handbook does not support an answer, the system **abstains** instead of guessing.

Northline Labs is a fictional company. The handbook in `data/policies/` is synthetic demo content, not legal advice and not a real employer policy.

The grounded-RAG control layers (hybrid retrieval, citations, claim checks, abstention) follow the research notebook in this repo. The HR corpus, API, UI, and evaluation harness are a separate portfolio implementation. This project was not run on an H100 and does not index 10 million documents.

## Why this exists

An HR bot that invents PTO, notice periods, or benefits is a compliance risk. This demo treats hallucination as a product failure mode:

1. Retrieve the right policy sections with hybrid search.
2. Generate only from those sections, with a citation on every sentence.
3. Split the draft into atomic claims and score each claim against the cited text.
4. Abstain when retrieval is weak, citations are missing, or any claim is unsupported.

## Architecture

```text
question
  -> route (no_retrieval | single_hop | multi_hop)
  -> hybrid retrieve (dense LanceDB + BM25) + reciprocal rank fusion
  -> LLM rerank
  -> grade evidence; rewrite once if borderline
  -> cited generation
  -> claim verification
  -> answered with citations, or abstain
```

| Layer | Implementation |
| --- | --- |
| Chat + judge | OpenAI `gpt-6-luna` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Dense index | LanceDB on disk |
| Sparse index | `bm25s` |
| API | FastAPI `POST /ask` |
| Demo UI | Streamlit |

## Repository layout

```text
hr_rag/                 pipeline package
app/api.py              FastAPI
app/ui.py               Streamlit chat
data/policies/          synthetic Northline Labs handbook
data/eval/golden.jsonl  answerable + unanswerable questions
scripts/ingest.py       build the hybrid index
scripts/eval.py         2x2 confusion, hallucination, coverage
docs/research-pipeline.md  original large-scale RAG research write-up
```

## Setup

Requires Python 3.11+ and an OpenAI API key.

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements-hr.txt
cp .env.example .env
# edit .env and set OPENAI_API_KEY
```

Or: `make setup`

## Run

```bash
python scripts/ingest.py
uvicorn app.api:app --host 127.0.0.1 --port 8000
streamlit run app/ui.py
```

Open the Streamlit URL, then try:

- `How many paid vacation days do full-time employees get after three years?`
- `How many days a week can I work remotely?`
- `What is the CEO's salary?` (should abstain)

## Evaluate

```bash
python scripts/eval.py
```

The script writes `artifacts/eval_report.json` with:

- **hallucination rate**: unanswerable questions that were still answered
- **coverage**: answerable questions that were answered
- **citation hit**: answered questions that include at least one valid handbook citation
- a 2x2 confusion matrix (`answerable/unanswerable` x `answered/abstained`)

Do not treat any number in the research notebook as a result of this HR demo. Publish only scores from `scripts/eval.py` on this handbook.

## Tests

```bash
pytest -q
```

Unit tests cover chunking, citation stripping, RRF, and the abstention policy. They do not call the OpenAI API.

## CV bullets

- Built a grounded HR policy assistant that answers only from a versioned handbook, with section-level citations on every sentence.
- Implemented hybrid retrieval (dense embeddings + BM25 + reciprocal rank fusion) and LLM reranking over heading-aware policy chunks.
- Added a verification gate that splits drafts into atomic claims and abstains when any claim is unsupported.
- Exposed the pipeline through FastAPI and a Streamlit demo, and measured hallucination vs coverage on a labeled answerable/unanswerable set.

## Limitations

- The corpus is a small synthetic handbook, not a production HRIS.
- Faithfulness depends on an LLM judge, which can be wrong in both directions.
- Coverage and hallucination move together: stricter thresholds abstain more.
- The original notebook in `notebooks/` is a separate H100 research artifact and is documented in `docs/research-pipeline.md`.

## License

Application code added for the HR demo is provided for portfolio use. Research notebook materials retain the original MIT license in `LICENSE`.
