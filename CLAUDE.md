# CLAUDE.md

Guidance for Claude Code when working in this repository. [README.md](README.md) is the user-facing guide; it has full detail on endpoints, the chunking rules and index fields. This file covers how the code fits together and the things that aren't obvious.

## What this is

A learning/experiment project with three parts that share an Azure OpenAI resource:

1. **Ingestion CLI** (`src/api/ingest.py`): loads OSHA PDFs and eCFR XML from `data/`, chunks by heading, embeds, uploads to Azure AI Search, and runs hybrid (BM25 + vector) search.
2. **FastAPI app** (`src/api/main.py`, `endpoints.py`): chat, structured calendar extraction, and `/search`, which runs `ingest.hybrid_search()` and answers from the top chunks with `CHAT_MODEL` (RAG).
3. **Web chat** (`src/web/`): React + Vite single page that calls `/search` and shows the answer with numbered citations and source cards.

## Commands

Windows, PowerShell, Python 3.13, managed with `uv`.

```powershell
uv sync                                         # install deps into .venv
uv run fastapi dev src/api/main.py              # dev server with reload, docs at http://127.0.0.1:8000/docs
uv run python -m api.ingest ingest --dry-run    # chunk data/ and print stats, no API calls
uv run python -m api.ingest ingest              # create index, embed, upload
uv run python -m api.ingest search "query" --type pdf --top 3

cd src/web; npm install; npm run dev            # chat UI at http://localhost:5173, proxies /search to :8000
```

VS Code launch config **FastAPI: debug app** runs `uvicorn api.main:app` with `.env` loaded.

There are no tests, linter or formatter configured. To check a change, use `ingest --dry-run` (free, offline) for ingestion work, or start the server and hit `/docs`; for the web app, `npm run build` in `src/web` catches syntax errors. Anything else calls paid Azure APIs.

## Layout

```
src/api/
  main.py       FastAPI app; includes the router
  endpoints.py  APIRouter: /, /items/{id}, /chat, /calendar, /search (OSHA RAG)
  ingest.py     OpenAI client + CHAT_MODEL / EMBEDDING_MODEL; PDF/XML loaders -> Section -> chunks -> embeddings -> Azure AI Search; argparse CLI
  cfr.py        scratch script: downloads eCFR XML into data/cfr/ (runs on import)
  chunk.py      scratch script: PyPDFLoader experiment (runs on import)
  __init__.py   leftover hello-world main()
src/web/
  vite.config.js  dev-server proxy for /search -> http://127.0.0.1:8000
  src/App.jsx     chat UI: messages, source-type filter, citation links, collapsible sources
data/cfr/       eCFR Title 29 section XML (1910.x, 1926.x)
data/osha/      OSHA PDFs (ingested) and saved HTML pages (not ingested)
```

## How the pieces work

**OSHA search (`/search`).** `GET /search?query=&top=5&source_type=pdf|cfr_xml` calls `hybrid_search()`, numbers the hits 1..n, sends them to `CHAT_MODEL` with `RAG_INSTRUCTIONS` (answer only from sources, cite `[n]`), and returns `{answer, sources}`. Each request costs one embedding call plus one chat call. `source_type` is a `Literal`, so FastAPI rejects anything else before it reaches the OData filter. The web app turns `[n]` in the answer into links to source card `n`, so keep that citation format if you change the prompt.

**Ingestion.** Each loader returns a `Document` with a list of `Section(heading_path, text, page, page_end)`. `chunk_document()` splits sections over 800 tokens (100 overlap, `cl100k_base`) and produces flat dicts that match the index schema in `build_index()`. `embedding_input()` prefixes the doc title and section path before embedding; the stored `content` is the raw chunk. Re-ingesting deletes a document's old chunks by `doc_id` first, so it's idempotent.

- `load_pdf`: `pymupdf4llm` page Markdown; headings nest only when no body text sits between them, because PDF heading levels are unreliable.
- `load_cfr_xml`: `fix_mojibake()` undoes double UTF-8 encoding in the eCFR files. Top-level `(a)`, `(b)`… paragraphs become level-1 headings (tracked with the `expected` letter), appendices reset numbering, and captioned tables get their own section.

If you add a chunk field, update both `chunk_document()` and `build_index()`. If you change the embedding model, also change `EMBEDDING_DIMENSIONS` and recreate the index.

## Deployment (AKS)

`Dockerfile.api` (root) builds the API image with uv. `src/web/Dockerfile` builds the React app and serves it from nginx; `src/web/nginx.conf` proxies `/search` to the `osha-api` Service, which replaces the Vite proxy in production. If the web app calls a new endpoint, add a `location` there as well as in `vite.config.js`. `k8s/app.yaml` holds both Deployments and ClusterIP Services plus an Ingress for `yenom.me` (AKS app routing add-on, class `webapprouting.kubernetes.azure.com`); TLS certs come from cert-manager via the Let's Encrypt ClusterIssuers in `k8s/cert-issuer.yaml`. Pods get env vars from the `osha-env` secret created with `kubectl create secret generic osha-env --from-env-file=.env`. Ingestion runs locally, not in the cluster.

## Configuration

`.env` in the project root (gitignored; never print or commit its values):

- `API_KEY`: Azure OpenAI key (required for everything that calls a model)
- `AZURE_SEARCH_ENDPOINT`: required for ingest/search
- `AZURE_SEARCH_API_KEY`: optional; without it, `DefaultAzureCredential` is used
- `AZURE_SEARCH_INDEX`: optional, defaults to `osha-docs`

The Azure OpenAI base URL is hardcoded in `ingest.py` (`openai_client()`); `endpoints.py` builds its client from that. Model names (`CHAT_MODEL`, `EMBEDDING_MODEL` in `ingest.py`) are Azure deployment names.

## Known issues and gotchas

- The distribution is still named `panda-proj` (project name, console script), but the import package is `api`, set via `[tool.uv.build-backend] module-name = "api"` in `pyproject.toml`. The script `panda-proj` runs `api:main`, the leftover hello-world.
- `cfr.py` and `chunk.py` run network/file I/O at import time. Don't import them; run them as scripts from the project root (`cfr.py` writes to a CWD-relative `data/cfr`).
- `delete_existing_chunks()` and `hybrid_search()` interpolate values into OData filters without escaping. That's fine for the current `doc_id`s and the fixed `--type` / `source_type` choices, but escape quotes if they ever take free-form input.
- The Vite proxy only forwards `/search`. If the web app calls another endpoint, add it to `server.proxy` in `vite.config.js` (or add CORS to FastAPI for a non-dev deployment).
