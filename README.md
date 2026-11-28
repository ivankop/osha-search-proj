# panda-proj

A FastAPI app that talks to an Azure OpenAI deployment. It can chat, pull calendar details out of a sentence, and answer questions about OSHA documents with retrieval-augmented generation (RAG) over an Azure AI Search index. A React chat app in `src/web` puts a UI on the OSHA search. The project also includes pandas, NumPy, matplotlib and Jupyter for data work.

## Requirements

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- VS Code with the Python extension, for debugging

## Setup

Install the dependencies into `.venv`:

```powershell
uv sync
```

Create a `.env` file in the project root with your API key:

```
API_KEY=your-azure-openai-key
```

The app loads `.env` when it starts. Don't commit this file; it's listed in `.gitignore`.

The search endpoint also needs the Azure AI Search settings and a populated index. See [OSHA search](#osha-search) and [Document ingestion](#document-ingestion-azure-ai-search).

## Run

Start the development server, which reloads when you save a file:

```powershell
uv run fastapi dev src/api/main.py
```

Then open http://127.0.0.1:8000/docs to try the endpoints in the browser.

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Returns a hello message |
| `/items/{item_id}` | GET | Echoes the item ID and an optional `q` query parameter |
| `/chat` | POST | Sends `msg` to the model and returns its response. Uses `model` from the request if given |
| `/calendar` | POST | Extracts an event's name, date and participants from `text` |
| `/search` | GET | Answers `query` from the OSHA index and returns `{answer, sources}`. Optional `top` (default 5) and `source_type` (`pdf` or `cfr_xml`) |

Example requests:

```powershell
curl.exe -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{\"msg\": \"Hello\"}'
curl.exe -X POST http://127.0.0.1:8000/calendar -H "Content-Type: application/json" -d '{\"text\": \"Alice and Bob are going to a science fair on Friday.\"}'
curl.exe "http://127.0.0.1:8000/search?query=lockout%20tagout%20training&top=3"
```

To run in production mode, without auto-reload, use `uv run fastapi run src/api/main.py`.

## OSHA search

`/search` answers a question from the OSHA documents in the Azure AI Search index:

1. `hybrid_search()` from [src/api/ingest.py](src/api/ingest.py) finds the `top` best chunks, using keyword and vector search together. See [Hybrid search](#hybrid-search).
2. The chunks are numbered 1 to n and sent to `CHAT_MODEL` with instructions to answer only from them and to cite each claim as `[n]`.
3. The response holds the model's `answer` and the numbered `sources`, each with `doc_title`, `section_path`, `page`, `page_end`, `source_path`, `content` and the search `score`.

Each request makes one embedding call and one chat-model call. If no chunks match, it returns a fixed message without calling the chat model.

The model names and Azure endpoint are set at the top of [src/api/bills.py](src/api/bills.py) and [src/api/ingest.py](src/api/ingest.py).

The older bill-summary search (`load_embedded_df()` and `search_docs()` in `bills.py`, over `bill_sum_data.csv`) is still in the code but no longer has a route.

## Web chat app

[src/web](src/web) is a React chat page built with Vite. It needs Node.js 20.19 or later. With the FastAPI server running on port 8000:

```powershell
cd src/web
npm install
npm run dev
```

Open http://localhost:5173. The Vite dev server forwards `/search` requests to `http://127.0.0.1:8000`, so the API doesn't need CORS settings. Each answer shows numbered citations that jump to the matching source, and a drop-down limits the search to CFR regulations or OSHA publications.

`npm run build` writes a static build to `src/web/dist`.

## Document ingestion (Azure AI Search)

[src/api/ingest.py](src/api/ingest.py) loads the OSHA PDFs and CFR XML files in `data/`, splits them into chunks by heading, embeds each chunk, and uploads the chunks to an Azure AI Search index. You can then search that index with hybrid search, which combines keyword and vector search.

### Setup

1. Create an Azure AI Search service. The Free tier is enough for this data.
2. Add its endpoint and an admin key to `.env`:

   ```
   AZURE_SEARCH_ENDPOINT=https://<your-service>.search.windows.net
   AZURE_SEARCH_API_KEY=<admin-key>
   AZURE_SEARCH_INDEX=osha-docs
   ```

   `AZURE_SEARCH_INDEX` is optional and defaults to `osha-docs`. If you leave out `AZURE_SEARCH_API_KEY`, the script signs in with your Azure account through `DefaultAzureCredential` instead. Your account then needs the **Search Index Data Contributor** and **Search Service Contributor** roles on the service.

### Run

```powershell
uv run python -m api.ingest ingest --dry-run   # chunk only and print stats; no API calls
uv run python -m api.ingest ingest             # create the index, embed and upload
uv run python -m api.ingest search "lockout tagout training requirements"
uv run python -m api.ingest search "H2S exposure" --type pdf --top 3
```

The `ingest` command creates the index if it's missing and then uploads every document. It's safe to run again: each document's old chunks are deleted before its new ones are uploaded.

### How documents are chunked

| Source | Section boundaries | `page` |
|---|---|---|
| PDF (`data/**/*.pdf`) | Headings found by `pymupdf4llm`, which converts each page to Markdown | Page where the section starts; `page_end` is where it ends |
| CFR XML (`data/**/*.xml`) | Top-level paragraphs `(a)`, `(b)`, …, appendix headings (`HD1`–`HD3`) and captioned tables | Empty, because the XML has no pages |

- **Long sections:** any section over 800 tokens is split further, with 100 tokens of overlap. Every piece keeps its section's heading.
- **What gets embedded:** the text sent to the embedding model starts with the document title and section path. That way a chunk that begins mid-list, like `(ii) The procedures shall…`, still carries its context.
- **PDF heading nesting:** heading levels in PDFs come from font sizes and aren't reliable. A PDF heading only nests under the one before it when no text sits between them, as in `Appendix A. > Behavior of Hydrocarbon Gases…`.
- **CFR encoding repair:** the eCFR XML files were saved encoded as UTF-8 twice, so `§` appears as `Ã‚Â§`. The loader repairs this.

The saved HTML pages in `data/osha/` aren't ingested.

### Index fields

| Field | Type | Use |
|---|---|---|
| `id` | key | `<doc_id>-<chunk number>`, e.g. `1910_147-0003` |
| `doc_id`, `source_type` | filterable | Filter by document, or by source type (`pdf` or `cfr_xml`) |
| `doc_title`, `section`, `section_path`, `content` | searchable | Keyword (BM25) search. `content` uses the English analyzer |
| `page`, `page_end`, `chunk_index` | filterable or sortable | Citations |
| `source_path` | stored | Path to the original file |
| `content_vector` | vector, 1,536 dimensions, HNSW | Vector search |

### Hybrid search

`hybrid_search()` sends the query text and its embedding in one request. Azure AI Search runs the keyword search and the vector search separately and merges the two rankings with Reciprocal Rank Fusion. Keyword search catches exact terms like `1910.147` or `H2S`. Vector search catches matches in meaning, such as "lockout" for "control of hazardous energy".

## Debug in VS Code

1. Press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick `.venv\Scripts\python.exe`.
2. Set a breakpoint by clicking left of a line number in [src/api/main.py](src/api/main.py).
3. Open **Run and Debug** (`Ctrl+Shift+D`), choose **FastAPI: debug app**, and press `F5`.
4. Send a request from http://127.0.0.1:8000/docs. VS Code pauses at your breakpoint.

| Key | Action |
|---|---|
| `F10` | Step over |
| `F11` | Step into |
| `F5` | Continue |
| `Ctrl+Shift+F5` | Restart, needed after code changes |
| `Shift+F5` | Stop |

The debug configurations are in [.vscode/launch.json](.vscode/launch.json). Use **Python: current file** to debug a standalone script.

## Build

Build a source distribution and wheel into `dist/`:

```powershell
uv build
```

## Manage dependencies

```powershell
uv add <package>       # add a dependency
uv remove <package>    # remove a dependency
uv sync                # install what's in uv.lock
```
