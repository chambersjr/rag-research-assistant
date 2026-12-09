# Running the assistant

- Run `python query_rag.py` from the repo root: the watcher resolves `./library_documents` against the working directory. The query CLI starts its own watcher; use `python ingest_watcher.py` only for ingestion without the CLI. Running both can index each new file twice.
- Both scripts load `.env` and initialize PGVector at import time. Even importing a parser from `ingest_watcher.py` requires `OPENAI_API_KEY`, `POSTGRES_CONNECTION_STRING`, `POSTGRES_COLLECTION_NAME`, and reachable PostgreSQL with pgvector.
- The watcher handles file creation directly under `library_documents/`. It does not backfill existing files or sync edits, deletions, or subdirectories. Re-ingesting a file appends chunks; it does not replace them by filename.
- The scripts configure `text-embedding-3-small` independently; keep ingestion and retrieval aligned when changing models. Preserve `metadata["source"]` (the filename) through chunking: `query_rag.format_docs` uses it to label retrieved text.

# Verification

- There is no automated test suite. `LibraryRAGAgent-Testing/test_notebook.ipynb` is exploratory: it duplicates parser code, upgrades a dependency, and uses absolute paths from the author's machine.
- For a live check, use a disposable `POSTGRES_COLLECTION_NAME`, start the query CLI, then copy a PDF or HTML file into the watched directory under a new name. Wait for `Successfully indexed` before asking about its contents. The completion notification also fires after caught processing errors.
