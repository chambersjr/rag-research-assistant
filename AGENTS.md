# AGENTS.md — RAG Research Assistant

## Project Overview
Local semantic search and Retrieval-Augmented Generation (RAG) assistant backed by PostgreSQL (`pgvector`), OpenAI models/embeddings, and a `watchdog` file observer over `library_documents/`.

## Key Files & Directories
- `query_rag.py`: Interactive terminal query loop using LangChain / `PGVector` and OpenAI chat/embedding models.
- `ingest_watcher.py`: Background `watchdog` observer (`ResearchLibraryHandler` and `start_file_watcher`) that ingests documents added to `library_documents/`.
- `LibraryRAGAgent-Testing/test_notebook.ipynb`: Exploratory testing notebook.
- `library_documents/`: Local source files (`.pdf`, `.html`, etc.) — ignored in Git via `library_documents/*`.
- `requirements.txt`: Python dependencies.

## Conventions & Safety Rules
- Never commit secrets, API keys, `.env` files, or local library documents.
- Preserve thread safety when passing callbacks or shared state between `watchdog` observer threads and the main/query thread.
- Keep changes minimal, well-scoped, and compatible with Python 3.11+ and `pgvector`.
- Before finishing multi-file edits, summarize changes and note any manual steps (such as database migrations or environment variables).