# Personal RAG Assistant


## Models Used
- Embedding Model: BAAI/bge-base-en-v1.5
- LLM: Phi-4 Mini


## Features
- Document ingestion
- Semantic search
- Context retrieval
- Local question answering


## Files
- ingest.py → creates embeddings and stores vectors
- query.py → retrieves relevant context and generates answers

## Run
in terminal venv\scripts\activate   then
python ingest.py
python query.py