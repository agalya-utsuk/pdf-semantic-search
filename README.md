# PDF Semantic Search

FastAPI service for PDF ingestion, semantic chunking, embedding generation, and retrieval-based question answering.

## Quick Start

### 1) Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Configure database

The app uses PostgreSQL with `pgvector`.

- Create a `.env` file in the project root:

```bash
DATABASE_URL="postgresql+psycopg2://<user>:<password>@<host>:5432/<db_name>"
OPENAI_API_KEY="<your_openai_api_key>"
OPENAI_CHAT_MODEL="gpt-4o-mini"
```

### 3) Start FastAPI

```bash
uvicorn app.main:app --reload
```

The semantic search endpoint is available at:

- `POST /semantic-search/`

## PDF Ingestion Pipeline

Use the pipeline script to ingest a PDF and generate searchable semantic vectors:

```bash
python3 -m scripts.run_full_pipeline \
  "<pdf_path>" \
  "<document_name>" \
  "<document_type>" \
  "<discipline>" \
  <authority_level>
```

Argument details:

- `pdf_path`: path to the PDF file
- `document_name`: display name in DB/search responses
- `document_type`: e.g. `DRAWING`, `SPECIFICATION`
- `discipline`: e.g. `ELECTRICAL`
- `authority_level`: integer priority (lower value = higher authority in conflict resolution)

### Example (your RD-03b drawing)

```bash
python3 -m scripts.run_full_pipeline \
  "05 43 00 - LAB - RD-03b - Cable Tray Support Detail.pdf" \
  "Cable Tray Support Detail" \
  DRAWING \
  ELECTRICAL \
  1
```

What the script does:

1. Ingests the PDF into document/page/content-block tables
2. Runs semantic chunking for that document
3. Generates embeddings for chunks

## FastAPI Semantic Search Example

### cURL request

```bash
curl -X POST "http://127.0.0.1:8000/semantic-search/" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What standards or approvals are listed for the ISAT seismic cable assembly?",
    "top_k": 5
  }'
```

### Example response shape

```json
{
  "query": "What standards or approvals are listed for the ISAT seismic cable assembly?",
  "answer": "Listed standards/approvals are: Tested to FM1950; Complies with International Building Code and ASCE-7 Requirements; OPM Pre-Approved for OSHPD/HCAI Projects.",
  "references": [
    {
      "excerpt": "...",
      "document_name": "Cable Tray Support Detail",
      "document_type": "DRAWING",
      "page_number": 4,
      "authority_level": 1,
      "chunk_id": "...",
      "scores": {
        "similarity": 0.0,
        "vector_similarity": 0.0,
        "final_score": 0.0,
        "confidence": 0.0
      }
    }
  ]
}
```

