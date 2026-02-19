# PDF Semantic Search

FastAPI service for PDF ingestion, semantic chunking, embedding generation, and retrieval-based question answering.

## Project Structure

- `backend/`: existing FastAPI API, ingestion pipeline, tests, and docs
- `frontend/`: simple React UI that calls the semantic search API

## Quick Start

### 1) Create and activate virtual environment

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Configure database

The app uses PostgreSQL with `pgvector`.

- Create a `.env` file in the project root:
- Create a `.env` file in the `backend/` folder:

```bash
DATABASE_URL="postgresql+psycopg2://<user>:<password>@<host>:5432/<db_name>"
OPENAI_API_KEY="<your_openai_api_key>"
OPENAI_CHAT_MODEL="gpt-4o-mini"
ENABLE_IMAGE_OCR="false"
ENABLE_OCR_IN_SEARCH="false"
INGESTION_RETRIEVAL_FILE_BASED="false"
# Optional custom directory for file artifacts (default: backend/generated/ingestion_runs)
# INGESTION_RETRIEVAL_FILE_BASED_DIR="ingestion_runs"
```

OCR controls (all optional, default-safe):

- `ENABLE_IMAGE_OCR`: when `true`, ingestion attempts OCR and stores `OCR_TEXT` blocks.
- `ENABLE_OCR_IN_SEARCH`: when `true`, semantic chunking includes `OCR_TEXT` in indexed chunks.
- `OCR_DPI` (default `220`), `OCR_MIN_CONFIDENCE` (default `45`), `OCR_MAX_CHARS_PER_PAGE` (default `6000`).
- `TESSERACT_CMD` (optional): explicit path to tesseract binary (example: `/opt/homebrew/bin/tesseract` on Apple Silicon).

Notes:

- Existing behavior remains unchanged with defaults (`false` / `false`).
- File-based ingestion/retrieval is opt-in via `INGESTION_RETRIEVAL_FILE_BASED=true`.
  - When enabled, each ingestion pipeline run writes local artifact files (ingestion/chunks/embeddings).
  - Semantic search reads from these local files instead of DB rows.
- OCR requires local Tesseract runtime installed on your machine.
  - macOS (Homebrew): `brew install tesseract`

### 3) Start FastAPI

```bash
cd backend
uvicorn app.main:app --reload
```

The semantic search endpoint is available at:

- `POST /semantic-search/`

## PDF Ingestion Pipeline

Use the pipeline script to ingest a PDF and generate searchable semantic vectors:

```bash
cd backend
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
cd backend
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

When `INGESTION_RETRIEVAL_FILE_BASED=true`, the same three steps run without DB writes:

1. `ingestion.json` is written for the run (document/pages/content blocks)
2. `chunks.json` is written for the run (semantic chunks + numeric entities)
3. `embeddings.json` is written for the run (chunk embeddings)

## OCR Regression Smoke Test

Run this script to validate that enabling OCR does not change existing indexing behavior unless OCR indexing is explicitly turned on.

```bash
cd backend
python3 -m scripts.ocr_regression_smoke \
  "<pdf_path>" \
  "<document_name>" \
  "<document_type>" \
  "<discipline>" \
  <authority_level>
```

What it checks:

- Baseline: `ENABLE_IMAGE_OCR=false`, `ENABLE_OCR_IN_SEARCH=false`
- OCR ingest-only: `ENABLE_IMAGE_OCR=true`, `ENABLE_OCR_IN_SEARCH=false`
- OCR indexed: `ENABLE_IMAGE_OCR=true`, `ENABLE_OCR_IN_SEARCH=true`

Pass criteria:

- Chunk count is unchanged between baseline and OCR ingest-only.
- OCR indexed chunk count is not less than baseline.

Optional:

- Add `--expect-ocr-text` to fail if OCR does not produce any `OCR_TEXT` blocks.

## DB vs File Retrieval Parity

Use this script to compare retrieval output parity between DB mode and file-based mode for the same queries:

```bash
cd backend
python3 -m scripts.compare_retrieval_modes --top-k 5
```

Optional:

- `--queries-file <path>`: JSON array of query strings
- `--max-queries <n>`: run only first `n` queries
- `--output <path>`: output report path (default `logs/retrieval_mode_parity_report.json`)
- `--force-local-embedding`: skip OpenAI calls and use local hash embeddings for comparison runs

The report includes:

- average top-k overlap (%) between DB and file-based chunk IDs
- top-1 match rate (%)
- per-query chunk-id overlap details

Important:

- This script expects file-based artifacts (`chunks.json`, `embeddings.json`) to already exist.
- If `file_chunk_ids` are empty, ingest at least once with `INGESTION_RETRIEVAL_FILE_BASED=true` and rerun:
  - `python3 -m scripts.run_full_pipeline "<pdf_path>" "<document_name>" "<document_type>" "<discipline>" <authority_level>`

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

## Frontend UI

Run the simple UI app from the `frontend/` folder:

```bash
cd frontend
npm install
npm run dev
```

By default, the frontend calls `http://127.0.0.1:8000`. To change this, create `frontend/.env` with:

```bash
VITE_API_BASE_URL="http://127.0.0.1:8000"
```

## Helper Scripts

From the project root, you can use:

```bash
./run_backend.sh
```

```bash
./run_frontend.sh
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

