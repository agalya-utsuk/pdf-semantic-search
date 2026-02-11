# PDF Semantic Search - High Level Design (Print Edition)

Version: 1.0  
Audience: Management, Architecture Review Board  
Prepared for: `pdf-semantic-search` solution review

---

## Table of Contents

1. Executive Summary  
2. Architecture Overview  
3. End-to-End Flow  
4. Retrieval and Answer Generation Flow  
5. Data Architecture (ERD)  
6. Phase-by-Phase Design with Pros/Cons  
7. Governance, Risks, and Controls  
8. Roadmap  
9. Operational Appendix (Commands and API)

---

## 1) Executive Summary

The `pdf-semantic-search` platform ingests technical PDFs and serves grounded, reference-backed answers through a FastAPI endpoint.

The system design balances:

- **Accuracy** through hybrid retrieval (vector + lexical signals)
- **Traceability** via document/page/chunk references in each answer
- **Scalability** through chunk-level indexing with `pgvector`
- **Operational simplicity** through a single ingestion pipeline script

---

## 2) Architecture Overview

```mermaid
flowchart LR
    U[User / Client] --> API[FastAPI: /semantic-search]
    API --> RET[Retrieval Service]
    RET --> DB[(PostgreSQL + pgvector)]
    RET --> ANS[Answering Service]

    subgraph Pipeline["Offline Ingestion Pipeline (scripts/run_full_pipeline.py)"]
        P1[Step 1: ingest_pdf]
        P2[Step 2: run_semantic_chunking]
        P3[Step 3: generate_chunk_embeddings]
    end

    PDF[PDF File] --> P1
    P1 --> DB
    P2 --> DB
    P3 --> DB
    DB --> API
    ANS --> API
    API --> U
```

---

## 3) End-to-End Flow

```mermaid
sequenceDiagram
    autonumber
    participant User as User
    participant API as FastAPI (/semantic-search)
    participant RS as Retrieval (run_hybrid_search + resolve_conflicts)
    participant DB as PostgreSQL/pgvector
    participant AS as Answer Service (focused extract + synthesize)

    User->>API: POST /semantic-search {query, top_k}
    API->>RS: run_hybrid_search(query, top_k)
    RS->>DB: vector + keyword + term SQL
    DB-->>RS: candidate chunks with scores
    RS->>RS: rerank + confidence + intent bonuses
    RS-->>API: ranked chunks
    API->>API: dedupe + focused excerpt extraction
    API->>AS: synthesize_answer(query, excerpts)
    AS-->>API: concise grounded answer
    API-->>User: {query, answer, references[]}
```

---

## 4) Retrieval and Answer Generation Flow

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client
    participant API as FastAPI /semantic-search
    participant Retrieve as Retrieval Service (run_hybrid_search)
    participant DB as PostgreSQL + pgvector
    participant Resolve as Conflict Resolver
    participant Focus as Focused Excerpt Extractor
    participant Answer as Answer Synthesizer (rule/LLM)

    Client->>API: POST /semantic-search {query, top_k}

    API->>Retrieve: run_hybrid_search(query, top_k)
    Retrieve->>Retrieve: expand query (intent terms)
    Retrieve->>DB: execute hybrid SQL (vector + FTS + term hits)
    DB-->>Retrieve: candidate chunks + raw scores
    Retrieve->>Retrieve: rerank (combined + lexical + intent bonus)
    Retrieve-->>API: ranked chunks (final_score, confidence)

    API->>Resolve: resolve_conflicts(ranked chunks)
    Resolve-->>API: deduped chunks

    loop For each deduped chunk (until top_k)
        API->>Focus: _extract_focused_answer(content, query)
        Focus-->>API: focused excerpt (or empty for noisy chunk)
    end

    API->>API: build answer_excerpts (top 3 focused excerpts)

    alt summary query
        API->>DB: fetch full corpus for selected document
        DB-->>API: document corpus text
        API->>Answer: summarize_document(query, corpus)
        Answer-->>API: summary answer
    else normal QA query
        API->>Answer: synthesize_answer(query, answer_excerpts)
        Answer-->>API: concise grounded answer
    end

    API->>API: fallback if answer empty -> first excerpt
    API-->>Client: {query, answer, references[]}
```

---

## 5) Data Architecture (ERD)

```mermaid
erDiagram
    DOCUMENTS ||--o{ PAGES : has
    DOCUMENTS ||--o{ SECTIONS : has
    DOCUMENTS ||--o{ SEMANTIC_CHUNKS : has
    PAGES ||--o{ CONTENT_BLOCKS : has
    PAGES ||--o{ SEMANTIC_CHUNKS : has
    SECTIONS ||--o{ SEMANTIC_CHUNKS : has
    SECTIONS ||--o{ SECTIONS : parent_of
    SEMANTIC_CHUNKS ||--o{ CHUNK_EMBEDDINGS : has
    SEMANTIC_CHUNKS ||--o{ NUMERIC_ENTITIES : has
    SEMANTIC_CHUNKS ||--o{ STANDARDS_REFERENCES : has
    SEMANTIC_CHUNKS ||--o{ RELATIONSHIPS : source
    SEMANTIC_CHUNKS ||--o{ RELATIONSHIPS : target
```

Core data entities:

- `documents`: business metadata and source identity
- `pages`: page geometry/type
- `content_blocks`: extracted text/tables/images with confidence
- `sections`: detected section hierarchy
- `semantic_chunks`: retrieval units with normalized content
- `chunk_embeddings`: vectors for semantic search
- `numeric_entities`: structured number/unit extraction
- `standards_references`: parsed standards metadata
- `relationships`: cross-chunk semantic links

---

## 6) Phase-by-Phase Design with Pros/Cons

### A. Ingestion

Steps:

1. Load PDF and checksum
2. Persist document metadata
3. Extract page-level blocks (paragraph/table/image)
4. Detect sections and persist structure

Pros:

- Strong provenance and auditability
- Flexible content-type support
- Foundation for traceable answers

Cons:

- OCR/table noise enters downstream
- Header/footer duplication can pollute ranking

### B. Chunking

Steps:

1. Read paragraph/table blocks
2. Order by page and bounding box
3. Build bounded overlapping chunks
4. Persist chunk and numeric entity metadata

Pros:

- Better retrieval granularity
- Overlap reduces context loss at boundaries

Cons:

- Boundary heuristics require tuning
- Poor OCR directly affects chunk quality

### C. Embedding

Steps:

1. Generate chunk vectors
2. Persist vectors in `chunk_embeddings`

Pros:

- Strong semantic recall for paraphrased queries
- Efficient vector search in pgvector

Cons:

- Model quality dependency
- Re-embedding overhead after model/chunk changes

### D. Retrieval

Steps:

1. Build query embedding
2. Hybrid retrieval (vector + FTS + term scores)
3. Rerank using lexical overlap and intent bonus
4. Deduplicate and conflict-resolve

Pros:

- Better precision/recall than single-mode search
- Supports intent-aware improvements

Cons:

- Relative confidence can be misunderstood
- Boilerplate may rank high without focused filters

### E. Answer Generation

Steps:

1. Focus extraction from retrieved chunks
2. Rule-based and optional LLM synthesis
3. Return final answer + references

Pros:

- Grounded output with citation metadata
- Deterministic operation without LLM dependency

Cons:

- Rule-set maintenance overhead
- Edge-case noise still possible

---

## 7) Governance, Risks, and Controls

Key risks:

- Noisy OCR and repetitive boilerplate
- Cross-document retrieval contamination
- Confidence score misinterpretation
- Rule-complexity growth in answering layer

Controls:

- Focused excerpt extraction by query intent
- Conflict resolution and deduplication
- Reference-backed API responses
- Regression test suite for retrieval/answer quality

---

## 8) Roadmap

Priority improvements:

1. Boilerplate suppression at ingestion/chunking stage
2. Query intent classifier before reranking
3. Absolute confidence calibration
4. Document-type routing strategies (DRAWING vs SPECIFICATION)
5. Expanded regression suite for noisy technical PDFs

---

## 9) Operational Appendix

### 9.1 Ingestion command

```bash
python3 -m scripts.run_full_pipeline \
  "<pdf_path>" \
  "<document_name>" \
  "<document_type>" \
  "<discipline>" \
  <authority_level>
```

Example:

```bash
python3 -m scripts.run_full_pipeline \
  "05 43 00 - LAB - RD-03b - Cable Tray Support Detail.pdf" \
  "Cable Tray Support Detail" \
  DRAWING \
  ELECTRICAL \
  1
```

### 9.2 API request

```bash
curl -X POST "http://127.0.0.1:8000/semantic-search/" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What standards or approvals are listed for the ISAT seismic cable assembly?",
    "top_k": 5
  }'
```

---

### PDF Export Notes (optional)

- If your Markdown-to-PDF tool does not render Mermaid directly, export diagrams as images and replace code blocks.
- Recommended print settings: A4, 1-inch margins, section numbering enabled.

