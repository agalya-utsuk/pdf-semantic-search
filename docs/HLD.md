# PDF Semantic Search - High Level Design (HLD)

## 1. Executive Summary

This document presents the high-level architecture for the `pdf-semantic-search` platform. The platform ingests engineering PDFs, converts them into semantically searchable knowledge units, and serves grounded answers through a FastAPI endpoint with source references.

Primary outcomes:

- Deterministic ingestion pipeline for new documents.
- Hybrid retrieval that combines vector and lexical relevance.
- Answer generation with traceable evidence and confidence metadata.
- Architecture suitable for technical governance, operational review, and iterative enhancement.

## 2. Objectives

- Ingest PDF documents into a normalized storage model.
- Build chunk-level semantic index for retrieval.
- Support natural-language Q&A against ingested corpus.
- Return grounded answers with references (document/page/chunk).
- Provide a modular architecture that can evolve with better ranking and answer quality logic.

## 3. Scope

In scope:

- Ingestion (`ingest_pdf`)
- Semantic chunking (`run_semantic_chunking`)
- Embedding generation (`generate_chunk_embeddings`)
- Retrieval (`run_hybrid_search`, `resolve_conflicts`)
- Answer generation (`_extract_focused_answer`, `synthesize_answer`, `summarize_document`)

Out of scope:

- UI layer
- Authentication/authorization
- Multi-tenant data isolation
- Cost governance for external LLM APIs

## 4. System Context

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

## 5. End-to-End Sequence (User Query)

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

## 6. Retrieval + Answer Generation Sequence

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

## 7. Pipeline Flow (Ingestion to Index)

```mermaid
flowchart TD
    A[Input args: pdf_path, document_name, document_type, discipline, authority_level]
    A --> B[Step 1: ingest_pdf]
    B --> C[Create Document row]
    C --> D[For each page: detect page type]
    D --> E[Extract text blocks]
    D --> F[Extract tables]
    D --> G[Extract images metadata]
    E --> H[Store ContentBlock PARAGRAPH]
    F --> I[Store ContentBlock TABLE]
    G --> J[Store ContentBlock IMAGE]
    H --> K[Section detection and Section rows]
    I --> K
    J --> K
    K --> L[Step 2: semantic chunking]
    L --> M[Create SemanticChunk rows]
    M --> N[Extract numeric entities]
    N --> O[Store NumericEntity rows]
    O --> P[Step 3: generate embeddings]
    P --> Q[Store ChunkEmbedding rows]
```

## 8. Data Model (ERD)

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

    DOCUMENTS {
      uuid id PK
      string document_name
      string document_type
      string discipline
      string revision
      date issue_date
      int governing_priority
      text source_path
      string checksum
      datetime created_at
      datetime updated_at
    }

    PAGES {
      uuid id PK
      uuid document_id FK
      int page_number
      float width
      float height
      string page_type
    }

    CONTENT_BLOCKS {
      uuid id PK
      uuid page_id FK
      string block_type
      text text
      jsonb bbox
      float font_size
      float confidence
    }

    SECTIONS {
      uuid id PK
      uuid document_id FK
      string section_code
      string section_title
      uuid parent_section_id FK
      string section_type
    }

    SEMANTIC_CHUNKS {
      uuid id PK
      uuid document_id FK
      uuid section_id FK
      uuid page_id FK
      string chunk_type
      string discipline
      string intent
      text content
      text normalized_content
      int authority_level
    }

    CHUNK_EMBEDDINGS {
      uuid id PK
      uuid chunk_id FK
      string embedding_type
      vector embedding
      string model_name
    }

    NUMERIC_ENTITIES {
      uuid id PK
      uuid chunk_id FK
      string entity_name
      float value
      string unit
      string comparator
      string context
    }

    STANDARDS_REFERENCES {
      uuid id PK
      uuid chunk_id FK
      string standard_name
      string section
      string jurisdiction
    }

    RELATIONSHIPS {
      uuid id PK
      uuid source_chunk_id FK
      uuid target_chunk_id FK
      string relation_type
    }
```

## 9. Phase Design: Steps, Pros, and Cons

### 9.1 Ingestion

Steps:

1. Load PDF and compute checksum.
2. Persist document metadata.
3. Iterate pages and classify page type.
4. Extract text/table/image-derived blocks.
5. Detect and store section hierarchy.
6. Persist content blocks with coordinates and confidence.

Pros:

- Full provenance at document/page/block level.
- Flexible handling for mixed PDF content types.
- Metadata supports authority-aware conflict handling.

Cons:

- OCR and layout noise can degrade downstream quality.
- Header/footer duplication often propagates to retrieval.
- Table extraction reliability is PDF-layout dependent.

### 9.2 Chunking

Steps:

1. Read paragraph/table content blocks.
2. Sort by page and bbox order.
3. Build overlapping semantic chunks with min/max thresholds.
4. Persist chunk metadata and normalized content.
5. Extract numeric entities and persist.

Pros:

- Better retrieval relevance than page-level matching.
- Overlap reduces boundary context loss.
- Numeric extraction improves technical QA support.

Cons:

- Boundary heuristics still imperfect for complex layouts.
- Noisy source text creates noisy chunks.
- Tuning needed across document types.

### 9.3 Embedding

Steps:

1. Generate vectors per chunk.
2. Persist vector + model metadata to `chunk_embeddings`.

Pros:

- Strong semantic recall for paraphrased questions.
- Enables efficient ANN-style similarity in pgvector.

Cons:

- Embedding quality tied to model and chunk quality.
- Reindexing required after model/chunking changes.

### 9.4 Retrieval

Steps:

1. Build query embedding (expanded query).
2. Execute hybrid SQL:
   - vector similarity
   - FTS rank
   - term hit score
3. Rerank with lexical overlap and intent bonuses.
4. Resolve duplicate/conflicting hits.
5. Return top-k with confidence metadata.

Pros:

- Better than vector-only retrieval in technical corpus.
- Intent bonuses improve targeted question classes.
- Scored references improve auditability.

Cons:

- Confidence is relative (top-k normalized), not absolute.
- Boilerplate can still outrank if intent is underspecified.
- Cross-document bleed possible without stronger routing.

### 9.5 Answer Generation

Steps:

1. Convert each hit to focused excerpt.
2. Build final answer from top excerpts:
   - rule-based logic (default)
   - LLM path if API key exists
3. Return answer and references.

Pros:

- Grounded by design (source evidence attached).
- Deterministic behavior for known patterns.
- LLM optional; system still works without it.

Cons:

- Rule growth increases maintenance overhead.
- OCR artifacts can still appear in edge cases.
- Requires continuous query-intent tuning.

## 10. API Contract

Endpoint:

- `POST /semantic-search/`

Request:

```json
{
  "query": "What standards or approvals are listed for the ISAT seismic cable assembly?",
  "top_k": 5
}
```

Response shape:

```json
{
  "query": "...",
  "answer": "...",
  "references": [
    {
      "excerpt": "...",
      "document_name": "...",
      "document_type": "...",
      "page_number": 4,
      "authority_level": 1,
      "chunk_id": "...",
      "scores": {
        "similarity": 0.24,
        "vector_similarity": 0.24,
        "final_score": 0.249,
        "confidence": 1.0
      }
    }
  ]
}
```

## 11. Risks and Mitigations

- OCR noise and repetitive boilerplate  
  - Mitigation: focused extraction and intent-specific filters.
- Misleading confidence interpretation  
  - Mitigation: communicate confidence as relative rank confidence.
- Mixed document retrieval contamination  
  - Mitigation: document-type or source-aware retrieval constraints.
- Rule complexity growth  
  - Mitigation: centralize intent handlers and expand regression tests.

## 12. Roadmap Recommendations

1. Boilerplate suppression at ingestion/chunking stage.
2. Intent classifier before retrieval reranking.
3. Absolute confidence calibration and abstain policy.
4. Document-type routing (DRAWING-first vs SPECIFICATION-first).
5. Expanded regression suites for noisy technical OCR scenarios.

## 13. Appendix A: Ingestion Command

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

