# ⚖️ Indian Legal AI — Technical Architecture & System Flow

> **Project:** Indian Legal RAG & Search System
> **Version:** 2.0
> **Last Updated:** July 2025

---

## 1. System Overview

The Indian Legal AI system is a **Hallucination-Resistant Retrieval-Augmented Generation (RAG)** pipeline purpose-built for Indian Law. It does not rely on an LLM's parametric memory to answer legal questions. Instead, it retrieves the exact statutory text, judicial precedent, and expert commentary from a pre-indexed vector database, injects that context into the LLM's prompt window, and forces the model to reason *exclusively* over the provided evidence.

This architectural decision eliminates the single most dangerous failure mode in legal AI: **hallucinated case citations, fabricated section numbers, and invented legal provisions.**

### 1.1 Core Component Topology

```mermaid
graph TD
    User(["👤 User / Client Application"])
    
    User -->|Legal Query| API["⚡ FastAPI Server<br/>Port 8015"]
    User -->|Legal Query| Streamlit["🖥️ Streamlit UI<br/>Port 8501"]

    subgraph "Offline: Data Ingestion Pipeline"
        direction TB
        RawA["📄 Bare Acts<br/>collection_a_clean.jsonl<br/>78 MB"] 
        RawB["📄 Commentary<br/>collection_B_final.jsonl<br/>91 MB"]
        RawC["📄 Judgments CSV<br/>Law_Collection_C.csv<br/>210 MB"]
        
        RawC -->|"Mistral-Small-22B<br/>Metadata Extraction"| Chunker["🪓 Hybrid Context-Aware<br/>Chunking Pipeline"]
        Chunker -->|"Structured JSONL<br/>448 MB"| EmbedC["Embedding Engine"]
        
        RawA --> EmbedA["Embedding Engine"]
        RawB --> EmbedB["Embedding Engine"]
        
        EmbedA -->|"BAAI/bge-m3<br/>Dense Vectors"| ColA[("🗃️ Collection A<br/>Statutes")]
        EmbedB -->|"BAAI/bge-m3<br/>Dense Vectors"| ColB[("🗃️ Collection B<br/>Commentary")]
        EmbedC -->|"BAAI/bge-m3<br/>Dense Vectors"| ColC[("🗃️ Collection C<br/>Judgments")]
    end

    subgraph "Online: RAG Pipeline"
        direction TB
        API --> QueryEmbed["1️⃣ Query Embedding<br/>BAAI/bge-m3 · CUDA"]
        QueryEmbed --> Search{"2️⃣ Parallel<br/>Collection Search"}
        
        Search -->|"Top 10"| SA[("Collection A")]
        Search -->|"Top 10"| SB[("Collection B")]
        Search -->|"Top 10"| SC[("Collection C")]
        
        SA --> Pool["30 Candidate Chunks"]
        SB --> Pool
        SC --> Pool
        
        Pool --> Reranker["3️⃣ Cross-Encoder Reranking<br/>BAAI/bge-reranker-v2-m3"]
        Reranker -->|"Sort by Score<br/>Select Top-K"| CtxBuild["4️⃣ Context Assembly"]
        CtxBuild --> LLM["5️⃣ LLM Generation<br/>Mistral-Small-22B-Instruct"]
        LLM -->|"Grounded Legal Answer"| API
    end

    subgraph "GPU Cluster: DGX Node"
        direction LR
        GPU0["GPU 0-2:<br/>Embedding + Reranking"]
        GPU3["GPU 3:<br/>Mistral-22B<br/>bfloat16"]
    end
```

### 1.2 Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Vector Database** | ChromaDB (Persistent, HNSW) | Stores and indexes ~160,000+ embedded legal chunks |
| **Embedding Model** | `BAAI/bge-m3` | Converts text into 1,024-dimensional dense vectors |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-v2-m3` | Precision re-scoring of candidate chunks |
| **Generation LLM** | `Mistral-Small-22B-Instruct` | Locally hosted on DGX GPU; reasons over injected context |
| **LLM Serving Layer** | Custom Flask Server (OpenAI-compatible) | Exposes Mistral as an OpenAI-format `/v1/chat/completions` endpoint |
| **API Framework** | FastAPI + Uvicorn | High-performance async REST API |
| **Containerization** | Docker (PyTorch CUDA Runtime) | Reproducible deployment on GPU clusters |
| **Frontend** | Streamlit | Interactive chat UI with side-by-side context panel |
| **Evaluation** | LLM-as-a-Judge (GPT-4o-mini) | Automated benchmarking against ground-truth datasets |

---

## 2. Phase I — Offline Data Ingestion Pipeline

Before the system can answer any queries, the raw legal corpus must be processed, chunked, vectorized, and stored. This is a one-time, GPU-intensive operation.

### 2.1 Pipeline Execution Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE (OFFLINE)                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  Raw JSONL /  │───▶│  Metadata    │───▶│  BAAI/bge-m3         │  │
│  │  CSV Files    │    │  Sanitization│    │  Dense Vectorization │  │
│  └──────────────┘    └──────────────┘    └──────────┬───────────┘  │
│                                                      │              │
│                                          ┌───────────▼───────────┐ │
│                                          │  ChromaDB Persistent  │ │
│                                          │  Storage (Batched)    │ │
│                                          │  Batch Size: 1,000    │ │
│                                          └───────────────────────┘ │
│                                                                     │
│  Special Pipeline for Collection C:                                 │
│  ┌──────────┐    ┌───────────────┐    ┌──────────┐    ┌─────────┐ │
│  │ Raw CSV  │───▶│ Mistral-22B   │───▶│ Recursive│───▶│ Context │ │
│  │ Judgments│    │ Schema Extract│    │ Splitting│    │ Headers │ │
│  └──────────┘    └───────────────┘    └──────────┘    └─────────┘ │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 Embedding Strategy

| Parameter | Value |
|-----------|-------|
| Model | `BAAI/bge-m3` |
| Vector Dimensions | 1,024 |
| Distance Metric | Cosine Similarity |
| Index Algorithm | HNSW (Hierarchical Navigable Small World) |
| Batch Size | 1,000 documents per batch |
| Device | CUDA (GPU-accelerated) |

The embedding model converts each text chunk into a 1,024-dimensional dense vector that captures its semantic meaning. At query time, the user's question is encoded with the **same model**, ensuring perfect alignment between the query vector space and the document vector space.

### 2.3 Collection C: Context-Aware Chunking Pipeline

Raw court judgments are lengthy, unstructured documents (often 10,000+ words). Naive chunking would scatter the court's reasoning across disconnected fragments, destroying the logical coherence that makes legal judgments valuable.

To solve this, Collection C undergoes a **hybrid context-aware chunking pipeline**:

#### Stage 1 — Recursive Character Splitting

| Parameter | Value |
|-----------|-------|
| Chunk Size | 2,000 characters |
| Chunk Overlap | 200 characters |
| Separators | `["\n\n", "\n", ". "]` |

#### Stage 2 — LLM-Based Metadata Extraction

The first and last **3,000 characters** of each judgment are sampled and routed to `Mistral-Small-22B-Instruct` for structured metadata extraction:

```json
{
  "court": "Supreme Court of India",
  "case_title": "Shri Gurbaksh Singh Sibbia vs State of Punjab",
  "case_number": "Criminal Appeal No. 324 of 1985",
  "judgment_date": "1985-04-15",
  "judges": ["Y.V. Chandrachud, CJ"],
  "acts_cited": ["Code of Criminal Procedure, 1973"],
  "sections_cited": ["Section 438", "Section 46(1)"],
  "legal_topics": ["Anticipatory Bail", "Personal Liberty"],
  "outcome": "Appeal Allowed"
}
```

#### Stage 3 — Chunk Classification & Context Header Injection

Each chunk is classified into one of seven semantic categories:

| Category | Description |
|----------|-------------|
| `facts` | Factual matrix and background |
| `issues` | Legal questions framed by the court |
| `arguments_petitioner` | Arguments of the petitioner/appellant |
| `arguments_respondent` | Counter-arguments by the respondent/state |
| `reasoning` | Court's legal analysis (ratio decidendi) |
| `holding` | Operative ruling |
| `final_order` | Final order and directions |

A structured header is prepended to each chunk before embedding:

```
Case: Shri Gurbaksh Singh Sibbia vs State of Punjab | Topic: Anticipatory Bail | Type: reasoning

[Raw Chunk Text]
```

This ensures that when the vector search retrieves a 2,000-character fragment, the embedding model captures not just the text, but the **case identity, legal topic, and structural role** of that fragment within the original judgment.

---

## 3. Phase II — Online Retrieval Pipeline

When a user submits a legal query, the system executes a highly precise, multi-stage retrieval and ranking process.

### 3.1 End-to-End Request Flow

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI Server
    participant EMB as bge-m3 (CUDA)
    participant DB as ChromaDB
    participant RR as bge-reranker-v2-m3
    participant LLM as Mistral-22B (GPU)

    U->>API: POST /api/v1/rag/query
    Note over API: { question, top_k, language }
    
    API->>EMB: Encode query → 1024-dim vector
    EMB-->>API: Query vector

    par Parallel Collection Search
        API->>DB: Query Collection A (Statutes) — Top 10
        API->>DB: Query Collection B (Commentary) — Top 10
        API->>DB: Query Collection C (Judgments) — Top 10
    end
    DB-->>API: 30 candidate chunks

    API->>RR: Score 30 [query, passage] pairs
    RR-->>API: Ranked scores (float)
    Note over API: Sort descending, select Top-K

    API->>LLM: System prompt + Context + Question
    LLM-->>API: Grounded legal answer

    API-->>U: JSON { answer, sources[] }
```

### 3.2 Stage 1 — Query Vectorization

The user's query is encoded using the exact same `BAAI/bge-m3` model that was used during ingestion. This ensures **perfect vector space alignment** — the mathematical distance between the query vector and a document vector accurately reflects their semantic similarity.

```python
query_vector = embedding_model.encode([query]).tolist()
```

### 3.3 Stage 2 — Dense Retrieval (Initial Candidate Selection)

The query vector is fired simultaneously against all three ChromaDB collections. Each collection returns its **Top 10** most semantically similar chunks via approximate nearest-neighbor (ANN) search:

| Collection | Candidates Retrieved | Legal Primitive |
|-----------|---------------------|-----------------|
| `collection_a_statutes` | 10 | Bare Act sections |
| `collection_b_commentary` | 10 | Expert explanations |
| `collection_c_judgments` | 10 | Case law fragments |
| **Total Candidate Pool** | **30** | |

This broad initial retrieval ensures that all three pillars of legal reasoning — statute, commentary, and precedent — are represented in the candidate pool.

### 3.4 Stage 3 — Cross-Encoder Reranking

Dense retrieval (Stage 2) is fast but imprecise. It relies solely on vector similarity, which can surface tangentially related documents. The Cross-Encoder stage provides **surgical precision**.

Unlike the bi-encoder used for initial retrieval (which encodes query and document independently), the Cross-Encoder processes the **query and each candidate chunk together as a single input pair**, enabling deep token-level interaction:

```python
pairs = [[query, block["text"]] for block in candidate_blocks]  # 30 pairs
scores = reranker_model.predict(pairs)                          # 30 float scores
```

The 30 candidates are re-scored and sorted in descending order. Only the **Top-K** (default: 5) highest-scoring chunks survive:

```python
candidate_blocks.sort(key=lambda x: x["score"], reverse=True)
best_blocks = candidate_blocks[:top_k]
```

**Why this matters:** In benchmarking, the Cross-Encoder consistently elevated the correct statutory provision from position 8-12 in the initial retrieval to position 1-3 after reranking, dramatically improving answer accuracy.

### 3.5 Stage 4 — Context Assembly

The surviving top-K chunks are concatenated into a single **Context Block** with source labels:

```
[STATUTE]
Section 300 of the Indian Penal Code — Murder...

[COMMENTARY]
Section 300 provides four clauses defining when culpable homicide becomes murder...

[JUDGMENT]
Case: State of Kerala vs Unni & Ors. | Topic: Murder, Criminal Conspiracy | Type: reasoning
We shall consider the acts of the appellants in relation to each of the clauses of section 300...
```

This labeled structure enables the LLM to distinguish between statutory text, expert commentary, and judicial reasoning, improving citation accuracy in the generated response.

---

## 4. Phase III — Bounded LLM Synthesis & Generation

### 4.1 The Anti-Hallucination Architecture

The single most critical engineering decision in this system is the **strict grounding constraint** imposed on the LLM. The model is never allowed to draw upon its internal parametric knowledge. It is forced to operate as a **pure reasoning engine** over the injected context.

#### System Prompt (Verbatim)

```
You are an expert Legal AI Assistant.
Answer accurately using ONLY the provided context blocks.
Cite your sources.
If the context does not contain the answer, explicitly state that
you do not have enough information to answer.
```

This prompt achieves three critical objectives:

1. **Eliminates hallucination:** The model cannot invent sections, fabricate case names, or cite non-existent provisions.
2. **Forces citation:** Every claim in the response must be traceable to a source chunk.
3. **Enables graceful failure:** If the vector database does not contain the answer, the model will explicitly say so, rather than guessing.

### 4.2 Generation Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `model` | `Mistral-Small-22B-Instruct` | Locally hosted; no data leaves the cluster |
| `temperature` | `0.3` | Low creativity; high factual adherence |
| `max_tokens` | `2048` | Prevents mid-sentence truncation on long legal analyses |
| `frequency_penalty` | `1.0` | Mathematically penalizes word repetition, preventing generation loops |

#### Why `frequency_penalty = 1.0`?

During testing, the LLM exhibited a tendency to enter **repetition loops** — endlessly repeating the same phrase or legal term. This is a known failure mode of autoregressive language models, particularly when generating in domains with repetitive formal language (legal statutes frequently repeat terms like "notwithstanding," "shall," "provided that"). The frequency penalty applies a linear penalty to any token proportional to how many times it has already appeared in the generation, effectively breaking these loops.

### 4.3 Local LLM Hosting — Custom API Server

The generation LLM (`Mistral-Small-22B-Instruct`) is hosted locally on the DGX GPU cluster via a lightweight Flask server that exposes an **OpenAI-compatible** REST API:

| Property | Value |
|----------|-------|
| Endpoint | `http://localhost:8005/v1/chat/completions` |
| Model | `Mistral-Small-22B-Instruct` |
| Precision | `bfloat16` (half-precision for GPU memory efficiency) |
| Device Mapping | `auto` (distributed across available GPUs) |
| API Format | OpenAI Chat Completions (drop-in compatible) |

```python
# Prompt construction for Mistral Instruct format
prompt = ""
for msg in messages:
    if msg["role"] == "system":
        prompt += f"[INST] System: {msg['content']} "
    elif msg["role"] == "user":
        prompt += f"\n\nUser: {msg['content']} [/INST]"
```

This architecture means **no legal data ever leaves the institutional network**. The entire pipeline — embedding, retrieval, reranking, and generation — executes on-premises.

---

## 5. Evaluation Framework — LLM-as-a-Judge

### 5.1 Overview

The system includes a comprehensive automated evaluation framework that uses an external LLM to grade the quality of generated answers against ground-truth reference answers. This is commonly known as the **LLM-as-a-Judge** paradigm.

### 5.2 Evaluation Pipeline Architecture

```mermaid
graph LR
    QA["Test Dataset<br/>Question + Ground Truth"] --> RAG["RAG Pipeline<br/>Retrieve + Generate"]
    RAG --> GenAns["Generated Answer"]
    GenAns --> Judge["LLM-as-a-Judge<br/>GPT-4o-mini"]
    QA --> Judge
    Judge --> Score["Score: 1-10<br/>+ Explanation"]
    Score --> CSV["Results CSV"]
```

### 5.3 Evaluation Types

#### Type 1: Academic QA Benchmark (`evaluate_rag.py`)

| Property | Value |
|----------|-------|
| Input | `Law_Test.csv` (150 question-answer pairs) |
| Output | `Evaluation_Results.csv` |
| Judge Model | `gpt-4o-mini` |
| Scoring | 1-10 scale with per-question explanations |

The judge compares the generated answer against the ground-truth answer and scores it on factual alignment:

```
Score 9-10: Generated answer captures all key facts from ground truth
Score 5-8:  Partially correct; some facts missing or tangential
Score 1-4:  Incorrect, hallucinated, or failed to answer
```

#### Type 2: Practical Stress Tests (`evaluate_practical_rag.py`)

| Property | Value |
|----------|-------|
| Input | `expected answers.txt` (25 real-world scenarios) |
| Output | `Practical_Evaluation_Results.csv` |
| Judge Model | `gpt-4o-mini` |
| Scoring | 1-10 scale based on legal concept identification |

These scenarios are deliberately written in **everyday civilian language** — the way a layperson would describe a legal problem. The evaluator checks whether the AI successfully maps the plain-language description to the correct legal provisions.

### 5.4 Benchmark Results

| Benchmark | Volume | Score |
|-----------|--------|-------|
| Academic QA | 150 questions | Evaluated per-question via LLM-as-a-Judge |
| Practical Stress Tests | 25 scenarios | **7.64 / 10.0** |

---

## 6. API Specification

### 6.1 Endpoint

| Method | Path | Port |
|--------|------|------|
| `POST` | `/api/v1/rag/query` | `8015` |

### 6.2 Request Schema

```json
{
  "question": "What is the punishment for theft under the Indian Penal Code?",
  "top_k": 5,
  "language": "English"
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `question` | `string` | *required* | The user's legal query |
| `top_k` | `integer` | `5` | Number of top-ranked chunks to use for generation |
| `language` | `string` | `"English"` | Target language for the response |

### 6.3 Response Schema

```json
{
  "answer": "Under Section 379 of the Indian Penal Code, whoever commits theft shall be punished with imprisonment of either description for a term which may extend to three years, or with fine, or with both...",
  "sources": [
    {
      "source": "STATUTE",
      "text": "379. Punishment for theft - Whoever commits theft shall be punished...",
      "score": 0.9876
    },
    {
      "source": "JUDGMENT",
      "text": "Case: State vs. Ram Kumar | Topic: Theft | Type: reasoning...",
      "score": 0.8921
    },
    {
      "source": "COMMENTARY",
      "text": "Section 379 provides the punishment for the offence of theft...",
      "score": 0.8544
    }
  ]
}
```

| Field | Type | Description |
|-------|------|-------------|
| `answer` | `string` | The AI-generated legal response, grounded in retrieved context |
| `sources` | `array[SourceBlock]` | The top-K chunks used, with source type, text, and reranker score |
| `sources[].source` | `string` | One of `STATUTE`, `COMMENTARY`, or `JUDGMENT` |
| `sources[].score` | `float` | Cross-encoder relevance score (higher = more relevant) |

---

## 7. Frontend — Streamlit UI

The system includes a Streamlit-based interactive interface featuring a **side-by-side layout**:

| Panel | Width | Content |
|-------|-------|---------|
| **Left (60%)** | Chat Interface | Conversational Q&A with the Legal AI |
| **Right (40%)** | Retrieved Context | Raw legal chunks pulled from the vector database, with source labels and relevance scores |

This design provides **full transparency**: the user can see *exactly* which statutes, judgments, and commentary the AI used to construct its answer, enabling independent verification of every claim.

### 7.1 Key UI Features

- **Language Selector:** Dropdown to select from 9 Indian languages (English, Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam)
- **Scrollable Context Panel:** Each retrieved chunk is displayed in an expandable section showing its source and relevance score
- **Persistent Chat History:** Full session state management via `st.session_state`
- **Cached Model Loading:** Models and database connections are loaded once via `@st.cache_resource`, preventing re-initialization on each interaction

---

## 8. Deployment Architecture

### 8.1 Docker Configuration

The system is containerized using the official PyTorch CUDA runtime image:

```dockerfile
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY dgx_rag_api.py .

EXPOSE 8015

CMD ["python", "dgx_rag_api.py"]
```

### 8.2 DGX Cluster Deployment

| Component | GPU | Port | Process |
|-----------|-----|------|---------|
| Embedding + Reranker Models | GPU 0-2 | 8015 | FastAPI server |
| Mistral-Small-22B-Instruct | GPU 3 | 8005 | Flask model server |
| ChromaDB | CPU (Disk-backed) | — | Persistent storage |

### 8.3 Public Access via Cloudflare Tunnel

For external testing and demonstrations, the DGX-hosted API is exposed to the public internet via a **Cloudflare Quick Tunnel** — a zero-configuration, zero-cost reverse proxy:

```bash
# Start the tunnel (generates a random public URL)
nohup cloudflared tunnel --url http://localhost:8015 > tunnel.log 2>&1 &
```

This provides a temporary HTTPS URL (e.g., `https://xxx-xxx.trycloudflare.com`) that proxies requests directly to the DGX node without requiring any firewall configuration, DNS setup, or SSL certificate management.

---

## 9. Operational Scripts — File Reference

| Script | Purpose |
|--------|---------|
| `pipeline_embedding.py` | Ingests all 3 JSONL files into ChromaDB using `bge-large-en-v1.5` (v1) |
| `pipeline_embedding_multilingual.py` | Ingests all 3 JSONL files into ChromaDB using `BAAI/bge-m3` (v2) |
| `pipeline_rag.py` | Interactive CLI-based RAG pipeline (local testing) |
| `dgx_rag_api.py` | FastAPI production server — v1 (bge-large-en) |
| `dgx_rag_api_multilingual.py` | FastAPI production server — v2 (bge-m3 + bge-reranker-v2-m3) |
| `custom_api_server.py` | Flask server hosting Mistral-22B locally on DGX GPU |
| `streamlit_app.py` | Streamlit chat UI with side-by-side context panel |
| `update_collection_b.py` | Surgical update script for Collection B (Commentary) |
| `evaluate_rag.py` | 150-question academic benchmark (LLM-as-a-Judge) |
| `evaluate_practical_rag.py` | 25-scenario practical stress test (LLM-as-a-Judge) |
| `test_public_rag_api.py` | End-to-end API testing script for public Cloudflare URLs |
| `Dockerfile` | Container definition for GPU-accelerated deployment |

---

> **Document Classification:** Internal Technical Documentation
> **Prepared By:** Legal AI Development Team
