# General Law AI — Data Preparation Standard Operating Procedure (SOP)

**Team:** AI & DS (Artificial Intelligence & Data Science)
**Project:** Indian Legal AI — General Law RAG System
**Version:** 2.0
**Date:** August 2026
**Prepared By:** AI & DS Team, SASTRA Deemed University

---

## 1. Objective

This document describes the complete end-to-end data preparation workflow for the **General Law AI** system — a Retrieval-Augmented Generation (RAG) pipeline for Indian Legal Question Answering. It covers the sourcing, cleaning, structuring, chunking, embedding, and ingestion of all legal data used by the system.

The system's knowledge base is organized into **three distinct collections**, each representing a foundational pillar of legal reasoning:

| # | Collection | Legal Primitive | Purpose |
|---|-----------|----------------|---------|
| **A** | Bare Acts & Statutes | Legislative Text | The *letter of the law* — raw statutory provisions |
| **B** | Commentary & Explanations | Doctrinal Analysis | The *spirit of the law* — expert interpretation |
| **C** | Judgments & Precedents | Case Law | The *application of the law* — how courts have ruled |

---

## 2. Data Sources

### 2.1 Collection A — Bare Acts & Statutes

| Property | Value |
|----------|-------|
| **Source File** | `collection_a_clean.jsonl` |
| **File Size** | ~78 MB |
| **Approx. Chunks** | 30,000+ |

**Primary Sources:**

| # | Dataset | Platform | URL |
|---|---------|----------|-----|
| 1 | `mratanusarkar/Indian-Laws` | HuggingFace | https://huggingface.co/datasets/mratanusarkar/Indian-Laws |
| 2 | `harshitv804/Indian_Penal_Code` | HuggingFace | https://huggingface.co/datasets/harshitv804/Indian_Penal_Code |

**Coverage:** Indian Penal Code (IPC), Code of Criminal Procedure (CrPC), Constitution of India, Indian Contract Act, Hindu Marriage Act, Companies Act, IT Act, Income Tax Act, GST Act, Industrial Disputes Act, Environment Protection Act, and more.

**Fields per Record:**

| Field | Type | Description |
|-------|------|-------------|
| `act_name` | string | Name of the legislation (e.g., "The Indian Penal Code, 1860") |
| `section_number` | string | Section/Article identifier |
| `section_title` | string | Title of the section |
| `text` | string | Full statutory text of the provision |

---

### 2.2 Collection B — Legal Commentary & Explanations

| Property | Value |
|----------|-------|
| **Source File** | `collection_B_final.jsonl` |
| **File Size** | ~91 MB |
| **Approx. Chunks** | 30,000+ |

**Source Type:** Curated expert legal commentary, textbook-grade summaries, and annotated interpretive text.

**Purpose:** Provides plain-language explanations, doctrinal analysis, and expert commentary that bridge the gap between dense statutory language and practical understanding. Each chunk is designed to complement the raw statutory text from Collection A.

**Fields per Record:**

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | Expert commentary or simplified explanation |
| `metadata` | dict | Source attribution, related acts/sections |

---

### 2.3 Collection C — Judgments & Precedents

| Property | Value |
|----------|-------|
| **Source File (Raw)** | `Law_Collection_C.csv` (~210 MB) |
| **Source File (Processed)** | `Collection_C_Structured_Chunks_Mistral.jsonl` (~448 MB) |
| **Approx. Chunks** | 100,000+ |

**Primary Source:**

| Dataset | Platform | URL |
|---------|----------|-----|
| `ninadn/indian-legal` | HuggingFace | https://huggingface.co/datasets/ninadn/indian-legal |

**Coverage:** Indian Supreme Court & High Court Judgments.

**Fields per Processed Record:**

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | Chunked judgment text with prepended context header |
| `court` | string | Court name (e.g., "Supreme Court of India") |
| `case_title` | string | Full case title |
| `case_number` | string | Case filing number |
| `judgment_date` | string | Date of judgment (YYYY-MM-DD) |
| `judges` | list | Names of presiding judges |
| `acts_cited` | list | Acts referenced in the judgment |
| `sections_cited` | list | Specific sections cited |
| `legal_topics` | list | Legal topics covered |
| `outcome` | string | Final outcome (e.g., "Appeal Allowed") |
| `chunk_type` | string | One of: `facts`, `issues`, `arguments_petitioner`, `arguments_respondent`, `reasoning`, `holding`, `final_order` |

---

## 3. Data Preparation Pipeline

### 3.1 Collections A & B — Direct Ingestion

Collections A and B arrive in pre-structured JSONL format and do not require complex preprocessing. The pipeline is:

```
Raw JSONL → Metadata Sanitization → BAAI/bge-m3 Embedding → ChromaDB Storage
```

**Metadata Sanitization Rules:**

| Rule | Action |
|------|--------|
| `None` / `null` values | Dropped entirely |
| Lists (e.g., `["Section 302", "Section 304"]`) | Serialized to comma-separated string |
| Nested dicts | Serialized to JSON string |
| Native types (`str`, `int`, `float`, `bool`) | Passed through unchanged |

---

### 3.2 Collection C — Hybrid Context-Aware Chunking Pipeline

Raw court judgments are lengthy, unstructured documents (often 10,000+ words). A naive chunking approach would scatter the court's reasoning across disconnected fragments. To solve this, Collection C undergoes a **three-stage LLM-assisted chunking pipeline:**

#### Stage 1: Recursive Character Splitting

| Parameter | Value |
|-----------|-------|
| Chunk Size | 2,000 characters |
| Chunk Overlap | 200 characters |
| Separators | `["\n\n", "\n", ". "]` |

#### Stage 2: LLM-Based Metadata Extraction (Mistral-Small-22B-Instruct)

The first and last **3,000 characters** of each raw judgment are sampled and routed to `Mistral-Small-22B-Instruct` (hosted locally on DGX GPU) to extract a structured legal schema:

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

#### Stage 3: Chunk Classification & Context Header Injection

Each individual text chunk is classified by the LLM into one of seven semantic categories:

| Category | Description |
|----------|-------------|
| `facts` | Factual matrix and background of the case |
| `issues` | Legal questions framed by the court |
| `arguments_petitioner` | Arguments advanced by the petitioner/appellant |
| `arguments_respondent` | Counter-arguments by the respondent/state |
| `reasoning` | Court's legal analysis and ratio decidendi |
| `holding` | Operative holding / ruling of the court |
| `final_order` | Final order and directions issued |

A **structured context header** is prepended to each chunk before embedding:

```
Case: Shri Gurbaksh Singh Sibbia vs State of Punjab | Topic: Anticipatory Bail | Type: reasoning

[Raw Chunk Text]
```

This ensures that even a small 2,000-character chunk carries its full document-level context (case identity, legal topic, structural role) into the vector space.

---

## 4. Embedding & Vectorization

| Parameter | Value |
|-----------|-------|
| **Embedding Model** | `BAAI/bge-m3` (Multilingual) |
| **Vector Dimensions** | 1,024 |
| **Distance Metric** | Cosine Similarity |
| **Index Algorithm** | HNSW (Hierarchical Navigable Small World) |
| **Batch Size** | 1,000 documents per batch |
| **Device** | CUDA (GPU-accelerated on NVIDIA DGX H200) |
| **Vector Database** | ChromaDB (Persistent, disk-backed) |

**Why BAAI/bge-m3?**
This model natively supports multilingual text (English, Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam), enabling the system to accept queries in any of these languages and still match them against English-language statutes and judgments.

---

## 5. Quality Assurance & Evaluation

The system includes an offline automated evaluation framework using the **LLM-as-a-Judge** paradigm:

| Benchmark | Dataset | Volume | Score |
|-----------|---------|--------|-------|
| Academic QA | `Law_Test.csv` (HuggingFace: `nisaar/Lawyer_GPT_India`) | 150 questions | Evaluated per-question |
| Practical Stress Tests | `expected answers.txt` (manually authored) | 25 real-world scenarios | **7.64 / 10.0** |

The judge model (`gpt-4o-mini`) compares generated answers against ground-truth reference answers and scores on a 1–10 scale for factual alignment, legal accuracy, and completeness.

---

## 6. Data Volume Summary

| Collection | Source File | File Size | Approx. Chunks | Domain |
|-----------|------------|-----------|----------------|--------|
| A — Statutes | `collection_a_clean.jsonl` | 78 MB | 30,000+ | Bare Acts |
| B — Commentary | `collection_B_final.jsonl` | 91 MB | 30,000+ | Expert Commentary |
| C — Judgments | `Collection_C_Structured_Chunks_Mistral.jsonl` | 448 MB | 100,000+ | Case Law |
| **Total** | | **~617 MB** | **~160,000+** | |

---

## 7. Infrastructure

| Component | Specification |
|-----------|---------------|
| **Compute** | NVIDIA DGX Node (8× H200 GPUs, 80 GB each) |
| **Embedding + Reranking** | GPU 0–2 |
| **LLM Generation** | GPU 3 (Mistral-Small-22B-Instruct, bfloat16) |
| **Vector Database** | ChromaDB (CPU, disk-backed persistent storage) |
| **API Framework** | FastAPI + Uvicorn (Port 8015) |
| **LLM Server** | Custom Flask (OpenAI-compatible, Port 8005) |
| **External Access** | Cloudflare Quick Tunnel (Zero-config HTTPS) |

---

## 8. File Reference

| File | Purpose |
|------|---------|
| `pipeline_embedding_multilingual.py` | Ingests all 3 JSONL files into ChromaDB using `BAAI/bge-m3` |
| `dgx_rag_api_multilingual.py` | FastAPI production RAG server (v2) |
| `custom_api_server.py` | Flask server hosting Mistral-22B locally |
| `streamlit_app.py` | Streamlit chat UI with context panel |
| `evaluate_rag.py` | 150-question academic benchmark |
| `evaluate_practical_rag.py` | 25-scenario practical stress test |

---

**Document Classification:** Data Preparation SOP — For SoL Team Reference
**Prepared By:** AI & DS Team, SASTRA Deemed University
