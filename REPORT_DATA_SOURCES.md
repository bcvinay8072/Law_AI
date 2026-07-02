# 📂 Indian Legal AI — Data Sources & Knowledge Base Report

> **Project:** Indian Legal RAG & Search System
> **Version:** 2.0
> **Last Updated:** July 2025

---

## 1. Executive Summary

This document provides a comprehensive breakdown of every data source ingested into the Indian Legal AI system's vector database. The knowledge base is architecturally partitioned into **four distinct collections**, each representing a fundamental pillar of legal reasoning:

| # | Collection | Legal Primitive | Purpose |
|---|-----------|----------------|---------|
| **A** | Bare Acts & Statutes | Legislative Text | The *letter of the law* — raw, authoritative statutory provisions |
| **B** | Commentary & Explanations | Doctrinal Analysis | The *spirit of the law* — expert interpretation and simplified explanations |
| **C** | Judgments & Precedents | Case Law | The *application of the law* — how courts have ruled in practice |
| **D** | Evaluation QA Pairs | Benchmark Data | Quality assurance — automated grading of system accuracy |

This separation is not arbitrary. It mirrors how legal professionals reason: they consult the **statute** to know the rule, the **commentary** to understand intent and scope, and **precedent** to see how the rule was applied in real disputes. The AI system replicates this exact cognitive workflow.

---

## 2. Collection A — Bare Acts & Statutes

### 2.1 Overview

| Property | Value |
|----------|-------|
| **Collection ID** | `collection_a_statutes` |
| **Source File** | `collection_a_clean.jsonl` |
| **File Size** | ~78 MB |
| **Legal Domain** | Indian Legislation — Central & State Acts |
| **ChromaDB Distance Metric** | Cosine Similarity (HNSW) |

### 2.2 Description

This collection constitutes the **Primary Legal Knowledge Base** of the entire system. It contains the original, unedited, and unabridged text of Indian legal statutes — commonly referred to as **Bare Acts**. Every section, sub-section, proviso, explanation, illustration, and schedule is preserved verbatim from the official legislative text.

This is the **absolute ground truth** for legal information retrieval. When the AI cites "Section 302 of the Indian Penal Code," the exact text it references originates from this collection.

### 2.3 Data Sources

#### Source 1: Indian Laws Dataset

| Property | Value |
|----------|-------|
| **Dataset** | `mratanusarkar/Indian-Laws` |
| **Platform** | HuggingFace Datasets |
| **URL** | [huggingface.co/datasets/mratanusarkar/Indian-Laws](https://huggingface.co/datasets/mratanusarkar/Indian-Laws) |
| **Coverage** | Comprehensive corpus of Indian Central Acts |

This dataset provides a structured, machine-readable representation of Indian legislation. Each record includes:
- The **Act name** (e.g., *The Indian Penal Code, 1860*)
- The **Section number** and its **title**
- The **full statutory text** of the provision
- Associated metadata (chapter, part, schedule references)

#### Source 2: The Indian Penal Code, 1860 (Dedicated PDF)

| Property | Value |
|----------|-------|
| **Dataset** | `harshitv804/Indian_Penal_Code` |
| **Platform** | HuggingFace Datasets |
| **URL** | [huggingface.co/datasets/harshitv804/Indian_Penal_Code](https://huggingface.co/datasets/harshitv804/Indian_Penal_Code) |
| **Format** | Extracted from Book PDF |
| **Coverage** | IPC Sections 1–511 (Complete) |

This supplementary source was specifically ingested to ensure the Indian Penal Code — the single most queried statute in the system — has **complete and redundant coverage**, including all 511 sections, their exceptions, illustrations, and explanatory notes.

### 2.4 Scope of Legislation Covered

The combined sources encompass statutes across multiple domains of Indian law, including but not limited to:

| Domain | Key Acts |
|--------|----------|
| Criminal Law | Indian Penal Code (IPC), 1860; Code of Criminal Procedure (CrPC), 1973 |
| Constitutional Law | The Constitution of India, 1950 |
| Civil & Property Law | Indian Contract Act, 1872; Transfer of Property Act, 1882 |
| Family & Personal Law | Hindu Marriage Act, 1955; Hindu Succession Act, 1956 |
| Commercial & Corporate | Companies Act, 2013; Negotiable Instruments Act, 1881 |
| Cyber & Information Law | Information Technology Act, 2000 |
| Tax & Revenue | Income Tax Act, 1961; Goods and Services Tax Act, 2017 |
| Labour & Employment | Industrial Disputes Act, 1947; Factories Act, 1948 |
| Environmental Law | Environment Protection Act, 1986; Water Act, 1974 |

---

## 3. Collection B — Legal Commentary & Explanations

### 3.1 Overview

| Property | Value |
|----------|-------|
| **Collection ID** | `collection_b_commentary` |
| **Source File** | `collection_B_final.jsonl` |
| **File Size** | ~91 MB |
| **Legal Domain** | Doctrinal Analysis, Textbook Summaries, Expert Commentary |
| **ChromaDB Distance Metric** | Cosine Similarity (HNSW) |

### 3.2 Description

Statutory text is notoriously dense, archaic, and written in a style optimized for legal precision rather than human comprehension. A bare reading of Section 300 of the IPC, for example, lists four clauses and five exceptions for murder — but a layperson (or even a junior advocate) may struggle to understand the *practical distinction* between murder and culpable homicide not amounting to murder.

This collection acts as the **Interpretative Layer**. It bridges the gap between the rigid text of the law and its real-world meaning by providing:

- **Simplified plain-language explanations** of complex statutory provisions
- **Expert commentary** analyzing the intent and scope of legislation
- **Doctrinal analysis** connecting related sections across multiple acts
- **Annotated notes** clarifying amendments, insertions, and repeals

### 3.3 Data Sources

| Property | Value |
|----------|-------|
| **Source Type** | Proprietary & Curated |
| **Format** | Structured JSONL |
| **Curation Method** | Expert-curated legal explanations, textbook-grade summaries, and annotated commentary |

This collection was assembled from curated legal commentary documents, synthesized explanations, and structured interpretive text. Each chunk is designed to provide contextual clarity when retrieved alongside raw statutory text from Collection A, enabling the AI to present both the *exact legal text* and a *clear explanation* of what it means in practice.

### 3.4 Retrieval Synergy with Collection A

The system is designed so that a single query often retrieves chunks from **both** Collection A and Collection B simultaneously. For example:

| User Query | Collection A (Statute) | Collection B (Commentary) |
|-----------|----------------------|--------------------------|
| *"What is judicial separation?"* | Section 10, Hindu Marriage Act, 1955 (raw text) | Explanation of grounds, procedure, distinction from divorce |
| *"What is the FIR procedure?"* | Section 154, CrPC, 1973 (raw text) | Summary of *Lalita Kumari v. Govt of UP* and mandatory registration analysis |

This dual-retrieval pattern is a core architectural advantage: the statute provides **legal authority**, while the commentary provides **comprehensibility**.

---

## 4. Collection C — Judgments & Precedents

### 4.1 Overview

| Property | Value |
|----------|-------|
| **Collection ID** | `collection_c_judgments` |
| **Source File** | `Collection_C_Structured_Chunks_Mistral.jsonl` |
| **File Size** | ~448 MB |
| **Original Raw Data** | `Law_Collection_C.csv` (~210 MB) |
| **Legal Domain** | Indian Court Judgments — Supreme Court, High Courts |
| **ChromaDB Distance Metric** | Cosine Similarity (HNSW) |

### 4.2 Description

In the Indian legal system, judicial precedent established by the Supreme Court is binding on all lower courts (Article 141 of the Constitution). High Court decisions carry persuasive authority across jurisdictions. This collection is therefore **indispensable** for any system claiming to provide comprehensive legal counsel.

This collection contains an exhaustive repository of **Indian Court Judgments** that have been semantically chunked and enriched with structured metadata. Each judgment is decomposed into its constituent parts:

| Chunk Type | Description |
|-----------|-------------|
| `facts` | The factual matrix and background of the case |
| `issues` | The specific legal questions framed by the court |
| `arguments_petitioner` | Arguments advanced by the petitioner/appellant |
| `arguments_respondent` | Counter-arguments by the respondent/state |
| `reasoning` | The court's legal analysis and ratio decidendi |
| `holding` | The operative holding / ruling of the court |
| `final_order` | The final order and directions issued |

### 4.3 Data Source

| Property | Value |
|----------|-------|
| **Dataset** | `ninadn/indian-legal` |
| **Platform** | HuggingFace Datasets |
| **URL** | [huggingface.co/datasets/ninadn/indian-legal](https://huggingface.co/datasets/ninadn/indian-legal) |
| **Coverage** | Indian Supreme Court & High Court Judgments |

### 4.4 Hybrid Context-Aware Chunking Pipeline

Unlike Collections A and B (which arrive pre-chunked), Collection C undergoes a sophisticated **two-tiered LLM-assisted chunking pipeline** before ingestion:

#### Stage 1: Recursive Character Splitting

| Parameter | Value |
|-----------|-------|
| Chunk Size | 2,000 characters |
| Chunk Overlap | 200 characters |
| Separators | `["\n\n", "\n", ". "]` |

#### Stage 2: LLM-Based Metadata Extraction

Before splitting, the first and last **3,000 characters** of each raw judgment are sampled and routed to `Mistral-Small-22B-Instruct` to extract a structured legal schema:

```json
{
  "court": "Supreme Court of India",
  "case_title": "Shri Gurbaksh Singh Sibbia & Ors. vs State of Punjab",
  "case_number": "Criminal Appeal No. 324 of 1985",
  "judgment_date": "1985-04-15",
  "judges": ["Y.V. Chandrachud, CJ", "P.N. Bhagwati, J"],
  "acts_cited": ["Code of Criminal Procedure, 1973"],
  "sections_cited": ["Section 438", "Section 46(1)"],
  "legal_topics": ["Anticipatory Bail", "Personal Liberty"],
  "outcome": "Appeal Allowed"
}
```

#### Stage 3: Chunk Classification & Context Injection

Each individual text chunk is classified by the LLM into one of the seven section types listed above. A **structured header is prepended** to the raw text before embedding to ensure the vector search retrieves the chunk with its document-level context intact:

```
Case: Shri Gurbaksh Singh Sibbia vs State of Punjab | Topic: Anticipatory Bail | Type: arguments_petitioner

[Raw Chunk Text Content]
```

This ensures that even when a small 2,000-character chunk is retrieved, the search engine understands *which case it belongs to*, *what legal topic it discusses*, and *what role it plays* within the judgment structure.

---

## 5. Collection D — Evaluation & Benchmarking Dataset

### 5.1 Overview

| Property | Value |
|----------|-------|
| **Collection ID** | N/A (Not stored in ChromaDB — used offline) |
| **Source Files** | `Law_Test.csv`, `expected answers.txt` |
| **Purpose** | Automated quality assurance and system benchmarking |

### 5.2 Description

This collection does **not** feed the RAG retrieval pipeline at runtime. Instead, it is used strictly for **offline automated evaluation** via an LLM-as-a-Judge framework. It assesses the accuracy, relevance, completeness, and grounding of the AI's generated responses by comparing them against expert-authored reference answers.

### 5.3 Data Sources

#### Source 1: Academic QA Benchmark

| Property | Value |
|----------|-------|
| **Dataset** | `nisaar/Lawyer_GPT_India` |
| **Platform** | HuggingFace Datasets |
| **URL** | [huggingface.co/datasets/nisaar/Lawyer_GPT_India](https://huggingface.co/datasets/nisaar/Lawyer_GPT_India) |
| **Volume** | 150 question-answer pairs |
| **Coverage** | Theoretical and academic legal questions |

#### Source 2: Practical Scenario Stress Tests

| Property | Value |
|----------|-------|
| **Source** | Manually authored by the development team |
| **Volume** | 25 real-world legal scenarios |
| **Coverage** | Civilian-language problems mapped to specific IPC/CrPC sections |

These scenarios describe situations in plain, everyday language (e.g., *"A person breaks into a house at night and steals jewelry"*) and the expected output maps them to the correct legal provisions (e.g., *Section 457 — Lurking House-Trespass by Night; Section 380 — Theft in Dwelling-House*).

### 5.4 Evaluation Metrics Achieved

| Benchmark | Score | Description |
|-----------|-------|-------------|
| Academic QA (150 questions) | Evaluated via LLM-as-a-Judge | Comprehensive accuracy across theoretical legal questions |
| Practical Stress Tests (25 scenarios) | **7.64 / 10.0** | Mapping everyday civilian language to correct statutes |

---

## 6. Data Volume Summary

| Collection | Source File | File Size | Approx. Chunks | Domain |
|-----------|------------|-----------|----------------|--------|
| A — Statutes | `collection_a_clean.jsonl` | 78 MB | Tens of thousands | Bare Acts |
| B — Commentary | `collection_B_final.jsonl` | 91 MB | Tens of thousands | Expert Commentary |
| C — Judgments | `Collection_C_Structured_Chunks_Mistral.jsonl` | 448 MB | 100,000+ | Case Law |
| D — Evaluation | `Law_Test.csv` + `expected answers.txt` | <1 MB | 175 QA pairs | Benchmarking |
| **Total** | | **~617 MB** | **~160,000+** | |

---

## 7. Data Integrity & Preprocessing Guarantees

### 7.1 Metadata Sanitization

ChromaDB enforces strict type constraints on metadata fields. All ingested records pass through a sanitization layer that:

- **Drops** `None` / `null` values
- **Serializes** lists to comma-separated strings
- **Serializes** nested dictionaries to JSON strings
- **Passes through** native types (`str`, `int`, `float`, `bool`) unchanged

```python
def clean_metadata(metadata: dict) -> dict:
    cleaned = {}
    for key, value in metadata.items():
        if value is None:
            continue
        elif isinstance(value, list):
            cleaned[key] = ", ".join(str(v) for v in value)
        elif isinstance(value, dict):
            cleaned[key] = json.dumps(value)
        elif isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned
```

### 7.2 Batch Ingestion Strategy

To prevent GPU memory bottlenecks during embedding, documents are ingested in controlled batches:

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Batch Size | 1,000 | Well within ChromaDB's ~5,000 limit; prevents OOM on GPU |
| Encoding Device | CUDA | GPU-accelerated embedding for throughput |
| Progress Tracking | `tqdm` | Visual progress bar for long-running ingestion jobs |

---

> **Document Classification:** Internal Technical Documentation
> **Prepared By:** Legal AI Development Team
