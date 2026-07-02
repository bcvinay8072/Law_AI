# Legal AI RAG Pipeline ⚖️🌍

An enterprise-grade, **Multilingual Hallucination-Resistant Retrieval-Augmented Generation (RAG)** pipeline designed specifically for Indian Law. This project ingests massive corpora of legal statutes, expert commentary, and Supreme Court judgments into a Persistent Vector Database, retrieves the most relevant chunks using Cross-Encoder Reranking, and synthesizes accurate legal answers using an LLM.

**New in v2:** Full support for Cross-Lingual Information Retrieval (CLIR). Users can ask complex legal questions in regional Indian languages (Hindi, Tamil, Telugu, etc.), and the AI will natively search English statutes and respond perfectly in the user's native language.

---

## 🏗️ Architecture

### V2 Multilingual Pipeline (Current)
- **Vector Database:** [ChromaDB](https://docs.trychroma.com/) (Persistent Local Storage)
- **Native Multilingual Embeddings:** `BAAI/bge-m3` (State-of-the-art dense retrieval across 100+ languages)
- **Multilingual Reranker:** `BAAI/bge-reranker-v2-m3` (Cross-Encoder for high-accuracy semantic ranking across languages)
- **Generation LLM:** `gpt-4o-mini` (or locally hosted Mistral-Nemo via AIPipe)
- **Translation Layer:** `deep-translator` (Google Translator integration for I/O bridging)
- **Backend API:** [FastAPI](https://fastapi.tiangolo.com/) with Uvicorn
- **Containerization:** Docker for seamless DGX deployment

### V1 Pipeline (Legacy English)
- **Embeddings:** `BAAI/bge-large-en-v1.5`
- **Reranker:** `BAAI/bge-reranker-base`
- **Frontend UI:** [Streamlit](https://streamlit.io/)

---

## 📚 Knowledge Base (Collections)

The RAG pipeline isolates context into three distinct ChromaDB collections to maintain strict domain boundaries:
1. **Collection A (Statutes):** Raw legislative acts (e.g., Indian Penal Code, Information Technology Act).
2. **Collection B (Commentary):** Expert analysis, textbooks, and explanations bridging theoretical law and real-world application.
3. **Collection C (Judgments):** Case law and Supreme Court precedents.

---

## 🚀 Key Features

- **Cross-Lingual Information Retrieval:** Ask questions in Tamil/Telugu/Hindi, retrieve context from English PDFs, and answer in the original language.
- **Strict Grounding (Zero Hallucination):** The system is explicitly instructed to refuse to answer if the context does not contain the necessary information, drastically reducing legal hallucinations.
- **Repetition-Loop Prevention:** Carefully tuned generation parameters (`frequency_penalty=1.0`, `temperature=0.3`, `max_tokens=2048`) prevent the "stuttering" commonly seen when LLMs generate regional Indian languages.
- **Dockerized Microservice:** The API is containerized for massive scalability on DGX clusters, complete with GPU acceleration support for the embedding/reranking pipelines.
- **Automated Evaluation Framework:** Built-in LLM-as-a-Judge scripts to quantitatively score the pipeline on both Academic knowledge and Practical real-world stress tests.

---

## 🛠️ Setup & Installation

### 1. Prerequisites
Ensure you have Python 3.10+ installed. For GPU acceleration on DGX nodes, ensure CUDA toolkits are properly configured.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the root directory with your API credentials:
```env
AI_PIPE_API_KEY=your_api_key_here
AI_PIPE_BASE_URL=https://aipipe.org/openai/v1
```
*(Note: Never commit your `.env` file or massive JSONL/CSV datasets to Git).*

---

## 💻 Usage

### Launch the Multilingual RAG API (FastAPI)
Run the v2 production API server locally:
```bash
uvicorn dgx_rag_api_multilingual:app --host 0.0.0.0 --port 8011
```
Alternatively, test the API using the built-in testing script:
```bash
python test_public_rag_api.py
```

### Run the UI (Streamlit - Legacy V1)
To run the Chat UI locally:
```bash
streamlit run streamlit_app.py
```

### Docker Deployment
Build and run the container:
```bash
docker build -t law-ai-rag .
docker run -d -p 8011:8011 --env-file .env law-ai-rag
```

---

## 📊 Evaluation Metrics
During benchmarking, the pipeline achieved:
- **Flawless Cross-Lingual Concept Mapping:** Successfully maps complex regional language queries to English legal statutes.
- **7.64 / 10.0** on Advanced Practical Stress Tests (mapping everyday civilian language to correct legal statutes).
- Highly successful anti-hallucination metrics on theoretical queries outside the bounds of the database.
