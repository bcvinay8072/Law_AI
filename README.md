# Legal AI RAG Pipeline ⚖️

An enterprise-grade, Hallucination-Resistant Retrieval-Augmented Generation (RAG) pipeline designed specifically for Indian Law. This project ingests massive corpora of legal statutes, expert commentary, and Supreme Court judgments into a Persistent Vector Database, retrieves the most relevant chunks using Cross-Encoder Reranking, and synthesizes accurate legal answers using an LLM.

## 🏗️ Architecture

- **Vector Database:** [ChromaDB](https://docs.trychroma.com/) (Persistent Local Storage)
- **Embedding Model:** `BAAI/bge-large-en-v1.5` (State-of-the-art open-source embeddings)
- **Reranker:** `BAAI/bge-reranker-base` (Cross-Encoder for high-accuracy semantic ranking)
- **Generation LLM:** `gpt-4o-mini` (Via AIPipe)
- **Frontend UI:** [Streamlit](https://streamlit.io/)

## 📚 Knowledge Base (Collections)

The RAG pipeline isolates context into three distinct ChromaDB collections to maintain strict domain boundaries:
1. **Collection A (Statutes):** Raw legislative acts (e.g., Indian Penal Code, Information Technology Act).
2. **Collection B (Commentary):** Expert analysis, textbooks, and explanations bridging theoretical law and real-world application.
3. **Collection C (Judgments):** Case law and Supreme Court precedents.

## 🚀 Features

- **Strict Grounding:** The system is explicitly instructed to refuse to answer if the context does not contain the necessary information, drastically reducing legal hallucinations.
- **Side-by-Side UI:** A beautiful Streamlit interface featuring a chat window on the left and a scrollable "Retrieved Context" panel on the right for full transparency.
- **Surgical Database Updates:** Scripts available to update specific collections (e.g., updating 40MB+ of Commentary) without erasing the rest of the Vector DB.
- **Automated Evaluation Framework:** Built-in LLM-as-a-Judge scripts to quantitatively score the pipeline on both Academic knowledge and Practical real-world stress tests.

## 🛠️ Setup & Installation

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Install Dependencies
```bash
pip install streamlit chromadb sentence-transformers openai python-dotenv tqdm pandas
```

### 3. Environment Variables
Create a `.env` file in the root directory with your API credentials:
```env
AI_PIPE_API_KEY=your_api_key_here
AI_PIPE_BASE_URL=https://aipipe.org/openai/v1
```

*(Note: Never commit your `.env` file or massive JSONL/CSV datasets to Git).*

## 💻 Usage

### Launch the Streamlit Web App
To run the Chat UI locally:
```bash
streamlit run streamlit_app.py
```

### Run Automated Evaluations
The project contains two distinct evaluation scripts that grade the AI against ground-truth datasets and save the results to CSVs.
```bash
# Run the 150-Question Academic & Theoretical Evaluation
python evaluate_rag.py

# Run the 25-Question Practical Scenario Stress Test
python evaluate_practical_rag.py
```

### Surgically Update a Collection
If you receive a new dataset for a specific collection (e.g., Commentary), you can update that collection directly on your server using the update script:
```bash
python update_collection_b.py
```

## 📊 Evaluation Metrics
During benchmarking, the pipeline achieved:
- **7.64 / 10.0** on Advanced Practical Stress Tests (mapping everyday civilian language to correct legal statutes).
- Highly successful anti-hallucination metrics on theoretical queries outside the bounds of the database.
