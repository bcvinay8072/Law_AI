import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from deep_translator import GoogleTranslator
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI
import uvicorn

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
app = FastAPI(title="Legal AI RAG API - Multilingual v2", version="2.0")

# Use localhost by default (if running natively), or allow override via Env Var (if in Docker)
LLM_API_BASE = os.environ.get("LLM_API_BASE", "http://localhost:8005/v1")
CHROMA_STORAGE_DIR = "./chroma_db_multilingual"

print("Loading Multilingual Models and Database on DGX GPUs...")
embedding_model = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"use_safetensors": True})
reranker_model = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", automodel_args={"use_safetensors": True})

chroma_client = chromadb.PersistentClient(path=CHROMA_STORAGE_DIR)
col_statutes = chroma_client.get_collection("collection_a_statutes")
col_commentary = chroma_client.get_collection("collection_b_commentary")
col_judgments = chroma_client.get_collection("collection_c_judgments")

# Connect to the local Mistral-22B server running on the DGX!
openai_client = OpenAI(api_key="sk-local-bypass", base_url=LLM_API_BASE)

# ==========================================
# 2. API SCHEMAS
# ==========================================
class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    language: str = "English"

class SourceBlock(BaseModel):
    source: str
    text: str
    score: float

class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceBlock]

# ==========================================
# 3. CORE LOGIC
# ==========================================
def retrieve_context(query: str, top_k: int = 5):
    query_vector = embedding_model.encode([query]).tolist()
    candidate_blocks = []
    
    # Search Collections
    for col, prefix in [(col_statutes, "STATUTE"), (col_commentary, "COMMENTARY"), (col_judgments, "JUDGMENT")]:
        res = col.query(query_embeddings=query_vector, n_results=10)
        if res['documents'] and res['documents'][0]:
            for i in range(len(res['documents'][0])):
                candidate_blocks.append({
                    "source": prefix,
                    "text": res['documents'][0][i]
                })

    if not candidate_blocks:
        return [], ""

    # Reranking
    pairs = [[query, block["text"]] for block in candidate_blocks]
    scores = reranker_model.predict(pairs)
    
    for i, score in enumerate(scores):
        candidate_blocks[i]["score"] = float(score)
        
    candidate_blocks.sort(key=lambda x: x["score"], reverse=True)
    best_blocks = candidate_blocks[:top_k]
    
    context_str = "\n\n".join([f"[{b['source']}]\n{b['text']}" for b in best_blocks])
    return best_blocks, context_str

@app.post("/api/v1/rag/query", response_model=QueryResponse)
def query_rag(req: QueryRequest):
    try:
        # 1. Retrieve using native BAAI/bge-m3 (It understands the regional language query)
        source_blocks, context_str = retrieve_context(req.question, req.top_k)
        
        if not source_blocks:
            return QueryResponse(answer="No relevant context found in the legal database.", sources=[])

        # 1.5 Translate the original question into English JUST for Mistral's Prompt
        # This keeps Mistral's cognitive load extremely low (English Context + English Question)
        english_question = req.question
        if req.language.lower() != "english":
            try:
                english_question = GoogleTranslator(source='auto', target='en').translate(req.question)
            except Exception as e:
                print(f"Failed to translate query to English, using original: {e}")

        # 2. Generate using Local Mistral 22B (Pass 1: English Reasoning)
        system_prompt_en = "You are an expert Legal AI Assistant. Answer accurately using ONLY the provided context blocks. Cite your sources. Do NOT use introductory phrases like 'Based on the context', 'In the provided text', or 'According to the context'. Answer directly and naturally. If the context does not contain the answer, explicitly state that you do not have enough information to answer. CRITICAL: You MUST write your response entirely in English."
        user_prompt_en = f"CONTEXT:\n{context_str}\n\nUSER QUESTION: {english_question}"

        response_en = openai_client.chat.completions.create(
            model="Mistral-Small-22B-Instruct",
            messages=[{"role": "system", "content": system_prompt_en}, {"role": "user", "content": user_prompt_en}],
            temperature=0.3,
            max_tokens=2048,
            frequency_penalty=1.0
        )
        answer = response_en.choices[0].message.content

        # 3. Translation (Pass 2) using Google Translate if target language is not English
        if req.language.lower() != "english":
            try:
                answer = GoogleTranslator(source='en', target=req.language.lower()).translate(answer)
            except Exception as e:
                # Fallback to English if translation fails (e.g. invalid language name)
                answer = answer + f"\n\n[Translation to {req.language} failed: {str(e)}]"
        
        # 3. Format response
        formatted_sources = [SourceBlock(**block) for block in source_blocks]
        
        return QueryResponse(
            answer=answer,
            sources=formatted_sources
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("\n🚀 Starting Multilingual Legal RAG API v2 on port 8015...")
    uvicorn.run(app, host="0.0.0.0", port=8015)
