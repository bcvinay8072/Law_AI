import os
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
CHROMA_STORAGE_DIR = "./chroma_db_storage"
EMBEDDING_MODEL_NAME = "BAAI/bge-large-en-v1.5"
GENERATION_MODEL_NAME = "gpt-4o-mini"

# AIPipe credentials
AI_PIPE_API_KEY = os.environ.get("AI_PIPE_API_KEY")
AI_PIPE_BASE_URL = os.environ.get("AI_PIPE_BASE_URL", "https://aipipe.org/openai/v1")

print("Loading local Embedding Model (this is fast for single queries)...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

print("Connecting to local ChromaDB...")
chroma_client = chromadb.PersistentClient(path=CHROMA_STORAGE_DIR)

# Get the collections
try:
    col_statutes = chroma_client.get_collection("collection_a_statutes")
    col_commentary = chroma_client.get_collection("collection_b_commentary")
    col_judgments = chroma_client.get_collection("collection_c_judgments")
except ValueError:
    print("WARNING: Could not find one or more collections. Ensure 'chroma_db_storage' is in this folder.")

print("Connecting to AIPipe API...")
openai_client = OpenAI(
    api_key=AI_PIPE_API_KEY,
    base_url=AI_PIPE_BASE_URL
)

# ==========================================
# 2. RETRIEVAL FUNCTION
# ==========================================
def retrieve_context(query: str, top_k: int = 3) -> str:
    """
    Embeds the query, searches all 3 collections, and formats the retrieved chunks into a context string.
    """
    # 1. Embed the query
    query_vector = embedding_model.encode([query]).tolist()
    
    context_blocks = []
    
    # 2. Search Statutes
    res_statutes = col_statutes.query(query_embeddings=query_vector, n_results=top_k)
    for i in range(len(res_statutes['documents'][0])):
        text = res_statutes['documents'][0][i]
        meta = res_statutes['metadatas'][0][i]
        context_blocks.append(f"[STATUTE: {meta.get('act_name', 'Unknown Act')} - Sec {meta.get('section_number', 'Unknown')}]\n{text}\n")

    # 3. Search Commentary
    res_commentary = col_commentary.query(query_embeddings=query_vector, n_results=top_k)
    for i in range(len(res_commentary['documents'][0])):
        text = res_commentary['documents'][0][i]
        meta = res_commentary['metadatas'][0][i]
        context_blocks.append(f"[COMMENTARY: {meta.get('source_book', 'Unknown Source')}]\n{text}\n")

    # 4. Search Judgments
    res_judgments = col_judgments.query(query_embeddings=query_vector, n_results=top_k)
    for i in range(len(res_judgments['documents'][0])):
        text = res_judgments['documents'][0][i]
        meta = res_judgments['metadatas'][0][i]
        context_blocks.append(f"[JUDGMENT: {meta.get('case_title', 'Unknown Case')} ({meta.get('court', 'Unknown Court')})]\n{text}\n")

    return "\n".join(context_blocks)

# ==========================================
# 3. GENERATION FUNCTION
# ==========================================
def generate_answer(query: str, context: str, target_language: str = "English") -> str:
    """
    Sends the user query and the retrieved context to the LLM to generate an answer.
    """
    system_prompt = f"""You are an expert Legal AI Assistant. 
You must answer the user's question accurately using ONLY the provided context blocks. 
Cite your sources (e.g., 'According to Section X of Act Y...' or 'In the case of Z...').
If the context does not contain the answer, explicitly state that you do not have enough information to answer.
CRITICAL: You MUST write your final response entirely in the {target_language} language. Ensure legal terms are accurately translated or transliterated, but keep the meaning strictly aligned with the provided context."""

    user_prompt = f"CONTEXT:\n{context}\n\nUSER QUESTION: {query}"

    response = openai_client.chat.completions.create(
        model=GENERATION_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2 # Low temperature for factual accuracy
    )
    
    return response.choices[0].message.content

# ==========================================
# 4. INTERACTIVE CLI
# ==========================================
def main():
    print("\n" + "="*50)
    print("🏛️  LEGAL RAG PIPELINE ACTIVE  🏛️")
    print("="*50)
    print("Type 'exit' or 'quit' to stop.\n")
    
    while True:
        user_query = input("\n📝 Ask a legal question: ")
        if user_query.lower() in ['exit', 'quit']:
            print("Shutting down...")
            break
        if not user_query.strip():
            continue
            
        print("\n🔍 Retrieving relevant legal context...")
        context = retrieve_context(user_query, top_k=2) # Get top 2 from each = 6 chunks total
        
        print("🧠 Generating answer via AIPipe...")
        answer = generate_answer(user_query, context)
        
        print("\n" + "="*50)
        print("⚖️  ANSWER:")
        print("="*50)
        print(answer)
        print("="*50)

if __name__ == "__main__":
    main()
