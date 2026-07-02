import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI
import json
import os
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Legal AI Assistant",
    page_icon="⚖️",
    layout="wide", # This enables the side-by-side layout
    initial_sidebar_state="collapsed"
)

# ==========================================
# 2. CACHED RESOURCES (Load Once)
# ==========================================
@st.cache_resource
def load_models_and_db():
    # AIPipe credentials
    AI_PIPE_API_KEY = os.environ.get("AI_PIPE_API_KEY")
    AI_PIPE_BASE_URL = os.environ.get("AI_PIPE_BASE_URL", "https://aipipe.org/openai/v1")
    
    # 1. Load Embedding Model & Reranker
    embedding_model = SentenceTransformer("BAAI/bge-large-en-v1.5")
    reranker_model = CrossEncoder("BAAI/bge-reranker-base")
    
    # 2. Connect to ChromaDB
    chroma_client = chromadb.PersistentClient(path="./chroma_db_storage")
    col_statutes = chroma_client.get_collection("collection_a_statutes")
    col_commentary = chroma_client.get_collection("collection_b_commentary")
    col_judgments = chroma_client.get_collection("collection_c_judgments")
    
    # 3. Connect to AIPipe (OpenAI Client)
    openai_client = OpenAI(api_key=AI_PIPE_API_KEY, base_url=AI_PIPE_BASE_URL)
    
    return embedding_model, reranker_model, col_statutes, col_commentary, col_judgments, openai_client

# Load resources
try:
    embedding_model, reranker_model, col_statutes, col_commentary, col_judgments, openai_client = load_models_and_db()
except Exception as e:
    st.error(f"Failed to load database or models. Make sure 'chroma_db_storage' is in the same folder. Error: {e}")
    st.stop()

# ==========================================
# 3. RAG FUNCTIONS
# ==========================================
def retrieve_context(query: str, top_k: int = 5) -> list:
    """Embeds query, retrieves 10 from each collection, reranks them all, and returns top_k."""
    query_vector = embedding_model.encode([query]).tolist()
    candidate_blocks = []
    
    # Search Statutes (Fetch 10 candidates)
    res_statutes = col_statutes.query(query_embeddings=query_vector, n_results=10)
    for i in range(len(res_statutes['documents'][0])):
        meta = res_statutes['metadatas'][0][i]
        candidate_blocks.append({
            "source": f"STATUTE: {meta.get('act_name', 'Unknown')} - Sec {meta.get('section_number', '')}",
            "text": res_statutes['documents'][0][i]
        })

    # Search Commentary (Fetch 10 candidates)
    res_commentary = col_commentary.query(query_embeddings=query_vector, n_results=10)
    for i in range(len(res_commentary['documents'][0])):
        meta = res_commentary['metadatas'][0][i]
        candidate_blocks.append({
            "source": f"COMMENTARY: {meta.get('source_book', 'Unknown')}",
            "text": res_commentary['documents'][0][i]
        })

    # Search Judgments (Fetch 10 candidates)
    res_judgments = col_judgments.query(query_embeddings=query_vector, n_results=10)
    for i in range(len(res_judgments['documents'][0])):
        meta = res_judgments['metadatas'][0][i]
        candidate_blocks.append({
            "source": f"JUDGMENT: {meta.get('case_title', 'Unknown')} ({meta.get('court', '')})",
            "text": res_judgments['documents'][0][i]
        })

    # --- CROSS-ENCODER RERANKING ---
    # Create pairs of [query, document_text]
    pairs = [[query, block["text"]] for block in candidate_blocks]
    
    # Predict relevance scores for all 30 chunks
    scores = reranker_model.predict(pairs)
    
    # Attach scores to the blocks
    for i, score in enumerate(scores):
        candidate_blocks[i]["score"] = float(score)
        
    # Sort blocks by score in descending order
    candidate_blocks.sort(key=lambda x: x["score"], reverse=True)
    
    # Add score to the source for visibility in the UI
    for block in candidate_blocks:
        block["source"] = f"{block['source']} (Score: {block['score']:.2f})"

    # Return only the absolute best 'top_k' chunks
    return candidate_blocks[:top_k]

def generate_answer(query: str, context_blocks: list, target_language: str = "English") -> str:
    """Sends the context and query to the LLM."""
    # Combine context blocks into a single string
    context_str = "\n\n".join([f"[{b['source']}]\n{b['text']}" for b in context_blocks])
    
    system_prompt = f"""You are an expert Legal AI Assistant. 
You must answer the user's question accurately using ONLY the provided context blocks. 
Cite your sources (e.g., 'According to Section X of Act Y...' or 'In the case of Z...').
If the context does not contain the answer, explicitly state that you do not have enough information to answer.
CRITICAL: You MUST write your final response entirely in the {target_language} language. Ensure legal terms are accurately translated or transliterated, but keep the meaning strictly aligned with the provided context."""

    user_prompt = f"CONTEXT:\n{context_str}\n\nUSER QUESTION: {query}"

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content

# ==========================================
# 4. STREAMLIT UI
# ==========================================
# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I am your Legal AI Assistant. How can I help you today?"}]
if "latest_context" not in st.session_state:
    st.session_state.latest_context = []

# Title
st.title("🏛️ Legal RAG Assistant")

with st.sidebar:
    st.header("⚙️ Settings")
    target_language = st.selectbox(
        "🌐 Response Language", 
        ["English", "Hindi", "Tamil", "Telugu", "Bengali", "Marathi", "Gujarati", "Kannada", "Malayalam"]
    )

# Create Two Columns (60% left, 40% right)
col_chat, col_context = st.columns([6, 4])

# --- RIGHT COLUMN: RETRIEVED CHUNKS ---
with col_context:
    st.header("📄 Retrieved Legal Context")
    st.caption("These are the raw legal chunks pulled from the Vector Database to answer your question.")
    st.markdown("---")
    # Wrap chunks in a scrollable container
    with st.container(height=650):
        if not st.session_state.latest_context:
            st.info("No context retrieved yet. Ask a question on the left!")
        else:
            for idx, block in enumerate(st.session_state.latest_context):
                with st.expander(f"{idx+1}. {block['source']}", expanded=True):
                    st.write(block['text'])

# --- LEFT COLUMN: CHAT INTERFACE ---
with col_chat:
    st.header("💬 Chat")
    # Scrollable container for chat history
    chat_container = st.container(height=650)
    
    with chat_container:
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    # Chat Input (outside the scrollable container)
    if prompt := st.chat_input("Ask a legal question..."):
        # 1. Add user message to UI
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

            # 2. Retrieve Context & Generate Answer
            with st.chat_message("assistant"):
                with st.spinner("Retrieving relevant laws and generating answer..."):
                    # Retrieve
                    retrieved_blocks = retrieve_context(prompt, top_k=5)
                    st.session_state.latest_context = retrieved_blocks # Update right column
                    
                    # Generate
                    answer = generate_answer(prompt, retrieved_blocks, target_language)
                    
                    # Display
                    st.markdown(answer)
                
        # 3. Save assistant message
        st.session_state.messages.append({"role": "assistant", "content": answer})
        
        # Rerun to update the right column
        st.rerun()
