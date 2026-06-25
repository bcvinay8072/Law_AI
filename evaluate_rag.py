import csv
import json
import time
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI
from tqdm import tqdm
import os
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
print("Loading Models and Database (This may take a moment)...")

# AIPipe credentials
AI_PIPE_API_KEY = os.environ.get("AI_PIPE_API_KEY")
AI_PIPE_BASE_URL = os.environ.get("AI_PIPE_BASE_URL", "https://aipipe.org/openai/v1")

# Models
embedding_model = SentenceTransformer("BAAI/bge-large-en-v1.5")
reranker_model = CrossEncoder("BAAI/bge-reranker-base")

# Database
chroma_client = chromadb.PersistentClient(path="./chroma_db_storage")
col_statutes = chroma_client.get_collection("collection_a_statutes")
col_commentary = chroma_client.get_collection("collection_b_commentary")
col_judgments = chroma_client.get_collection("collection_c_judgments")

# LLM Client
openai_client = OpenAI(api_key=AI_PIPE_API_KEY, base_url=AI_PIPE_BASE_URL)

INPUT_CSV = "Law_Test.csv"
OUTPUT_CSV = "Evaluation_Results.csv"


# ==========================================
# 2. RAG FUNCTIONS (Copied from UI)
# ==========================================
def retrieve_context(query: str, top_k: int = 5) -> str:
    """Retrieves and reranks top 5 chunks, returning them as a formatted string."""
    query_vector = embedding_model.encode([query]).tolist()
    candidate_blocks = []
    
    # Search Collections
    for col, prefix in [(col_statutes, "STATUTE"), (col_commentary, "COMMENTARY"), (col_judgments, "JUDGMENT")]:
        res = col.query(query_embeddings=query_vector, n_results=10)
        for i in range(len(res['documents'][0])):
            candidate_blocks.append({
                "source": prefix,
                "text": res['documents'][0][i]
            })

    # Reranking
    pairs = [[query, block["text"]] for block in candidate_blocks]
    scores = reranker_model.predict(pairs)
    
    for i, score in enumerate(scores):
        candidate_blocks[i]["score"] = float(score)
        
    candidate_blocks.sort(key=lambda x: x["score"], reverse=True)
    best_blocks = candidate_blocks[:top_k]
    
    return "\n\n".join([f"[{b['source']}]\n{b['text']}" for b in best_blocks])


def generate_answer(query: str, context: str) -> str:
    system_prompt = "You are an expert Legal AI Assistant. Answer accurately using ONLY the provided context blocks. Cite your sources. If the context does not contain the answer, explicitly state that you do not have enough information to answer."
    user_prompt = f"CONTEXT:\n{context}\n\nUSER QUESTION: {query}"

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.2
    )
    return response.choices[0].message.content


# ==========================================
# 3. LLM-AS-A-JUDGE EVALUATION
# ==========================================
def evaluate_answer(question: str, ground_truth: str, generated_answer: str) -> tuple:
    """
    Uses the LLM to grade the generated answer against the ground truth.
    Returns (score_int, explanation_str).
    """
    eval_prompt = f"""You are an expert legal evaluator.
You will be given a Question, the Ground Truth Answer, and the Generated Answer from an AI.
Your task is to score the Generated Answer from 1 to 10 based on how well it matches the facts and intent of the Ground Truth Answer.
If the Generated Answer says "I do not have enough information", score it based on whether the Ground Truth required a specific fact (score low) or if it's an unanswerable question (score high).

QUESTION: {question}
GROUND TRUTH ANSWER: {ground_truth}
GENERATED ANSWER: {generated_answer}

Provide your output strictly in the following JSON format:
{{
    "score": <int 1-10>,
    "explanation": "<1 sentence explanation>"
}}
"""
    
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": eval_prompt}],
            response_format={"type": "json_object"},
            temperature=0.1
        )
        
        result = json.loads(response.choices[0].message.content)
        return int(result.get("score", 0)), result.get("explanation", "No explanation provided.")
    except Exception as e:
        return 0, f"Error during evaluation: {e}"


# ==========================================
# 4. MAIN EXECUTION LOOP
# ==========================================
def main():
    # Read input CSV
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    total_questions = len(rows)
    print(f"\nStarting evaluation of {total_questions} questions...")
    
    total_score = 0
    processed = 0

    # Open Output CSV in append mode so we don't lose data if it crashes
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Question", "Ground_Truth", "Generated_Answer", "Score", "Explanation"])

        # Progress bar
        for row in tqdm(rows, desc="Evaluating", unit="q"):
            question = row.get("question", "")
            ground_truth = row.get("answer", "")
            
            if not question:
                continue

            # 1. Run RAG Pipeline
            context = retrieve_context(question, top_k=5)
            generated_answer = generate_answer(question, context)
            
            # 2. Evaluate
            score, explanation = evaluate_answer(question, ground_truth, generated_answer)
            
            # 3. Save
            writer.writerow([question, ground_truth, generated_answer, score, explanation])
            
            # 4. Track stats
            total_score += score
            processed += 1
            
    if processed > 0:
        avg_score = total_score / processed
        print("\n" + "="*50)
        print("🎉 EVALUATION COMPLETE 🎉")
        print("="*50)
        print(f"Total Questions Evaluated : {processed}")
        print(f"Average Accuracy Score    : {avg_score:.2f} / 10.0")
        print(f"Results saved to          : {OUTPUT_CSV}")
        print("="*50)

if __name__ == "__main__":
    main()
