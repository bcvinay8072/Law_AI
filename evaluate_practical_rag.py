import csv
import json
import time
import re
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

INPUT_TXT = "expected answers.txt"
OUTPUT_CSV = "Practical_Evaluation_Results.csv"

# ==========================================
# 2. PARSING FUNCTION
# ==========================================
def parse_expected_answers(filepath: str) -> list:
    """Parses the text file to extract Questions and Expected Legal Concepts."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split by the question numbers (e.g. '1.', '2.', etc.) at the start of a line
    parts = re.split(r'(?m)^(\d+)\.$', content)
    questions = []
    
    for i in range(1, len(parts), 2):
        q_num = parts[i]
        q_content = parts[i+1]
        
        # Split q_content by the word "Expected"
        sub_parts = re.split(r'(?i)^\s*Expected\s*$', q_content, maxsplit=1, flags=re.MULTILINE)
        if len(sub_parts) == 2:
            question_text = sub_parts[0].strip()
            question_text = re.sub(r'(?m)^Category.*$', '', question_text).strip()
            
            expected_text = sub_parts[1].strip()
            expected_text = re.sub(r'(?m)^Category.*$', '', expected_text)
            expected_text = re.sub(r'(?m)^These are the ones that separate.*$', '', expected_text).strip()
            
            # Remove any extra blank lines
            expected_text = "\n".join([line.strip() for line in expected_text.splitlines() if line.strip()])
            
            questions.append({
                "question": question_text,
                "expected": expected_text
            })
        else:
            # Handle cases where there is no "Expected" section
            question_text = q_content.strip()
            question_text = re.sub(r'(?m)^Category.*$', '', question_text).strip()
            question_text = re.sub(r'(?m)^These are the ones that separate.*$', '', question_text).strip()
            
            questions.append({
                "question": question_text,
                "expected": "No expected legal concepts provided in the test file."
            })
            
    return questions

# ==========================================
# 3. RAG FUNCTIONS
# ==========================================
def retrieve_context(query: str, top_k: int = 5) -> str:
    """Retrieves and reranks top chunks, returning them as a formatted string."""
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
# 4. LLM-AS-A-JUDGE EVALUATION
# ==========================================
def evaluate_answer(question: str, expected_concepts: str, generated_answer: str) -> tuple:
    """
    Uses the LLM to grade whether the generated answer correctly identified the expected legal concepts.
    Returns (score_int, explanation_str).
    """
    eval_prompt = f"""You are an expert legal evaluator scoring an AI assistant.
You will be given a Scenario (Question), the Expected Legal Concepts/Sections, and the Generated Answer from the AI.

Your task is to score the Generated Answer from 1 to 10 based on how well it identifies and applies the "Expected Legal Concepts".
- A score of 9-10 means the AI successfully identified the expected crime/section/remedy and applied it well.
- A score of 5-8 means it got some of it right, or gave a related but not exact legal concept.
- A score of 1-4 means it failed to identify the expected concepts or hallucinated.
- If the AI says "I do not have enough information" but the Expected Concepts are basic (like Theft or Stalking), score it low.

SCENARIO: {question}
EXPECTED LEGAL CONCEPTS: {expected_concepts}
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
# 5. MAIN EXECUTION LOOP
# ==========================================
def main():
    # 1. Parse the text file
    print("Parsing Expected Answers...")
    questions = parse_expected_answers(INPUT_TXT)
    
    total_questions = len(questions)
    if total_questions == 0:
        print("Error: Could not parse any questions. Check the format of the text file.")
        return
        
    print(f"\nStarting evaluation of {total_questions} practical scenarios...")
    
    total_score = 0
    processed = 0

    # 2. Open Output CSV in append mode
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Scenario", "Expected_Concepts", "Generated_Answer", "Score", "Explanation"])

        # 3. Progress bar loop
        for row in tqdm(questions, desc="Evaluating", unit="q"):
            question = row["question"]
            expected_concepts = row["expected"]
            
            # Run RAG Pipeline
            context = retrieve_context(question, top_k=5)
            generated_answer = generate_answer(question, context)
            
            # Evaluate
            score, explanation = evaluate_answer(question, expected_concepts, generated_answer)
            
            # Save to CSV
            writer.writerow([question, expected_concepts, generated_answer, score, explanation])
            
            # Track stats
            total_score += score
            processed += 1
            
            # Sleep slightly to avoid API rate limits

    if processed > 0:
        avg_score = total_score / processed
        print("\n" + "="*50)
        print("🎉 PRACTICAL EVALUATION COMPLETE 🎉")
        print("="*50)
        print(f"Total Scenarios Evaluated : {processed}")
        print(f"Average Accuracy Score    : {avg_score:.2f} / 10.0")
        print(f"Results saved to          : {OUTPUT_CSV}")
        print("="*50)

if __name__ == "__main__":
    main()
