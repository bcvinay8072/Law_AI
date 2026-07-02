import requests

# Paste your new public Cloudflare URL here:
PUBLIC_URL = "https://acc-sister-headquarters-cingular.trycloudflare.com"
import json
import sys

# Windows terminal encoding fix for Indian languages
sys.stdout.reconfigure(encoding='utf-8')

# Your brand new Cloudflare URL
PUBLIC_URL = "https://blair-gender-binding-investor.trycloudflare.com"

print(f"Connecting to {PUBLIC_URL}...\n")

def test_api(question, language):
    print(f"--- Testing {language} ---")
    print(f"Question: {question}")
    
    payload = {
        "question": question,
        "top_k": 3,
        "language": language
    }

    try:
        response = requests.post(
            f"{PUBLIC_URL}/api/v1/rag/query",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            data = response.json()
            print("\n✅ Final Answer:")
            print(data["answer"])
            print("\n📚 Sources Used:")
            for i, source in enumerate(data.get("sources", [])):
                print(f"  [{i+1}] {source['source']} (Score: {source['score']:.4f})")
        else:
            print(f"❌ Error {response.status_code}: {response.text}")
            
    except Exception as e:
        print(f"❌ Connection Error: {e}")
    print("\n" + "="*50 + "\n")

# 1. Test the "Cut-off" and "Repetition loop" bug (Tamil)
test_api("What is the concept of bail, and how does it differ from anticipatory bail under Indian criminal law?", "Tamil")

# 2. Test the Strict RAG limitation (Generic FIR question)
test_api("What is the procedure for filing a First Information Report (FIR) in India?", "English")
