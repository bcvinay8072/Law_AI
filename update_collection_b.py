import json
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import math

# Configuration
DB_PATH = "./chroma_db_storage"
COLLECTION_NAME = "collection_b_commentary"
INPUT_FILE = "collection_b_final (1).jsonl"
BATCH_SIZE = 100

print("1. Loading Embedding Model on GPU...")
# Using CUDA since you will run this on the DGX server
try:
    embedding_model = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cuda")
    print("Successfully loaded on CUDA!")
except Exception as e:
    print("CUDA not available or failed. Falling back to CPU.")
    embedding_model = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu")

print(f"\n2. Connecting to ChromaDB at {DB_PATH}")
client = chromadb.PersistentClient(path=DB_PATH)

print(f"\n3. Surgically deleting old '{COLLECTION_NAME}' collection...")
try:
    client.delete_collection(name=COLLECTION_NAME)
    print("Old collection deleted successfully.")
except Exception as e:
    print(f"Collection didn't exist or couldn't be deleted: {e}")

print(f"\n4. Creating fresh '{COLLECTION_NAME}' collection...")
collection = client.create_collection(name=COLLECTION_NAME)

print(f"\n5. Preparing to ingest {INPUT_FILE}...")

# Count lines first for the progress bar
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    total_lines = sum(1 for _ in f)

print(f"Total chunks to embed: {total_lines}")
total_batches = math.ceil(total_lines / BATCH_SIZE)

# Open file and ingest in batches
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    batch_ids = []
    batch_docs = []
    batch_metadatas = []
    
    with tqdm(total=total_batches, desc=f"Ingesting {COLLECTION_NAME}") as pbar:
        for idx, line in enumerate(f):
            data = json.loads(line)
            
            chunk_id = data.get("chunk_id", f"chunk_b_{idx}")
            text = data.get("text", "")
            
            # Clean metadata (ChromaDB only accepts strings, ints, floats, bools)
            raw_metadata = data.get("metadata", {})
            clean_metadata = {}
            for k, v in raw_metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_metadata[k] = v
                elif isinstance(v, list):
                    clean_metadata[k] = ", ".join([str(item) for item in v])
            
            batch_ids.append(chunk_id)
            batch_docs.append(text)
            batch_metadatas.append(clean_metadata)
            
            if len(batch_ids) == BATCH_SIZE or idx == total_lines - 1:
                # Embed the batch
                embeddings = embedding_model.encode(batch_docs).tolist()
                
                # Insert into ChromaDB
                collection.add(
                    ids=batch_ids,
                    documents=batch_docs,
                    embeddings=embeddings,
                    metadatas=batch_metadatas
                )
                
                # Clear batch
                batch_ids = []
                batch_docs = []
                batch_metadatas = []
                
                pbar.update(1)

print("\n✅ COLLECTION B SURGICALLY UPDATED SUCCESSFULLY!")
print(f"Total records now in {COLLECTION_NAME}: {collection.count()}")
